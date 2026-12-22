"""
magicpin AI Challenge — Vera Merchant & Customer AI Assistant.

Exposes both:
1. `compose(category, merchant, trigger, customer=None) -> dict` (challenge-brief.md §7.1)
2. FastAPI HTTP server `app` with /v1/healthz, /v1/metadata, /v1/context,
   /v1/tick, /v1/reply, and /v1/teardown (challenge-testing-brief.md §2).

Run server:
    uvicorn bot:app --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from composer import compose_message
from conversation_handlers import ConversationState, HOSTILE_OR_OPTOUT_PATTERNS, _matches_any, respond
from grounding import check_tick_eligibility, parse_iso
from llm_client import GeminiClient


VALID_SCOPES = {"category", "merchant", "customer", "trigger"}
MAX_ACTIONS_PER_TICK = 20
TICK_SOFT_DEADLINE_SECONDS = 24.0


class BotRuntimeState:
    """Thread-safe in-memory state for contexts, conversations, and dedup."""

    def __init__(self) -> None:
        self.start_time = time.time()
        self.contexts: dict[tuple[str, str], dict[str, Any]] = {}
        self.conversations: dict[str, ConversationState] = {}
        self.suppressed_keys: set[str] = set()
        self.opted_out_merchants: set[str] = set()
        self.merchant_auto_reply_tracker: dict[tuple[str, str], int] = {}

    def reset(self) -> None:
        self.contexts.clear()
        self.conversations.clear()
        self.suppressed_keys.clear()
        self.opted_out_merchants.clear()
        self.merchant_auto_reply_tracker.clear()

    def get_payload(self, scope: str, context_id: Optional[str]) -> Optional[dict[str, Any]]:
        if not context_id:
            return None
        entry = self.contexts.get((scope, context_id))
        return entry["payload"] if entry else None

    def counts(self) -> dict[str, int]:
        counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
        for scope, _ in self.contexts:
            if scope in counts:
                counts[scope] += 1
        return counts


state = BotRuntimeState()
app = FastAPI(title="Vera AI Assistant (magicpin Challenge)", version="1.0.0")


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Standalone module entrypoint matching challenge-brief.md §7.1.
    Returns keys: body, cta, send_as, suppression_key, rationale.
    """
    result = compose_message(category=category, merchant=merchant, trigger=trigger, customer=customer)
    return {
        "body": result["body"],
        "cta": result["cta"],
        "send_as": result["send_as"],
        "suppression_key": result["suppression_key"],
        "rationale": result["rationale"],
    }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class ContextPushRequest(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str = ""


class TickRequest(BaseModel):
    now: str
    available_triggers: list[str] = Field(default_factory=list)


class ReplyRequest(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str = "merchant"
    message: str
    received_at: str = ""
    turn_number: int = 2


# ---------------------------------------------------------------------------
# HTTP Endpoints
# ---------------------------------------------------------------------------


@app.get("/")
async def root() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "Vera AI Assistant (magicpin AI Challenge)",
        "endpoints": [
            "/v1/healthz",
            "/v1/metadata",
            "/v1/context",
            "/v1/tick",
            "/v1/reply",
            "/docs",
        ],
    }


@app.get("/v1/healthz")
async def healthz() -> dict[str, Any]:
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - state.start_time),
        "contexts_loaded": state.counts(),
    }


@app.get("/v1/metadata")
async def metadata() -> dict[str, Any]:
    client = GeminiClient()
    return {
        "team_name": "Vera Grounded Pipeline",
        "team_members": ["Sahil"],
        "model": client.model,
        "approach": (
            "4-stage grounded composer: eligibility gate -> deterministic peer/digest "
            "fact grounder -> Gemini JSON composer + multi-turn state machine -> guardrail verifier"
        ),
        "contact_email": "team@example.com",
        "version": "1.0.0",
        "submitted_at": "2026-04-26T08:00:00Z",
    }


@app.post("/v1/context")
async def push_context(body: ContextPushRequest) -> JSONResponse:
    if body.scope not in VALID_SCOPES:
        return JSONResponse(
            status_code=400,
            content={
                "accepted": False,
                "reason": "invalid_scope",
                "details": f"scope must be one of {sorted(VALID_SCOPES)}",
            },
        )

    key = (body.scope, body.context_id)
    existing = state.contexts.get(key)
    if existing and existing["version"] >= body.version:
        return JSONResponse(
            status_code=409,
            content={
                "accepted": False,
                "reason": "stale_version",
                "current_version": existing["version"],
            },
        )

    state.contexts[key] = {
        "version": body.version,
        "payload": body.payload,
        "delivered_at": body.delivered_at,
    }
    return JSONResponse(
        status_code=200,
        content={
            "accepted": True,
            "ack_id": f"ack_{body.context_id}_v{body.version}",
            "stored_at": _utc_now_iso(),
        },
    )


@app.post("/v1/tick")
async def tick(body: TickRequest) -> dict[str, Any]:
    tick_start = time.time()
    candidates: list[tuple[int, float, str, dict, dict, dict, Optional[dict]]] = []

    for trg_id in body.available_triggers:
        trg = state.get_payload("trigger", trg_id)
        if not trg:
            continue
        mid = trg.get("merchant_id")
        merchant = state.get_payload("merchant", mid)
        if not merchant:
            continue
        category = state.get_payload("category", merchant.get("category_slug"))
        if not category:
            continue
        cid = trg.get("customer_id")
        customer = state.get_payload("customer", cid) if cid else None

        eligible, _reason = check_tick_eligibility(
            trigger=trg,
            merchant=merchant,
            customer=customer,
            now_iso=body.now,
            suppressed_keys=state.suppressed_keys,
            opted_out_merchants=state.opted_out_merchants,
            # available_triggers are explicitly marked "active right now" by the judge
            enforce_expiry=False,
        )
        if not eligible:
            continue

        urgency = int(trg.get("urgency", 2))
        exp_dt = parse_iso(trg.get("expires_at"))
        exp_ts = exp_dt.timestamp() if exp_dt else float("inf")
        candidates.append((-urgency, exp_ts, trg_id, trg, merchant, category, customer))

    # Prioritize highest urgency and earliest expiry; cap 1 action per target per tick
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    selected: list[tuple[str, dict, dict, dict, Optional[dict]]] = []
    seen_targets: set[tuple[str, Optional[str]]] = set()

    for _, _, trg_id, trg, merchant, category, customer in candidates:
        target_key = (merchant.get("merchant_id", ""), trg.get("customer_id"))
        if target_key in seen_targets:
            continue
        seen_targets.add(target_key)
        selected.append((trg_id, trg, merchant, category, customer))
        if len(selected) >= MAX_ACTIONS_PER_TICK:
            break

    if not selected:
        return {"actions": []}

    # Compose actions concurrently within soft deadline
    async def _compose_one(
        trg_id: str,
        trg: dict[str, Any],
        merchant: dict[str, Any],
        category: dict[str, Any],
        customer: Optional[dict[str, Any]],
    ) -> Optional[dict[str, Any]]:
        if time.time() - tick_start > TICK_SOFT_DEADLINE_SECONDS:
            return None
        mid = merchant.get("merchant_id", "")
        cid = trg.get("customer_id")
        conv_id = f"conv_{cid or mid}_{trg_id}"
        if conv_id in state.conversations:
            conv_id = f"{conv_id}_{int(time.time() * 1000)}"

        composed = await asyncio.to_thread(
            compose_message,
            category,
            merchant,
            trg,
            customer,
        )
        supp_key = composed["suppression_key"]
        if supp_key:
            state.suppressed_keys.add(supp_key)

        state.conversations[conv_id] = ConversationState(
            conversation_id=conv_id,
            merchant_id=mid,
            customer_id=cid,
            category=category,
            merchant=merchant,
            trigger=trg,
            customer=customer,
            turns=[{"from": "bot", "message": composed["body"]}],
            status="active",
        )
        return {
            "conversation_id": conv_id,
            "merchant_id": mid,
            "customer_id": cid,
            "send_as": composed["send_as"],
            "trigger_id": trg_id,
            "template_name": composed["template_name"],
            "template_params": composed["template_params"],
            "body": composed["body"],
            "cta": composed["cta"],
            "suppression_key": supp_key,
            "rationale": composed["rationale"],
        }

    results = await asyncio.gather(
        *[_compose_one(*item) for item in selected],
        return_exceptions=False,
    )
    actions = [r for r in results if r is not None]
    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyRequest) -> dict[str, Any]:
    conv = state.conversations.get(body.conversation_id)
    if conv is None:
        merchant = state.get_payload("merchant", body.merchant_id) or {
            "merchant_id": body.merchant_id or "unknown",
            "identity": {"name": "your business"},
        }
        category = state.get_payload("category", merchant.get("category_slug")) or {}
        customer = state.get_payload("customer", body.customer_id)
        conv = ConversationState(
            conversation_id=body.conversation_id,
            merchant_id=merchant.get("merchant_id", body.merchant_id or "unknown"),
            customer_id=body.customer_id,
            category=category,
            merchant=merchant,
            customer=customer,
        )
        state.conversations[body.conversation_id] = conv
    else:
        # Refresh merchant/category/customer if a newer version was pushed mid-conversation
        if conv.merchant_id:
            latest_m = state.get_payload("merchant", conv.merchant_id)
            if latest_m:
                conv.merchant = latest_m
                latest_cat = state.get_payload("category", latest_m.get("category_slug"))
                if latest_cat:
                    conv.category = latest_cat
        if conv.customer_id:
            latest_c = state.get_payload("customer", conv.customer_id)
            if latest_c:
                conv.customer = latest_c

    if not body.message.strip():
        raise HTTPException(status_code=400, detail="message must not be empty")

    # Track explicit merchant opt-out across future ticks
    if _matches_any(body.message, HOSTILE_OR_OPTOUT_PATTERNS) and conv.merchant_id:
        state.opted_out_merchants.add(conv.merchant_id)

    return await asyncio.to_thread(
        respond,
        conv,
        body.message,
        None,
        state.merchant_auto_reply_tracker,
    )


@app.post("/v1/teardown")
async def teardown() -> dict[str, Any]:
    state.reset()
    return {"status": "wiped", "timestamp": _utc_now_iso()}
