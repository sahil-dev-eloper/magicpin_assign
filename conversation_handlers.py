"""
Stage 3 (Multi-Turn): Stateful Conversation Handler & Reply State Machine.

Handles /v1/reply and standalone conversation_handlers.respond(state, message):
1. Hostility / Opt-out detection -> immediate "end" + merchant suppression.
2. Auto-reply detection (per-conversation AND cross-conversation per merchant) ->
   1st detection: "wait" (14400s), 2nd+ detection: "end".
3. Busy / Call-later detection -> "wait" (1800s-14400s).
4. Explicit intent-to-action handoff -> switches straight to ACTION_EXECUTION
   (zero further qualifying questions).
5. Off-topic / curveball handling & dynamic mid-chat language matching via Gemini.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from grounding import format_salutation, humanize_signal
from llm_client import GeminiClient, GeminiClientError
from verifier import sanitize_body


AUTO_REPLY_PATTERNS = [
    r"thank you for contacting",
    r"thanks for contacting",
    r"our team will respond shortly",
    r"we will get back to you",
    r"automated (?:assistant|reply|response|message)",
    r"auto[- ]?reply",
    r"currently (?:unavailable|away|busy)",
    r"out of office",
    r"hamari team tak pahuncha",
    r"jaankari ke liye.*shukriya",
    r"main ek automated",
]

HOSTILE_OR_OPTOUT_PATTERNS = [
    r"\bstop messaging\b",
    r"\bstop sending\b",
    r"\bunsubscribe\b",
    r"\bnot interested\b",
    r"\bdon'?t message\b",
    r"\bdo not message\b",
    r"\bstop bothering\b",
    r"\buseless spam\b",
    r"\bspam\b",
    r"\bblock(?:ing)? you\b",
    r"\bband karo\b",
    r"\bmat bhejo\b",
]

WAIT_REQUEST_PATTERNS = [
    r"\bcall me later\b",
    r"\btalk later\b",
    r"\blater today\b",
    r"\bbusy right now\b",
    r"\bin a meeting\b",
    r"\bbaad mein\b",
    r"\bsubah baat\b",
    r"\btomorrow\b",
    r"\bkal baat\b",
]

INTENT_COMMITMENT_PATTERNS = [
    r"\blet'?s do it\b",
    r"\bok(?:ay)? do it\b",
    r"\bgo ahead\b",
    r"\bwhat'?s next\b",
    r"\bwhats next\b",
    r"\byes please\b",
    r"\byes send\b",
    r"^\s*yes\b",
    r"^\s*ok(?:ay)?\b",
    r"^\s*confirm\b",
    r"^\s*haan\b",
    r"\bkar do\b",
    r"\bchalo\b",
    r"\bplease update\b",
    r"\bplease check\b",
    r"\bwant to join\b",
    r"\bjudrna hai\b",
    r"\bsend me\b",
    r"\bdraft\b",
]


REPLY_SYSTEM_PROMPT = """You are Vera, magicpin's WhatsApp assistant replying inside an ongoing conversation.

RULES:
1. NO URLS, NO INTERNAL SNAKE_CASE JARGON, NO FABRICATED FACTS.
2. LANGUAGE MATCH: Reply in the same language/code-mix the merchant just used (if they wrote in Hindi/Hinglish, match Hinglish; otherwise match English/merchant preference).
3. IF mode == "ACTION_EXECUTION":
   - The merchant ALREADY said YES / committed.
   - Immediately deliver the concrete next action, draft, or confirmation summary using facts from context.
   - NEVER ask a qualifying question (do NOT ask "would you like...", "do you want...", "can you tell me...", "how about...", "what if..."). End with an action confirmation ("Reply CONFIRM to publish/send" or "Done—live/ready now").
4. IF mode == "CONVERSATION":
   - If the merchant asked an off-topic question (e.g., GST filing, tax, unrelated personal tasks), politely decline in ONE short clause ("I'll leave GST filing to your CA—outside what I handle directly.") and immediately pivot back to the active Vera topic.
   - Keep replies crisp (1-3 short sentences), direct, and do NOT repeat earlier messages verbatim.

OUTPUT STRICT JSON ONLY:
{
  "action": "send",
  "body": "<reply text>",
  "cta": "<binary_confirm_cancel | binary_yes_no | open_ended | none>",
  "rationale": "<1 concise sentence explaining the move>"
}"""


@dataclass
class ConversationState:
    conversation_id: str
    merchant_id: str
    customer_id: Optional[str] = None
    category: dict[str, Any] = field(default_factory=dict)
    merchant: dict[str, Any] = field(default_factory=dict)
    trigger: dict[str, Any] = field(default_factory=dict)
    customer: Optional[dict[str, Any]] = None
    turns: list[dict[str, Any]] = field(default_factory=list)
    auto_reply_count: int = 0
    status: str = "active"  # active | waiting | ended


def _matches_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(pat, text, re.IGNORECASE) for pat in patterns)


def _normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def is_auto_reply(message: str, prior_merchant_messages: list[str]) -> bool:
    """Detect WA Business canned auto-replies or verbatim repeats."""
    if _matches_any(message, AUTO_REPLY_PATTERNS):
        return True
    norm = _normalize_text(message)
    if norm and len(norm) > 15:
        prior_norms = {_normalize_text(m) for m in prior_merchant_messages}
        if norm in prior_norms:
            return True
    return False


def respond(
    state: ConversationState,
    merchant_message: str,
    llm: Optional[GeminiClient] = None,
    merchant_auto_reply_tracker: Optional[dict[tuple[str, str], int]] = None,
) -> dict[str, Any]:
    """
    Decide the next move for an inbound merchant/customer reply.
    Returns a dict valid for POST /v1/reply:
      - {"action": "send", "body": ..., "cta": ..., "rationale": ...}
      - {"action": "wait", "wait_seconds": ..., "rationale": ...}
      - {"action": "end", "rationale": ...}
    """
    msg = (merchant_message or "").strip()
    prior_merchant_msgs = [t["message"] for t in state.turns if t.get("from") in {"merchant", "customer"}]
    prior_bot_bodies = [t["message"] for t in state.turns if t.get("from") == "bot"]

    state.turns.append({"from": "merchant", "message": msg})

    # 1. Hostile / explicit opt-out -> immediate graceful end
    if _matches_any(msg, HOSTILE_OR_OPTOUT_PATTERNS):
        state.status = "ended"
        return {
            "action": "end",
            "rationale": "Merchant explicitly opted out or expressed frustration; closing conversation gracefully and suppressing future nudges.",
        }

    # 2. Auto-reply detection (tracks per conversation AND per merchant+text)
    if is_auto_reply(msg, prior_merchant_msgs):
        state.auto_reply_count += 1
        norm_msg = _normalize_text(msg)
        tracker_count = state.auto_reply_count
        if merchant_auto_reply_tracker is not None:
            key = (state.merchant_id, norm_msg)
            merchant_auto_reply_tracker[key] = merchant_auto_reply_tracker.get(key, 0) + 1
            tracker_count = max(tracker_count, merchant_auto_reply_tracker[key])

        if tracker_count >= 2:
            state.status = "ended"
            return {
                "action": "end",
                "rationale": f"Detected repeated WhatsApp auto-reply ({tracker_count}x); ending conversation to avoid wasting turns.",
            }
        state.status = "waiting"
        return {
            "action": "wait",
            "wait_seconds": 14400,
            "rationale": "Detected canned WhatsApp Business auto-reply; backing off 4 hours before retrying.",
        }

    # 3. Merchant explicitly asks to talk later / is busy
    if _matches_any(msg, WAIT_REQUEST_PATTERNS) and not _matches_any(msg, INTENT_COMMITMENT_PATTERNS):
        state.status = "waiting"
        return {
            "action": "wait",
            "wait_seconds": 7200,
            "rationale": "Merchant indicated they are busy right now; backing off 2 hours.",
        }

    # 4. Intent transition vs normal conversation
    action_mode = _matches_any(msg, INTENT_COMMITMENT_PATTERNS)
    mode_label = "ACTION_EXECUTION" if action_mode else "CONVERSATION"

    client = llm or GeminiClient()
    parsed: Optional[dict[str, Any]] = None
    if client.is_configured:
        ident = state.merchant.get("identity", {}) or {}
        sal = format_salutation(
            state.category.get("slug", state.merchant.get("category_slug", "")),
            ident.get("owner_first_name", ""),
            ident.get("name", "your business"),
        )
        context_summary = {
            "mode": mode_label,
            "merchant_name": ident.get("name", "your business"),
            "salutation": sal,
            "city": ident.get("city"),
            "locality": ident.get("locality"),
            "category": state.category.get("slug", state.merchant.get("category_slug", "")),
            "active_offers": [o.get("title") for o in (state.merchant.get("offers") or []) if o.get("status") == "active"],
            "signals_humanized": [humanize_signal(s) for s in (state.merchant.get("signals") or [])],
            "trigger_kind": state.trigger.get("kind"),
            "trigger_payload": state.trigger.get("payload", {}),
            "conversation_so_far": state.turns[-6:],
            "latest_merchant_message": msg,
        }
        try:
            parsed = client.generate_json(
                REPLY_SYSTEM_PROMPT,
                f"Respond to latest_merchant_message:\n{json.dumps(context_summary, ensure_ascii=False, indent=2)}",
                max_output_tokens=600,
            )
        except GeminiClientError:
            parsed = None

    if parsed is None:
        parsed = _deterministic_reply_fallback(state, msg, action_mode)

    clean_body, repairs = sanitize_body(
        str(parsed.get("body", "")),
        category=state.category,
        prior_bot_bodies=prior_bot_bodies,
        action_mode=action_mode,
    )
    if not clean_body:
        clean_body = "Done — preparing the draft for you now. Reply CONFIRM to publish."

    cta = str(parsed.get("cta") or ("binary_confirm_cancel" if action_mode else "open_ended"))
    rationale = str(parsed.get("rationale") or f"Responded in {mode_label} mode.")
    if repairs:
        rationale = f"{rationale} [Guardrails: {', '.join(repairs)}]"

    state.turns.append({"from": "bot", "message": clean_body})
    state.status = "active"
    return {
        "action": "send",
        "body": clean_body,
        "cta": cta,
        "rationale": rationale,
    }


def _deterministic_reply_fallback(
    state: ConversationState,
    msg: str,
    action_mode: bool,
) -> dict[str, Any]:
    """Safe offline fallback for /v1/reply when GEMINI_API_KEY is unset."""
    ident = state.merchant.get("identity", {}) or {}
    biz = ident.get("name", "your business")
    offers = [o.get("title") for o in (state.merchant.get("offers") or []) if o.get("status") == "active"]
    offer_str = offers[0] if offers else "your latest update"
    msg_lower = msg.lower()

    if action_mode:
        return {
            "action": "send",
            "body": (
                f"Done — drafting this for {biz} now featuring {offer_str}. "
                f"Here is the ready preview to review; reply CONFIRM and I will proceed with publishing."
            ),
            "cta": "binary_confirm_cancel",
            "rationale": "Merchant committed explicitly; switched directly to action execution with zero qualifying questions.",
        }

    # Off-topic curveball check (e.g. GST, tax, unrelated requests)
    if any(k in msg_lower for k in ["gst", "tax", "itr", "loan", "personal", "weather"]):
        return {
            "action": "send",
            "body": (
                f"I'll have to leave that to your CA or specialist—it's outside what I can handle directly. "
                f"Coming back to {biz} ({offer_str}), shall I go ahead and prepare your post draft?"
            ),
            "cta": "binary_yes_no",
            "rationale": "Politely declined out-of-scope request and redirected back to the active Vera thread.",
        }

    return {
        "action": "send",
        "body": (
            f"Got it — noted for {biz}. I can prepare the exact Google post and customer WhatsApp draft around {offer_str}. "
            f"Say GO whenever you're ready for the preview."
        ),
        "cta": "binary_yes_no",
        "rationale": "Acknowledged merchant message and offered low-friction next step.",
    }
