"""
Stage 4: Deterministic Post-LLM Verifier & Repair Guard.

Catches operational and rubric penalties before any message leaves the bot:
- URLs in body (-3 penalty in Meta template / simulator rules)
- Internal snake_case jargon leaks (-1 penalty)
- Category vocab_taboo violations
- Verbatim repetition in the same conversation (-2 penalty)
- Qualifying questions leaked during explicit action-handoff mode
- Empty body / missing required metadata fields
"""

from __future__ import annotations

import re
from typing import Any, Optional


URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)

INTERNAL_JARGON_REPLACEMENTS = {
    "high_risk_adult_cohort": "high-risk adult patients",
    "ctr_below_peer_median": "click-through rate below local peers",
    "lapsed_soft": "due for a follow-up visit",
    "lapsed_hard": "away for a while",
    "stale_posts": "outdated Google posts",
    "dormant_with_vera": "not connected recently",
    "merchant_on_behalf": "the business",
    "suppression_key": "message key",
    "trigger_id": "event",
    "customer_aggregate": "customer base",
    "active_planning_intent": "new program plan",
    "curious_ask_due": "weekly check-in",
    "reminder_opt_in": "reminder preference",
    "whatsapp_via_son": "WhatsApp",
    "whatsapp_via_parent": "WhatsApp",
}

QUALIFYING_PHRASES = [
    "would you",
    "do you",
    "can you tell",
    "what if",
    "how about",
]


def _clean_taboo_term(raw: str) -> str:
    """Strip explanatory parenthetical notes from category vocab_taboo entries."""
    return re.sub(r"\s*\([^)]*\)", "", raw).strip()


def sanitize_body(
    body: str,
    category: Optional[dict[str, Any]] = None,
    prior_bot_bodies: Optional[list[str]] = None,
    action_mode: bool = False,
) -> tuple[str, list[str]]:
    """
    Deterministically sanitize a composed message body.
    Returns (cleaned_body, list_of_repairs_applied).
    """
    repairs: list[str] = []
    text = (body or "").strip()

    # 1. Remove any URLs (-3 penalty)
    if URL_PATTERN.search(text):
        text = URL_PATTERN.sub("", text)
        text = re.sub(r"\s{2,}", " ", text).strip()
        repairs.append("stripped_url")

    # 2. Replace any leaked internal snake_case jargon (-1 penalty)
    for token, replacement in INTERNAL_JARGON_REPLACEMENTS.items():
        if re.search(rf"\b{re.escape(token)}\b", text, re.IGNORECASE):
            text = re.sub(rf"\b{re.escape(token)}\b", replacement, text, flags=re.IGNORECASE)
            repairs.append(f"replaced_jargon:{token}")

    # 3. Guard against category vocab_taboo terms
    if category:
        voice = category.get("voice", {}) or {}
        taboos = voice.get("vocab_taboo") or voice.get("taboos") or []
        for raw_taboo in taboos:
            term = _clean_taboo_term(str(raw_taboo))
            if not term or len(term) < 4:
                continue
            if re.search(rf"\b{re.escape(term)}\b", text, re.IGNORECASE):
                text = re.sub(rf"\b{re.escape(term)}\b", "trusted", text, flags=re.IGNORECASE)
                repairs.append(f"replaced_taboo:{term}")

    # 4. In explicit action-execution mode, avoid trailing/embedded qualifying phrasings
    if action_mode:
        for phrase in QUALIFYING_PHRASES:
            if phrase in text.lower():
                if phrase in {"would you", "do you", "can you tell"}:
                    text = re.sub(re.escape(phrase), "please", text, flags=re.IGNORECASE)
                else:
                    text = re.sub(re.escape(phrase), "here is", text, flags=re.IGNORECASE)
                repairs.append(f"removed_qualifying_phrase:{phrase}")

    # 5. Anti-repetition against prior bot bodies in the same conversation (-2 penalty)
    if prior_bot_bodies:
        normalized = " ".join(text.lower().split())
        prior_norms = {" ".join(b.lower().split()) for b in prior_bot_bodies if b}
        if normalized in prior_norms:
            text = f"Following up on my earlier note — {text}"
            repairs.append("deduped_verbatim_repeat")

    # Normalize whitespace cleanly while preserving intentional newlines
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in text.splitlines()]
    text = "\n".join(ln for ln in lines if ln).strip()
    return text, repairs


def verify_composed_output(
    result: dict[str, Any],
    fact_sheet: dict[str, Any],
    prior_bot_bodies: Optional[list[str]] = None,
    category: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Ensure every required ComposedMessage field is valid, safe, and non-empty."""
    body, repairs = sanitize_body(
        str(result.get("body", "")),
        category=category,
        prior_bot_bodies=prior_bot_bodies,
    )
    if not body:
        sal = fact_sheet["merchant"].get("salutation_to_use") or fact_sheet["merchant"].get("sender_signoff_name") or "there"
        body = f"Hi {sal}, quick update on your profile — reply YES if you'd like me to share the details."
        repairs.append("fallback_nonempty_body")

    send_as = result.get("send_as") or fact_sheet.get("send_as") or "vera"
    if send_as not in {"vera", "merchant_on_behalf"}:
        send_as = fact_sheet.get("send_as", "vera")

    cta = str(result.get("cta") or fact_sheet["strategy"]["recommended_cta"] or "open_ended").strip()
    suppression_key = str(
        result.get("suppression_key")
        or fact_sheet["trigger"].get("suppression_key")
        or f"{fact_sheet['trigger'].get('kind', 'nudge')}:{fact_sheet['merchant'].get('merchant_id', 'm')}"
    ).strip()

    rationale = str(result.get("rationale") or "").strip()
    if not rationale:
        rationale = (
            f"Grounded {fact_sheet['trigger'].get('kind')} message using "
            f"{', '.join(fact_sheet['strategy'].get('levers', ['specificity']))}."
        )
    if repairs:
        rationale = f"{rationale} [Guardrails applied: {', '.join(repairs)}]"

    template_name = str(
        result.get("template_name")
        or fact_sheet["strategy"].get("template_name")
        or "vera_engagement_v1"
    )
    raw_params = result.get("template_params")
    if isinstance(raw_params, list) and raw_params:
        template_params = [str(p) for p in raw_params[:5]]
    else:
        sal = fact_sheet["merchant"].get("salutation_to_use") or fact_sheet["merchant"].get("sender_signoff_name") or "there"
        template_params = [sal, body[:120], cta]

    return {
        "body": body,
        "cta": cta,
        "send_as": send_as,
        "suppression_key": suppression_key,
        "rationale": rationale,
        "template_name": template_name,
        "template_params": template_params,
    }
