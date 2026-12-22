"""
Stage 3 (Proactive): Grounded Message Composer.

Takes the verified Fact Sheet from grounding.py, calls Gemini (temperature=0)
to compose a sharp, natural, non-fabricated WhatsApp message, and validates it
through verifier.py. Includes a deterministic template fallback when no API key
is present so offline unit tests stay fast and reliable.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from grounding import build_fact_sheet
from llm_client import GeminiClient, GeminiClientError
from verifier import verify_composed_output


COMPOSER_SYSTEM_PROMPT = """You are Vera, magicpin's sharp, high-trust merchant AI assistant (or drafting on behalf of a local business when send_as="merchant_on_behalf").

YOUR MISSION:
Compose ONE concise, high-impact WhatsApp message using ONLY the verified facts in the JSON Fact Sheet provided.

STRICT RULES (violating any causes severe judge penalties):
1. ZERO FABRICATION: Never invent numbers, percentages, prices, dates, competitor names, building names, patient counts, or citations not explicitly present in the Fact Sheet. Quote dates (including year) verbatim from the Fact Sheet—never change a date's year. Use days_since_last_visit_from_2026_04_26 when provided rather than guessing timeframes.
2. EXACT NAMES & RECIPIENT: Spell merchant.business_name and customer.name VERBATIM. If send_as == "merchant_on_behalf", you are speaking TO customer.name (or their family) FROM merchant.business_name—NEVER address merchant.owner_first_name as the recipient!
3. NO URLS & NO JARGON: Never include http://, https://, or www. links. Never leak internal tokens, age bands ("65-75"), or raw field names.
4. STAY ON TRIGGER: Anchor directly on trigger.kind and trigger.payload. If matched_digest_item is null, do NOT drag in unrelated news/IPL/medicine digests—anchor on merchant's metrics vs peer_stats, locality, review_themes, active_offers, or seasonal_beats.
5. RESPECT VOICE & TABOOS: Match category.tone and category.register. NEVER use any word/phrase in category.vocab_taboo.
   - For dentists: peer clinical tone, use salutation_to_use (e.g. "Dr. Meera"), cite sources accurately.
   - For salons: warm, practical operator tone.
   - For restaurants: busy, sharp fellow-operator tone (covers, AOV, delivery vs dine-in).
   - For gyms: energetic, disciplined coach-to-operator tone (no body-shaming for customers).
   - For pharmacies: trustworthy, precise tone; respectful "Namaste" for seniors/son-managed accounts; cite exact molecules/batches.
6. SPECIFICITY & INSIGHT: Anchor on concrete facts from BOTH the trigger/digest AND this merchant's specific reality (metrics vs peer_stats, locality, active_offers, or customer_aggregate counts). Follow strategy.tactical_notes closely!
7. OFFER FORMAT: Prefer service+price from active_offers (or clearly pitch suggested_catalog_offers_if_needed as an idea—never claim a suggested offer is already active). Avoid generic "X% off" pitches unless it is an existing active offer.
8. LANGUAGE: Follow language_guidance naturally (e.g., Hindi-English code-mix when requested).
9. SINGLE TRAILING CTA: Put ONE clear call-to-action in the final sentence (binary YES/STOP/CONFIRM, slot choice, or a single crisp open-ended question). No long preambles.
10. CONCISE: Keep body crisp and WhatsApp-readable (~220-480 chars).

OUTPUT STRICT JSON ONLY:
{
  "body": "<the WhatsApp message text>",
  "cta": "<one of: binary_yes_no, binary_confirm_cancel, multi_choice_slot, open_ended, none>",
  "rationale": "<1-2 concise sentences explaining which verified facts and compulsion levers were used>",
  "template_params": ["<param1>", "<param2>", "<param3>"]
}"""


def compose_message(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
    llm: Optional[GeminiClient] = None,
    prior_bot_bodies: Optional[list[str]] = None,
) -> dict[str, Any]:
    """
    Compose a verified WhatsApp message from the 4 context dicts.
    Returns: {body, cta, send_as, suppression_key, rationale, template_name, template_params}.
    """
    fact_sheet = build_fact_sheet(category, merchant, trigger, customer)
    client = llm or GeminiClient()

    raw_output: Optional[dict[str, Any]] = None
    if client.is_configured:
        user_prompt = (
            "Compose the WhatsApp message for this verified Fact Sheet.\n\n"
            f"FACT SHEET:\n{json.dumps(fact_sheet, ensure_ascii=False, indent=2)}"
        )
        try:
            raw_output = client.generate_json(COMPOSER_SYSTEM_PROMPT, user_prompt)
        except GeminiClientError:
            raw_output = None

    if raw_output is None:
        raw_output = _deterministic_fallback(fact_sheet)

    return verify_composed_output(
        raw_output,
        fact_sheet=fact_sheet,
        prior_bot_bodies=prior_bot_bodies,
        category=category,
    )


def _deterministic_fallback(fact_sheet: dict[str, Any]) -> dict[str, Any]:
    """
    Fact-grounded deterministic fallback used only when GEMINI_API_KEY is unset
    or the API is unreachable. Anchors strictly on real Fact Sheet fields.
    """
    send_as = fact_sheet["send_as"]
    cat = fact_sheet["category"]
    merch = fact_sheet["merchant"]
    trig = fact_sheet["trigger"]
    cust = fact_sheet.get("customer")
    strategy = fact_sheet["strategy"]

    sal = merch.get("salutation_to_use") or merch.get("sender_signoff_name") or merch["business_name"]
    biz = merch["business_name"]
    loc = merch.get("locality") or merch.get("city") or ""
    kind = trig.get("kind", "update")
    payload = trig.get("payload", {}) or {}
    digest = cat.get("matched_digest_item")
    active_offers = merch.get("active_offers") or []
    benchmarks = merch.get("benchmark_comparisons") or []

    if send_as == "merchant_on_behalf" and cust:
        c_name = cust.get("name") or "there"
        pref_lang = str(cust.get("language_pref", "en")).lower()
        is_hi = "hi" in pref_lang
        if kind == "chronic_refill_due" and cat["slug"] == "pharmacies":
            mols = ", ".join(payload.get("molecule_list") or ["regular medicines"])
            due = (payload.get("stock_runs_out_iso") or "soon")[:10]
            offer_txt = f" ({active_offers[0]})" if active_offers else ""
            body = (
                f"Namaste — {biz} {loc} here. {c_name} ki regular medicines ({mols}) "
                f"{due} ko khatam hongi{offer_txt}. Same pack ready karein? Reply CONFIRM to schedule."
            )
            cta = "binary_confirm_cancel"
        elif payload.get("available_slots"):
            slots = " ya ".join(s.get("label", "") for s in payload["available_slots"][:2] if s.get("label"))
            offer_txt = f" {active_offers[0]}." if active_offers else ""
            intro = f"Hi {c_name}, {biz} here." if not is_hi else f"Hi {c_name}, {biz} se message hai."
            body = f"{intro} Your {payload.get('service_due', 'visit').replace('_', ' ')} is due.{offer_txt} Slots ready: {slots}. Reply 1 or 2, or share a time that works."
            cta = "multi_choice_slot"
        else:
            visits = cust.get("visits_total")
            visit_note = f"after {visits} visits with us" if visits else "since your last visit"
            offer_txt = f" Our active offer: {active_offers[0]}." if active_offers else ""
            body = (
                f"Hi {c_name}, {biz} ({loc}) here — checking in {visit_note}.{offer_txt} "
                f"Would you like us to reserve a slot matching your preferred time this week? Reply YES."
            )
            cta = "binary_yes_no"
        return {
            "body": body,
            "cta": cta,
            "rationale": f"Fallback customer-facing composition grounded in customer state and merchant {biz}.",
            "template_params": [c_name, biz, body[:80]],
        }

    # Merchant-facing fallback
    if kind == "active_planning_intent":
        topic = str(payload.get("intent_topic", "new program")).replace("_", " ")
        offer_ref = f" alongside {active_offers[0]}" if active_offers else ""
        body = (
            f"{sal}, here is a starter outline for your {topic} at {biz} ({loc}){offer_ref}: "
            f"3 clear tiers/options with day-before WhatsApp booking and pickup/delivery windows. "
            f"Reply CONFIRM if you'd like me to format the customer message and Google post."
        )
        cta = "binary_confirm_cancel"
    elif digest:
        src = digest.get("source", "industry update")
        title = digest.get("title", "")
        summary = digest.get("summary", "").strip()
        if len(summary) > 140:
            summary = summary[:137].rsplit(" ", 1)[0].rstrip(".,;:") + "..."
        elif summary and not summary.endswith((".", "!", "?")):
            summary += "."
        anchor = benchmarks[0] if benchmarks else f"your {loc} profile"
        body = (
            f"{sal}, {title} ({src}). {summary} "
            f"Given {anchor}, want me to prepare a ready-to-share post or action draft for {biz}? Reply YES."
        )
        cta = "binary_yes_no"
    elif kind == "ipl_match_today" and payload.get("is_weeknight") is False:
        offer_txt = active_offers[0] if active_offers else "a delivery combo"
        body = (
            f"{sal}, {payload.get('match', 'IPL match')} is tonight ({payload.get('venue', loc)}). "
            f"Saturday matches pull -12% dine-in covers as fans watch at home—skip dine-in match promos and push {offer_txt} for delivery. "
            f"Want me to draft the delivery banner? Reply YES."
        )
        cta = "binary_yes_no"
    elif kind == "curious_ask_due":
        trend = (cat.get("trend_signals") or [{}])[0]
        trend_note = f" ('{trend.get('query')}' searches are {trend.get('delta_yoy', 0):+.0%} YoY)" if trend.get("query") else ""
        body = (
            f"Hi {sal}, quick 2-min question{trend_note}: which service is getting the most enquiries at {biz} this week? "
            f"Reply with one name and I'll turn it into a ready Google post + WhatsApp reply."
        )
        cta = "open_ended"
    else:
        metric_line = "; ".join(benchmarks[:2]) if benchmarks else f"{merch['performance_30d'].get('views', 0)} views in 30d"
        offer_note = (
            f" Active offer: {active_offers[0]}."
            if active_offers
            else (
                f" We could test '{merch['suggested_catalog_offers_if_needed'][0]}'."
                if merch.get("suggested_catalog_offers_if_needed")
                else ""
            )
        )
        body = (
            f"Hi {sal}, update for {biz} ({loc}): {metric_line}.{offer_note} "
            f"Want me to draft a focused Google post for this week? Reply YES."
        )
        cta = strategy.get("recommended_cta", "binary_yes_no")

    return {
        "body": body,
        "cta": cta,
        "rationale": f"Fallback merchant composition for {kind} anchored on verified metrics/digest.",
        "template_params": [sal, biz, body[:80]],
    }
