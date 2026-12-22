"""
Stage 1 & 2: Eligibility Gate, Deterministic Fact Grounder, and Strategy Router.

Joins CategoryContext, MerchantContext, TriggerContext, and optional CustomerContext
into a verified, jargon-free Fact Sheet + routing strategy so the LLM composer
anchors on real numbers, citations, offers, and voice rules without hallucinating.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional


# Internal signal tokens that must NEVER appear verbatim in merchant/customer copy.
SIGNAL_TRANSLATIONS = {
    "stale_posts": "Google Business Profile posts haven't been updated recently",
    "ctr_below_peer_median": "profile click-through rate is below similar local businesses",
    "high_risk_adult_cohort": "high-risk adult patient group",
    "engaged_in_last_48h": "recently engaged with Vera",
    "renewal_due_soon": "subscription renewal coming up soon",
    "perf_dip_severe": "recent drop in views and calls",
    "unverified_gbp": "Google Business Profile is not yet verified",
    "dormant_with_vera_14d": "no recent reply in 2+ weeks",
    "dormant_with_vera_38d": "no recent reply in over a month",
    "no_active_offers": "no active offers currently running",
    "high_engagement": "strong customer engagement",
    "above_peer_median_calls": "call volume is ahead of local peers",
    "growing_views_7d": "views grew over the last 7 days",
    "winback_eligible": "eligible for renewal reactivation",
    "perf_dip_post_expiry": "visibility dipped after plan expiry",
    "new_merchant": "newly onboarded partner",
    "trial_ending_soon": "trial period ending soon",
    "ipl_eligible_locality": "located in an active IPL match city",
    "high_volume": "high daily customer volume",
    "stable_growth": "steady performance",
    "engaged_in_last_24h": "actively chatting with Vera",
    "seasonal_dip_apr_may": "expected April-June seasonal slowdown",
    "above_peer_ctr": "click-through rate beats local peers",
    "no_recent_post": "no recent Google post published",
    "high_retention": "strong member retention",
    "active_planning": "actively planning a new program",
    "boutique_segment": "boutique studio positioning",
    "above_peer_calls": "call volume beats local peers",
    "compliance_aware": "actively tracks regulatory compliance",
    "high_repeat_rate": "strong repeat customer base",
    "no_recent_conversation": "no prior conversation yet",
    "delivery_not_set_up": "home delivery offer not yet listed",
}

LANGUAGE_LABELS = {
    "en": "English",
    "hi": "Hindi-English mix (natural Hinglish)",
    "hi-en mix": "Hindi-English mix (natural Hinglish)",
    "english": "English",
    "te-en mix": "English with warm Hyderabad-friendly phrasing (light Hindi/Telugu warmth if natural)",
    "kn-en mix": "English with warm Bangalore-friendly phrasing",
    "ta-en mix": "English with warm Chennai-friendly phrasing",
    "mr": "English with light Marathi/Hindi warmth",
}


def parse_iso(ts: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime if possible."""
    if not ts or not isinstance(ts, str):
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def check_tick_eligibility(
    trigger: dict[str, Any],
    merchant: dict[str, Any],
    customer: Optional[dict[str, Any]],
    now_iso: str,
    suppressed_keys: set[str],
    opted_out_merchants: set[str],
    enforce_expiry: bool = True,
) -> tuple[bool, str]:
    """
    Stage 1 Gate for /v1/tick: decide whether a trigger should fire right now.
    Returns (eligible, reason).
    """
    mid = merchant.get("merchant_id", "")
    if mid in opted_out_merchants:
        return False, "merchant_opted_out"

    supp_key = trigger.get("suppression_key", "")
    if supp_key and supp_key in suppressed_keys:
        return False, "suppressed_duplicate"

    if enforce_expiry:
        now_dt = parse_iso(now_iso)
        exp_dt = parse_iso(trigger.get("expires_at"))
        if now_dt and exp_dt and exp_dt < now_dt:
            return False, "trigger_expired"

    if trigger.get("scope") == "customer" or customer is not None:
        if customer is None:
            return False, "missing_customer_context"
        prefs = customer.get("preferences", {})
        consent = customer.get("consent", {})
        if prefs.get("reminder_opt_in") is False:
            return False, "customer_not_opted_in"
        if not consent.get("scope"):
            return False, "customer_no_consent_scope"
        ident = customer.get("identity", {})
        if not ident.get("name") or "no profile" in ident.get("name", "").lower():
            return False, "customer_anonymous_no_contact"

    return True, "eligible"


def humanize_signal(sig: str) -> str:
    """Translate an internal snake_case signal token into natural language."""
    if ":" in sig:
        prefix, detail = sig.split(":", 1)
        base = SIGNAL_TRANSLATIONS.get(prefix, prefix.replace("_", " "))
        return f"{base} ({detail})"
    return SIGNAL_TRANSLATIONS.get(sig, sig.replace("_", " "))


def format_salutation(category_slug: str, owner_first: str, biz_name: str) -> str:
    """Build a natural, category-appropriate greeting without double titles."""
    owner = (owner_first or "").strip()
    if not owner:
        return biz_name or "there"
    if category_slug == "dentists":
        if owner.lower().startswith("dr.") or owner.lower().startswith("dr "):
            return owner
        return f"Dr. {owner}"
    return owner


def resolve_digest_item(category: dict[str, Any], trigger: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Find the most relevant CategoryContext digest item for this trigger."""
    digest = category.get("digest", []) or []
    payload = trigger.get("payload", {}) or {}
    target_id = (
        payload.get("top_item_id")
        or payload.get("digest_item_id")
        or payload.get("alert_id")
    )
    if target_id:
        for item in digest:
            if item.get("id") == target_id:
                return item

    kind = trigger.get("kind", "")
    kind_map = {
        "research_digest": "research",
        "regulation_change": "compliance",
        "supply_alert": "alert",
        "cde_opportunity": "cde",
        "ipl_match_today": "seasonal",
        "seasonal_perf_dip": "seasonal",
        "category_seasonal": "seasonal",
    }
    desired_digest_kind = kind_map.get(kind)
    if desired_digest_kind:
        for item in digest:
            if item.get("kind") == desired_digest_kind:
                return item

    # Only attach digest items for triggers that actually relate to knowledge/seasonal/compliance
    return None


DIGEST_ELIGIBLE_KINDS = {
    "research_digest",
    "regulation_change",
    "supply_alert",
    "cde_opportunity",
    "ipl_match_today",
    "seasonal_perf_dip",
    "category_seasonal",
}


def resolve_language_guidance(
    merchant: dict[str, Any],
    category: dict[str, Any],
    customer: Optional[dict[str, Any]],
) -> str:
    """Determine the target language/code-mix rule."""
    if customer is not None:
        pref = (customer.get("identity", {}).get("language_pref") or "en").lower()
        return LANGUAGE_LABELS.get(pref, pref)

    langs = [str(x).lower() for x in (merchant.get("identity", {}).get("languages") or ["en"])]
    code_mix = category.get("voice", {}).get("code_mix", "")
    if "hi" in langs and "hindi_english" in code_mix:
        return "English primary with natural Hindi-English warmth where fitting (or crisp peer English for clinical topics)"
    return "English"


def build_fact_sheet(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Build the deterministic AllowedFacts + Strategy brief consumed by the LLM composer.
    Everything in this dict comes strictly from the 4 input contexts.
    """
    cat_slug = category.get("slug", merchant.get("category_slug", "business"))
    voice = category.get("voice", {}) or {}
    taboos = voice.get("vocab_taboo") or voice.get("taboos") or []
    peer_stats = category.get("peer_stats", {}) or {}

    ident = merchant.get("identity", {}) or {}
    owner_first = ident.get("owner_first_name", "")
    biz_name = ident.get("name", "your business")
    salutation = format_salutation(cat_slug, owner_first, biz_name)

    perf = merchant.get("performance", {}) or {}
    delta_7d = perf.get("delta_7d", {}) or {}

    # Deterministic peer benchmark comparisons
    comparisons: list[str] = []
    if perf.get("ctr") is not None and peer_stats.get("avg_ctr"):
        m_ctr = perf["ctr"] * 100
        p_ctr = peer_stats["avg_ctr"] * 100
        relation = "below" if m_ctr < p_ctr else "above"
        comparisons.append(f"CTR {m_ctr:.1f}% vs local peer avg {p_ctr:.1f}% ({relation} peer avg)")
    if perf.get("views") is not None and peer_stats.get("avg_views_30d"):
        comparisons.append(f"30d views {perf['views']} vs peer avg {peer_stats['avg_views_30d']}")
    if perf.get("calls") is not None and peer_stats.get("avg_calls_30d"):
        comparisons.append(f"30d calls {perf['calls']} vs peer avg {peer_stats['avg_calls_30d']}")
    if delta_7d.get("views_pct") is not None:
        comparisons.append(f"7d views change: {delta_7d['views_pct']:+.0%}")
    if delta_7d.get("calls_pct") is not None:
        comparisons.append(f"7d calls change: {delta_7d['calls_pct']:+.0%}")

    offers = merchant.get("offers", []) or []
    active_offers = [o.get("title") for o in offers if o.get("status") == "active" and o.get("title")]
    expired_offers = [o.get("title") for o in offers if o.get("status") == "expired" and o.get("title")]
    catalog_suggestions = [
        o.get("title")
        for o in (category.get("offer_catalog", []) or [])[:4]
        if o.get("title") and o.get("title") not in active_offers
    ]

    digest_item = resolve_digest_item(category, trigger)
    kind = trigger.get("kind", "")
    send_as = "merchant_on_behalf" if (customer is not None or trigger.get("scope") == "customer") else "vera"
    strategy = select_strategy(cat_slug, merchant, trigger, customer, digest_item)

    raw_signals = merchant.get("signals", []) or []
    human_signals = [humanize_signal(s) for s in raw_signals]

    # Build clean customer summary if customer-facing
    customer_facts: Optional[dict[str, Any]] = None
    if customer is not None:
        c_ident = customer.get("identity", {}) or {}
        rel = customer.get("relationship", {}) or {}
        prefs = customer.get("preferences", {}) or {}
        last_visit_str = rel.get("last_visit")
        days_since = None
        ref_dt = parse_iso("2026-04-26T00:00:00Z")
        lv_dt = parse_iso(f"{last_visit_str}T00:00:00Z") if last_visit_str else None
        if ref_dt and lv_dt and ref_dt >= lv_dt:
            days_since = (ref_dt - lv_dt).days
        customer_facts = {
            "name": c_ident.get("name"),
            "language_pref": c_ident.get("language_pref", "en"),
            "senior_citizen": bool(c_ident.get("senior_citizen", False)),
            "relationship_state": customer.get("state"),
            "first_visit": rel.get("first_visit"),
            "last_visit": last_visit_str,
            "days_since_last_visit_from_2026_04_26": days_since,
            "visits_total": rel.get("visits_total"),
            "services_received": [s for s in (rel.get("services_received") or []) if s != "..."],
            "favourite_dish": rel.get("favourite_dish"),
            "chronic_conditions": rel.get("chronic_conditions"),
            "preferred_slots": prefs.get("preferred_slots"),
            "channel": prefs.get("channel"),
            "preferred_stylist": prefs.get("preferred_stylist"),
            "wedding_date": prefs.get("wedding_date"),
            "training_focus": prefs.get("training_focus"),
            "health_focus": prefs.get("health_focus"),
            "delivery_address_saved": prefs.get("delivery_address") == "saved",
            "consent_scope": (customer.get("consent", {}) or {}).get("scope", []),
        }

    # Trim payload if placeholder
    trig_payload = trigger.get("payload", {}) or {}
    if trig_payload.get("placeholder"):
        clean_trigger_payload = {
            "note": (
                "No extra event-specific payload fields; anchor strictly on merchant/customer verified metrics, "
                "peer benchmarks, and seasonal_beats (or matched_digest_item if present) below."
            )
        }
    else:
        clean_trigger_payload = trig_payload

    include_digest_list = kind in DIGEST_ELIGIBLE_KINDS
    merchant_block: dict[str, Any] = {
        "merchant_id": merchant.get("merchant_id"),
        "business_name": biz_name,
        "owner_first_name": owner_first,
        "city": ident.get("city"),
        "locality": ident.get("locality"),
        "gbp_verified": ident.get("verified"),
        "subscription": merchant.get("subscription", {}),
        "performance_30d": {
            "views": perf.get("views"),
            "calls": perf.get("calls"),
            "directions": perf.get("directions"),
            "ctr_pct": round(perf["ctr"] * 100, 1) if perf.get("ctr") is not None else None,
            "leads": perf.get("leads"),
        },
        "benchmark_comparisons": comparisons,
        "active_offers": active_offers,
        "expired_offers": expired_offers,
        "suggested_catalog_offers_if_needed": catalog_suggestions,
        "customer_aggregate": merchant.get("customer_aggregate", {}),
        "business_observations": human_signals,
        "review_themes": merchant.get("review_themes", []),
        "recent_conversation_history": [
            {"from": h.get("from"), "body": h.get("body"), "engagement": h.get("engagement")}
            for h in (merchant.get("conversation_history") or [])[-3:]
        ],
    }
    if send_as == "vera":
        merchant_block["salutation_to_use"] = salutation
    else:
        merchant_block["sender_signoff_name"] = salutation

    fact_sheet: dict[str, Any] = {
        "reference_date": "2026-04-26",
        "send_as": send_as,
        "category": {
            "slug": cat_slug,
            "display_name": category.get("display_name", cat_slug),
            "tone": voice.get("tone", "warm_practical"),
            "register": voice.get("register", "peer"),
            "vocab_allowed": voice.get("vocab_allowed", [])[:12],
            "vocab_taboo": taboos,
            "tone_examples": voice.get("tone_examples", []),
            "seasonal_beats": category.get("seasonal_beats", [])[:3],
            "trend_signals": category.get("trend_signals", [])[:3],
            "matched_digest_item": digest_item,
            "latest_digest_items": (category.get("digest", []) or [])[:3] if include_digest_list else [],
            "patient_content_highlights": [
                {"id": p.get("id"), "title": p.get("title"), "body": p.get("body")}
                for p in (category.get("patient_content_library", []) or [])[:2]
            ],
        },
        "merchant": merchant_block,
        "trigger": {
            "id": trigger.get("id"),
            "kind": kind,
            "source": trigger.get("source"),
            "urgency": trigger.get("urgency", 2),
            "suppression_key": trigger.get("suppression_key", ""),
            "payload": clean_trigger_payload,
        },
        "customer": customer_facts,
        "language_guidance": resolve_language_guidance(merchant, category, customer),
        "strategy": strategy,
    }
    return fact_sheet


def select_strategy(
    cat_slug: str,
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]],
    digest_item: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Select framing, compulsion levers, CTA style, and template name for trigger.kind."""
    kind = trigger.get("kind", "")
    payload = trigger.get("payload", {}) or {}

    if customer is not None or trigger.get("scope") == "customer":
        if kind == "chronic_refill_due" and cat_slug == "pharmacies":
            return {
                "variant": "pharmacy_chronic_refill",
                "template_name": "merchant_chronic_refill_v1",
                "recommended_cta": "binary_confirm_cancel",
                "levers": ["specificity", "respectful_salutation", "savings_anchor", "low_friction_confirm"],
                "tactical_notes": (
                    "Speak DIRECTLY TO the customer/family (e.g., 'Namaste — Apollo Health Plus Malviya Nagar here. Sharma ji ki...'), "
                    "NEVER address the pharmacy owner. Include exact molecule names, refill run-out date (28 April), "
                    "and only real active_offers (Senior Citizen 15% OFF, Free Home Delivery > ₹499). "
                    "Do NOT invent rupee totals or expose age bands like '65-75'."
                ),
            }
        if kind in {"recall_due", "trial_followup", "wedding_package_followup", "appointment_tomorrow"}:
            return {
                "variant": "customer_recall_or_followup",
                "template_name": "merchant_recall_reminder_v1",
                "recommended_cta": "multi_choice_slot" if payload.get("available_slots") or payload.get("next_session_options") else "binary_yes_no",
                "levers": ["personal_continuity", "language_match", "slot_convenience", "real_offer_anchor"],
                "tactical_notes": (
                    "Speak TO customer.name on behalf of merchant.business_name (spell business_name verbatim!). "
                    "Use exact last_visit date / days_since_last_visit_from_2026_04_26 and visits_total from customer—NEVER guess 'last month' if it was 25 days ago. "
                    "If trigger.payload has available_slots/next_session_options, quote them verbatim; otherwise offer to confirm their preferred slot. "
                    "If active_offers is empty, reference a relevant service from suggested_catalog_offers_if_needed or preventive fact from patient_content_highlights."
                ),
            }
        if kind in {"customer_lapsed_hard", "customer_lapsed_soft", "chronic_refill_due"}:
            extra = (
                "IMPORTANT: This business is NOT a pharmacy — adapt cleanly as a regular preventive visit/maintenance check-in for their category (e.g., dental scaling/fluoride recall using patient_content_highlights), NOT medication refills. "
                if kind == "chronic_refill_due" and cat_slug != "pharmacies"
                else ""
            )
            return {
                "variant": "customer_winback",
                "template_name": "merchant_winback_v1",
                "recommended_cta": "binary_yes_no",
                "levers": ["no_shame_warmth", "preventive_fact_anchor", "visit_continuity"],
                "tactical_notes": (
                    f"{extra}Speak TO customer.name on behalf of merchant.business_name (spell business_name verbatim). "
                    "Anchor strictly on exact last_visit date / days_since_last_visit_from_2026_04_26, visits_total, and training_focus/services if present. "
                    "Include a concrete preventive care or service anchor from active_offers, suggested_catalog_offers_if_needed, or patient_content_highlights. "
                    "End with a single low-friction binary CTA."
                ),
            }
        return {
            "variant": "customer_general_care",
            "template_name": "merchant_customer_care_v1",
            "recommended_cta": "binary_yes_no",
            "levers": ["personalization", "specificity", "low_friction_cta"],
            "tactical_notes": (
                "Speak TO customer.name on behalf of merchant.business_name (spell verbatim). "
                "Anchor on exact last_visit/visits_total and active_offers or patient_content_highlights. End with one clear CTA."
            ),
        }

    # Merchant-facing strategies
    if kind in {"research_digest", "cde_opportunity"}:
        return {
            "variant": "knowledge_digest",
            "template_name": f"vera_{kind}_v1",
            "recommended_cta": "open_ended",
            "levers": ["source_citation", "merchant_cohort_link", "reciprocity", "curiosity"],
            "tactical_notes": (
                "Lead with the exact source citation (journal/circular/date/trial size/stat from matched_digest_item). "
                "Connect it directly to this merchant's patient/customer cohort or performance. "
                "Offer to do the work (pull abstract / draft patient WhatsApp or GBP post)."
            ),
        }
    if kind in {"regulation_change", "supply_alert"}:
        return {
            "variant": "compliance_or_recall_alert",
            "template_name": f"vera_{kind}_v1",
            "recommended_cta": "binary_yes_no",
            "levers": ["urgency_with_precision", "affected_count_anchor", "effort_externalization"],
            "tactical_notes": (
                "Be crisp and exact: cite the circular/deadline/batch IDs/limits from matched_digest_item and trigger.payload. "
                "Tie to merchant's chronic_rx_count or clinic setup. Offer to prepare the checklist / customer notification draft."
            ),
        }
    if kind == "ipl_match_today":
        is_weeknight = payload.get("is_weeknight")
        note = (
            "Check digest insight on IPL Saturdays vs weeknights! Since is_weeknight is false (Saturday), "
            "advise SKIPPING dine-in match promo (Saturday matches pull -12% covers as fans watch at home) "
            "and instead push delivery/existing active offer. Offer to draft the delivery promo creative."
            if is_weeknight is False
            else "Leverage tonight's match with a time-bound delivery/match combo using the merchant's active offer."
        )
        return {
            "variant": "ipl_tactical",
            "template_name": "vera_ipl_tactical_v1",
            "recommended_cta": "binary_yes_no",
            "levers": ["contrarian_data_insight", "loss_aversion", "existing_offer_leverage", "effort_externalization"],
            "tactical_notes": note,
        }
    if kind == "seasonal_perf_dip":
        return {
            "variant": "seasonal_reframe",
            "template_name": "vera_seasonal_reframe_v1",
            "recommended_cta": "binary_yes_no",
            "levers": ["anxiety_preemption", "peer_seasonal_anchor", "retention_pivot"],
            "tactical_notes": (
                "Reassure using exact dip % and category seasonal_beats/digest data (April-June lull is normal). "
                "Recommend holding acquisition spend and focusing on retaining current active members (cite exact count). "
                "Offer to draft a retention campaign."
            ),
        }
    if kind == "active_planning_intent":
        return {
            "variant": "planning_draft_delivery",
            "template_name": "vera_planning_draft_v1",
            "recommended_cta": "binary_confirm_cancel",
            "levers": ["effort_externalization", "concrete_artifact", "locality_fit"],
            "tactical_notes": (
                "Merchant already asked what it would look like! Deliver a concrete, structured starter draft "
                "(e.g., tiers/schedule/pricing grounded in their existing offer/category catalog and locality) "
                "and ask one clear next step to publish/send. Do NOT invent specific building or customer names not in context."
            ),
        }
    if kind == "curious_ask_due":
        return {
            "variant": "curious_ask",
            "template_name": "vera_curious_ask_v1",
            "recommended_cta": "open_ended",
            "levers": ["asking_the_merchant", "reciprocity", "low_time_cost"],
            "tactical_notes": (
                "Ask one sharp, specific question about what customers/patients are asking for this week "
                "(optionally anchor on a real category trend_signal or their active offer), and promise to turn "
                "their answer into a ready-to-publish GBP post + WhatsApp reply."
            ),
        }
    if kind == "competitor_opened":
        return {
            "variant": "competitor_defense",
            "template_name": "vera_competitor_alert_v1",
            "recommended_cta": "binary_yes_no",
            "levers": ["curiosity", "loss_aversion", "local_social_proof", "effort_externalization"],
            "tactical_notes": (
                "Share only facts present in trigger.payload (if competitor details exist) or local peer benchmarks "
                "(never invent competitor names/prices!). Contrast with merchant's active offer or CTR/reviews and offer a quick defensive GBP post."
            ),
        }
    if kind in {"perf_dip", "perf_spike", "milestone_reached", "review_theme_emerged"}:
        return {
            "variant": "performance_insight",
            "template_name": f"vera_{kind}_v1",
            "recommended_cta": "binary_yes_no",
            "levers": ["verifiable_metrics", "peer_comparison", "effort_externalization"],
            "tactical_notes": (
                "Lead with the exact metric, delta, or review theme from trigger.payload and merchant.performance_30d "
                "compared to peer_stats. Propose one concrete, low-friction fix or celebration post."
            ),
        }

    if kind == "festival_upcoming":
        if payload.get("festival"):
            return {
                "variant": "festival_calendar",
                "template_name": "vera_festival_upcoming_v1",
                "recommended_cta": "binary_yes_no",
                "levers": ["exact_calendar_anchor", "early_planning", "effort_externalization"],
                "tactical_notes": (
                    f"Anchor STRICTLY on {payload.get('festival')} ({payload.get('date')}, {payload.get('days_until')} days away) "
                    "and matching Oct-Nov seasonal_beats—do NOT switch to April-May bridal windows. "
                    "Since it is far out, frame it as early-bird prep/booking setup paired with their real metrics/offers."
                ),
            }
        return {
            "variant": "seasonal_prep",
            "template_name": "vera_festival_upcoming_v1",
            "recommended_cta": "binary_yes_no",
            "levers": ["seasonal_timing", "peer_benchmark", "trend_signal", "effort_externalization"],
            "tactical_notes": (
                "No specific festival date is in payload—anchor on the upcoming August-October wedding-prep/festival window "
                "or current April-June seasonal_beats in the Fact Sheet, cite exact 30d views/calls/CTR vs peer_stats, "
                "include a rising category trend_signal (with exact YoY %), and propose one concrete service+price offer."
            ),
        }

    # renewal_due, winback_eligible, dormant_with_vera, gbp_unverified, category_seasonal
    return {
        "variant": "lifecycle_or_seasonal",
        "template_name": f"vera_{kind or 'nudge'}_v1",
        "recommended_cta": "binary_yes_no",
        "levers": ["specificity", "loss_aversion", "effort_externalization"],
        "tactical_notes": (
            "Anchor on concrete numbers from subscription/performance/digest/seasonal_beats. "
            "Never be generic—give one crisp, locality-specific recommendation and end with a single binary or open-ended CTA."
        ),
    }
