"""Comprehensive tests for the 4-stage Vera pipeline, FastAPI endpoints, and replay scenarios."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

import bot
from conversation_handlers import ConversationState, respond
from grounding import build_fact_sheet, check_tick_eligibility, format_salutation
from verifier import sanitize_body

DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset" / "expanded"


def _load(rel_path: str) -> dict:
    with open(DATASET_DIR / rel_path, encoding="utf-8") as fp:
        return json.load(fp)


def test_salutation_avoids_double_dr():
    assert format_salutation("dentists", "Meera", "Clinic") == "Dr. Meera"
    assert format_salutation("dentists", "Dr. Asha", "Asha Dental") == "Dr. Asha"
    assert format_salutation("salons", "Lakshmi", "Studio11") == "Lakshmi"


def test_verifier_strips_urls_jargon_taboos_and_repeats():
    cat = _load("categories/dentists.json")
    raw = (
        "Dr. Meera, your high_risk_adult_cohort has ctr_below_peer_median — "
        "100% safe and guaranteed! Visit https://magicpin.com/offer now."
    )
    cleaned, repairs = sanitize_body(
        raw,
        category=cat,
        prior_bot_bodies=[],
        action_mode=False,
    )
    assert "https://" not in cleaned
    assert "high_risk_adult_cohort" not in cleaned
    assert "ctr_below_peer_median" not in cleaned
    assert "guaranteed" not in cleaned.lower()
    assert "stripped_url" in repairs

    # Verbatim repeat guard
    deduped, rep2 = sanitize_body(cleaned, category=cat, prior_bot_bodies=[cleaned])
    assert deduped != cleaned
    assert "deduped_verbatim_repeat" in rep2


def test_compose_merchant_and_customer_contract():
    cat = _load("categories/dentists.json")
    merchant = _load("merchants/m_001_drmeera_dentist_delhi.json")
    trg_research = _load("triggers/trg_001_research_digest_dentists.json")

    res = bot.compose(cat, merchant, trg_research, None)
    assert set(res.keys()) == {"body", "cta", "send_as", "suppression_key", "rationale"}
    assert res["send_as"] == "vera"
    assert res["body"]
    assert "JIDA" in res["body"] or "2,100" in res["body"] or "38%" in res["body"]

    customer = _load("customers/c_001_priya_for_m001.json")
    trg_recall = _load("triggers/trg_003_recall_due_priya.json")
    res_cust = bot.compose(cat, merchant, trg_recall, customer)
    assert res_cust["send_as"] == "merchant_on_behalf"
    assert "Priya" in res_cust["body"]


def test_tick_eligibility_respects_consent_expiry_and_dedup():
    merchant = _load("merchants/m_010_sunrisepharm_pharmacy_lucknow.json")
    anon_cust = _load("customers/c_015_anonymous_for_m010.json")
    trg = {
        "id": "trg_test_cust",
        "scope": "customer",
        "kind": "recall_due",
        "merchant_id": merchant["merchant_id"],
        "customer_id": anon_cust["customer_id"],
        "suppression_key": "k1",
        "expires_at": "2026-12-31T00:00:00Z",
    }
    ok, reason = check_tick_eligibility(trg, merchant, anon_cust, "2026-04-26T10:00:00Z", set(), set())
    assert not ok
    assert reason == "customer_not_opted_in"

    ok_exp, reason_exp = check_tick_eligibility(
        {"id": "t2", "scope": "merchant", "suppression_key": "k2", "expires_at": "2026-04-01T00:00:00Z"},
        merchant,
        None,
        "2026-04-26T10:00:00Z",
        set(),
        set(),
    )
    assert not ok_exp
    assert reason_exp == "trigger_expired"


def test_fact_sheet_handles_placeholder_triggers_cleanly():
    cat = _load("categories/restaurants.json")
    merchant = _load("merchants/m_006_southindiancafe_restaurant_bangalore.json")
    trg = _load("triggers/trg_010_ipl_match_delhi.json")
    fs = build_fact_sheet(cat, merchant, trg, None)
    assert fs["strategy"]["variant"] == "ipl_tactical"
    assert "SKIPPING dine-in match promo" in fs["strategy"]["tactical_notes"]


def test_replay_scenarios_and_http_lifecycle():
    bot.state.reset()
    client = TestClient(bot.app)

    # 1. Root, Healthz & Metadata
    assert client.get("/").status_code == 200
    r = client.get("/v1/healthz")
    assert r.status_code == 200
    assert r.json()["contexts_loaded"] == {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    assert client.get("/v1/metadata").status_code == 200

    # 2. Invalid scope -> 400
    bad = client.post("/v1/context", json={
        "scope": "invalid", "context_id": "x", "version": 1, "payload": {}, "delivered_at": "2026-04-26T10:00:00Z"
    })
    assert bad.status_code == 400

    # 3. Push contexts + idempotency 409 + v2 upgrade 200
    cat = _load("categories/dentists.json")
    m1 = _load("merchants/m_001_drmeera_dentist_delhi.json")
    t1 = _load("triggers/trg_001_research_digest_dentists.json")

    assert client.post("/v1/context", json={
        "scope": "category", "context_id": "dentists", "version": 1, "payload": cat, "delivered_at": "2026-04-26T10:00:00Z"
    }).status_code == 200
    assert client.post("/v1/context", json={
        "scope": "merchant", "context_id": m1["merchant_id"], "version": 1, "payload": m1, "delivered_at": "2026-04-26T10:00:00Z"
    }).status_code == 200
    # Stale/duplicate v1 -> 409
    dup = client.post("/v1/context", json={
        "scope": "merchant", "context_id": m1["merchant_id"], "version": 1, "payload": m1, "delivered_at": "2026-04-26T10:01:00Z"
    })
    assert dup.status_code == 409
    assert dup.json()["reason"] == "stale_version"
    # Higher v2 -> 200
    m1_v2 = dict(m1)
    m1_v2["performance"] = dict(m1["performance"], views=2900)
    assert client.post("/v1/context", json={
        "scope": "merchant", "context_id": m1["merchant_id"], "version": 2, "payload": m1_v2, "delivered_at": "2026-04-26T10:02:00Z"
    }).status_code == 200

    assert client.post("/v1/context", json={
        "scope": "trigger", "context_id": t1["id"], "version": 1, "payload": t1, "delivered_at": "2026-04-26T10:03:00Z"
    }).status_code == 200

    # 4. Tick fires once, then suppresses duplicate on second tick
    tick1 = client.post("/v1/tick", json={"now": "2026-04-26T10:30:00Z", "available_triggers": [t1["id"]]})
    assert tick1.status_code == 200
    actions = tick1.json()["actions"]
    assert len(actions) == 1
    conv_id = actions[0]["conversation_id"]

    tick2 = client.post("/v1/tick", json={"now": "2026-04-26T10:35:00Z", "available_triggers": [t1["id"]]})
    assert tick2.json()["actions"] == []

    # 5. Replay: Intent transition -> zero qualifying phrases
    rep_intent = client.post("/v1/reply", json={
        "conversation_id": conv_id,
        "merchant_id": m1["merchant_id"],
        "from_role": "merchant",
        "message": "Ok lets do it. Whats next?",
        "received_at": "2026-04-26T10:40:00Z",
        "turn_number": 2,
    }).json()
    assert rep_intent["action"] == "send"
    for q in ["would you", "do you", "can you tell", "what if", "how about"]:
        assert q not in rep_intent["body"].lower()

    # 6. Replay: Auto-reply hell across distinct conv_auto_i IDs (matches judge_simulator.py)
    auto_msg = "Thank you for contacting us! Our team will respond shortly."
    r1 = client.post("/v1/reply", json={
        "conversation_id": "conv_auto_1", "merchant_id": m1["merchant_id"],
        "from_role": "merchant", "message": auto_msg, "turn_number": 2,
    }).json()
    assert r1["action"] == "wait"

    r2 = client.post("/v1/reply", json={
        "conversation_id": "conv_auto_2", "merchant_id": m1["merchant_id"],
        "from_role": "merchant", "message": auto_msg, "turn_number": 3,
    }).json()
    assert r2["action"] == "end"

    # 7. Replay: Hostile opt-out -> end & future suppression
    r_hostile = client.post("/v1/reply", json={
        "conversation_id": "conv_hostile", "merchant_id": m1["merchant_id"],
        "from_role": "merchant", "message": "Stop messaging me. This is useless spam.", "turn_number": 2,
    }).json()
    assert r_hostile["action"] == "end"
    assert m1["merchant_id"] in bot.state.opted_out_merchants

    # 8. Curveball off-topic redirect
    conv_curve = ConversationState(conversation_id="conv_curve", merchant_id=m1["merchant_id"], category=cat, merchant=m1)
    res_curve = respond(conv_curve, "Btw can you also help me with my GST filing this month?")
    assert res_curve["action"] == "send"
    assert "ca" in res_curve["body"].lower() or "outside" in res_curve["body"].lower()

    # 9. Teardown wipes state
    assert client.post("/v1/teardown").status_code == 200
    assert client.get("/v1/healthz").json()["contexts_loaded"]["merchant"] == 0
