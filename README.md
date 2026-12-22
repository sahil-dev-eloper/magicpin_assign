# Vera AI Assistant — 4-Stage Grounded Pipeline

A deterministic, zero-fabrication rebuild of **Vera** (magicpin's WhatsApp merchant & customer-on-behalf assistant), powered by Gemini (`gemini-3.5-flash-lite`, `temperature=0.0`).

---

## Architecture (4 Easy-to-Explain Stages)

```text
  [1. State & Gate] ──► [2. Fact Grounder] ──► [3. Composer + State Machine] ──► [4. Verifier Guard]
```

1. **Stage 1 — State & Eligibility Gate (`bot.py`, `grounding.py`)**:
   - Version-idempotent `/v1/context` store (`409 stale_version` on older/duplicate versions; atomic replacement on newer versions).
   - Filters expired triggers, deduplicates `suppression_key`s, respects merchant opt-outs, and enforces `customer.preferences.reminder_opt_in` + `consent.scope` before emitting proactive actions.
2. **Stage 2 — Deterministic Fact Grounder (`grounding.py`)**:
   - Joins `(CategoryContext, MerchantContext, TriggerContext, CustomerContext?)` into an explicit **Verified Fact Sheet** before calling the LLM.
   - Resolves digest citations by ID, computes merchant-vs-peer deltas (e.g., CTR/views/calls vs `peer_stats`), translates internal snake_case signals into plain language, selects category-native voice/salutations (avoiding double `"Dr. Dr."`), and routes trigger strategy (e.g., advising restaurants to skip Saturday dine-in IPL promos when `is_weeknight=false`).
3. **Stage 3 — Dual-Mode Composer & Reply State Machine (`composer.py`, `conversation_handlers.py`)**:
   - **Proactive (`compose`)**: Calls Gemini with `temperature=0.0` + JSON mode to write concise, source-cited, language-matched messages with a single trailing CTA.
   - **Multi-turn (`respond` / `/v1/reply`)**: Deterministic-first state machine handles **Hostility/Opt-out** (`end`), **WhatsApp Business Auto-Replies** (`wait` 4h on 1st detection, `end` on 2nd+, tracked both per conversation and across conversations per merchant), **Explicit Intent-to-Action Handoff** (switches straight to concrete action with zero qualifying questions), and **Off-topic Curveballs** (polite 1-clause boundary + pivot).
4. **Stage 4 — Post-LLM Verifier Guard (`verifier.py`)**:
   - Strips URLs (Meta `-3` penalty), replaces leaked internal jargon (`-1`) or `vocab_taboo` terms, prevents verbatim repetition (`-2`), and blocks qualifying phrases during action handoffs.

---

## Tradeoffs Made

- **Structured Fact Sheet vs. Raw JSON Prompting**: Pre-computing peer deltas, resolving digest IDs, and humanizing signals in Python costs ~150 lines of code, but eliminates hallucinated numbers/jargon and keeps prompts compact and fast (`<3s` per call, well inside the 30s budget).
- **Deterministic State Machine + LLM Polish for Replies**: Auto-replies, opt-outs, and intent-handoff modes are classified deterministically first so latency and edge-case behavior in Phase-4 replays never depend on LLM whim.
- **Offline Fallback**: Includes a fact-grounded deterministic fallback if `GEMINI_API_KEY` is unset, enabling instant CI/unit testing while using Gemini for full natural language fluency in live runs.

---

## Additional Context That Would Help Most

1. **Merchant availability / appointment calendar slots** inside `MerchantContext` (currently slots only appear on select `recall_due` trigger payloads).
2. **Real-time GBP completeness & photo audit flags** (missing hours, photo count vs `peer_stats.avg_photos`, unresponded review count) to power sharper profile-fix pitches.
3. **Per-customer offer eligibility & past response tags** (e.g., whether a customer previously clicked or ignored a promo) so customer-facing sends optimize timing and channel tone.
