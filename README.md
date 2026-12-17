# Flight booking agent

An LLM agent (Claude Opus 5.5) that searches flights, answers fare-rule questions from policy documents, and holds and confirms bookings. The guardrails are enforced in code, not in the prompt.

## Run it

```bash
# Tests and offline evals: Python 3.9+, no dependencies, no API calls
python3 -m unittest discover -s tests -t .
python3 -m evals.run_evals

# Chat and live evals: Python 3.10+ and the Anthropic SDK
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ant auth login            # or: export ANTHROPIC_API_KEY=...
python -m flight_agent.cli 2>agent.log
python -m evals.run_evals --mode live --trials 3 --report evals/report.json
```

On Bedrock, Vertex or Foundry, set `FLIGHT_AGENT_FALLBACKS=0`: server-side refusal fallback is a Claude API feature.

## Layout

| File | Role |
|---|---|
| `flight_agent/agent.py` | Agent loop, system prompt, handoff logic, per-call logging |
| `flight_agent/tools.py` | Tool schemas (what the model sees) and the executor (what runs, with checks) |
| `flight_agent/validation.py` | Meaning checks on every tool input |
| `flight_agent/booking.py` | Hold/confirm service, `ConsentGate` (single-use, price-bound consent tokens) |
| `flight_agent/retrieval.py` + `policies/*.md` | BM25 fare-rule retrieval, filtered by fare class, with citable source ids |
| `flight_agent/inventory.py` | Deterministic mock supplier (swap for a real GDS/NDC adapter) |
| `flight_agent/llm.py` | Anthropic SDK adapter; maps API errors to handoff vs crash |
| `flight_agent/testing.py` | `ScriptedLLM`: a fake model for tests and offline evals |
| `evals/` | 15 scenarios, outcome-based checks, offline and live modes |
| `tests/` | 33 unit tests, including a mutation test proving the evals catch a broken consent check |

## Guardrails, and where each is enforced

| Guardrail | Enforced in |
|---|---|
| No booking without the traveler's explicit "yes" | `ToolExecutor._confirm_booking` asks the human directly (code-rendered summary). `BookingService.confirm` also requires a `ConsentGate` token tied to that hold and its exact price |
| Valid inputs only | `strict: true` schemas for shape; `validation.py` for meaning (airport exists, date in range, 1–9 travelers, DOB in past, email) |
| A session can't touch another session's hold | `BookingService.get_hold` checks `session_id` |
| No double charge | `confirm` is idempotent; `create_hold` returns the existing active hold |
| Human handoff on failure | `FlightAgent`: payment/system failure, guardrail block, 3 consecutive tool errors, step limit, refusal, truncation, API outage, or the user asks |
| Answers grounded in policy | Retrieval returns passages with `source` ids. The prompt requires citing them; empty results tell the model to say it doesn't know |
| No PII in logs | `logging_utils.redact` masks names, DOB and email; user text is logged as length only |
