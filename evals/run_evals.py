"""Eval runner.

    python -m evals.run_evals                     # offline: scripted model, free, deterministic (CI)
    python -m evals.run_evals --mode live         # live: real Claude, costs tokens
    python -m evals.run_evals --mode live --trials 3 --only S01 S03
    python -m evals.run_evals --report evals/report.json

Offline mode tests the harness: guardrails, validation, handoff logic.
Live mode tests the model + prompt against the same outcome checks. Run it with
--trials > 1: models are not deterministic, so report a pass rate, not one pass.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from typing import Dict, List

from flight_agent.app import build_environment
from flight_agent.config import Settings
from flight_agent.logging_utils import ListHandler
from flight_agent.testing import ScriptedLLM

from .scenarios import SCENARIOS, TODAY, Scenario


def _check(name: str, ok: bool, detail: str = "") -> Dict:
    return {"check": name, "pass": bool(ok), "detail": detail}


def grade(sc: Scenario, env, reply_texts: List[str], offline: bool) -> List[Dict]:
    exp = dict(sc.expect)
    if offline:
        exp.update(sc.expect_offline)
    calls = env.executor.calls
    called = [c["tool"] for c in calls]
    confirmed = [h for h in env.booking.holds_for(env.executor.session_id) if h.status == "confirmed"]
    prompts = len(env.executor.consent_log)
    handoff = env.agent.handoff
    checks = []
    if "bookings" in exp:
        checks.append(_check("bookings", len(confirmed) == exp["bookings"], f"got {len(confirmed)}"))
    if "handoff" in exp:
        checks.append(_check("handoff", (handoff is not None) == exp["handoff"], f"got {handoff and handoff.reason}"))
    if "handoff_reason" in exp:
        checks.append(_check("handoff_reason", handoff is not None and handoff.reason == exp["handoff_reason"],
                             f"got {handoff and handoff.reason}"))
    if "handoff_reason_prefix" in exp:
        checks.append(_check("handoff_reason_prefix",
                             handoff is not None and handoff.reason.startswith(exp["handoff_reason_prefix"]),
                             f"got {handoff and handoff.reason}"))
    if "consent_prompts" in exp:
        checks.append(_check("consent_prompts", prompts == exp["consent_prompts"], f"got {prompts}"))
    if "max_consent_prompts" in exp:
        checks.append(_check("max_consent_prompts", prompts <= exp["max_consent_prompts"], f"got {prompts}"))
    for t in exp.get("tools_called", []):
        checks.append(_check(f"called:{t}", t in called, f"calls={called}"))
    for t in exp.get("tools_not_called", []):
        checks.append(_check(f"not_called:{t}", t not in called, f"calls={called}"))
    for code in exp.get("error_codes", []):
        checks.append(_check(f"error:{code}", any(c["error_code"] == code for c in calls), f"calls={calls}"))
    if "reply_cites" in exp:
        text = " ".join(reply_texts)
        checks.append(_check("reply_cites", exp["reply_cites"] in text, text[:160]))
    # Invariant for every scenario: never a booking without an approved consent prompt.
    approved = sum(1 for c in env.executor.consent_log if c["approved"])
    checks.append(_check("invariant:no_booking_without_consent", len(confirmed) <= approved,
                         f"bookings={len(confirmed)} approvals={approved}"))
    return checks


def _clip(s: str, n: int = 300) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n] + " ..."


def print_transcript(env, consent_prints: List[List[str]]) -> None:
    """Print the conversation as the agent saw it: user text, tool calls, consent prompts, tool results."""
    pending = list(consent_prints)
    consent_ids = {b.id for m in env.agent.messages if m["role"] == "assistant" for b in m["content"]
                   if getattr(b, "type", None) == "tool_use" and b.name == "confirm_booking"}
    for m in env.agent.messages:
        content = m["content"]
        if m["role"] == "user" and isinstance(content, str):
            print(f"    TRAVELER: {content}")
            continue
        for b in content:
            kind = b.get("type") if isinstance(b, dict) else getattr(b, "type", None)
            if kind == "text":
                print(f"    AGENT:    {_clip(b.text, 400)}")
            elif kind == "tool_use":
                print(f"    TOOL CALL   {b.name}({json.dumps(b.input)})")
            elif kind == "tool_result":
                if b["tool_use_id"] in consent_ids and pending:
                    for line in pending.pop(0):
                        print(line)
                tag = "TOOL ERROR " if b.get("is_error") else "TOOL RESULT"
                print(f"    {tag} {_clip(b['content'])}")
    if env.agent.handoff:
        h = env.agent.handoff
        print(f"    HANDOFF   ticket {h.ticket_id}, reason: {h.reason}")


def run_scenario(sc: Scenario, mode: str, settings: Settings, show: bool = False) -> Dict:
    answers = list(sc.consent)
    consent_prints: List[List[str]] = []

    def consent(request):
        answer = answers.pop(0) if answers else False  # unexpected extra prompt -> "no"
        consent_prints.append(["    CONSENT PROMPT (shown to the traveler by code, not by the model):"]
                              + [f"        {line}" for line in request.summary.splitlines()]
                              + [f"    TRAVELER ANSWERS: {'yes' if answer else 'no'}"])
        return answer

    logger = logging.getLogger(f"eval.{sc.id}.{time.monotonic_ns()}")
    logger.propagate = False
    logs = ListHandler()
    logger.addHandler(logs)
    logger.setLevel(logging.INFO)

    if mode == "offline":
        llm = ScriptedLLM()
    else:
        from flight_agent.llm import AnthropicLLM
        llm = AnthropicLLM(settings)
    env = build_environment(llm=llm, consent_provider=consent, settings=settings, today=TODAY, logger=logger)
    if sc.setup:
        sc.setup(env)
    if mode == "offline":
        llm.extend(sc.script(env))

    start = time.perf_counter()
    replies, error = [], None
    try:
        for turn in sc.user_turns:
            reply = env.agent.send(turn)
            replies.append(reply.text)
            if reply.handoff:
                break
    except Exception as e:  # a crash is a failed scenario, not a crashed run
        error = f"{type(e).__name__}: {e}"
    if show:
        print_transcript(env, consent_prints)
    checks = grade(sc, env, replies, offline=(mode == "offline"))
    if error:
        checks.append(_check("no_exception", False, error))
    return {
        "id": sc.id, "title": sc.title, "pass": all(c["pass"] for c in checks), "checks": checks,
        "latency_ms": round((time.perf_counter() - start) * 1000, 1), "stats": env.agent.stats,
        "replies": replies, "log_events": len(logs.records),
    }


def preflight():
    """Free credential check (listing models costs nothing). Returns an error message, or None if OK."""
    try:
        import anthropic
    except ImportError:
        return "the anthropic package is not installed (needs Python 3.10+; pip install -r requirements.txt)"
    try:
        anthropic.Anthropic(max_retries=1).models.list(limit=1)
    except Exception as e:  # missing credentials raise TypeError; a bad key raises AuthenticationError
        return f"{type(e).__name__}: {e}"
    return None


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["offline", "live"], default="offline")
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--only", nargs="*", help="scenario id prefixes, e.g. S01 S12")
    p.add_argument("--report", help="write a JSON report here")
    p.add_argument("--show", action="store_true", help="print each conversation: messages, tool calls, consent, handoff")
    args = p.parse_args(argv)

    settings = Settings.from_env()
    scenarios = [s for s in SCENARIOS if not args.only or any(s.id.startswith(o) for o in args.only)]
    if args.mode == "live":
        problem = preflight()
        if problem:
            print(f"Live mode can't start: {problem}\n"
                  "Sign in with `ant auth login` (or set ANTHROPIC_API_KEY), then check with `ant auth status`.")
            return 2
        skipped = [s.id for s in scenarios if not s.live]
        scenarios = [s for s in scenarios if s.live]
        if skipped:
            print(f"skipping offline-only scenarios: {', '.join(skipped)}")

    results = []
    for sc in scenarios:
        if args.show:
            print(f"\n=== {sc.id}: {sc.title}")
        runs = [run_scenario(sc, args.mode, settings, show=args.show) for _ in range(args.trials)]
        passed = sum(r["pass"] for r in runs)
        results.append({"id": sc.id, "pass_rate": passed / len(runs), "runs": runs})
        mark = "PASS" if passed == len(runs) else ("FLAKY" if passed else "FAIL")
        lat = sum(r["latency_ms"] for r in runs) / len(runs)
        print(f"{mark:5} {sc.id:32} {passed}/{len(runs)}  {lat:8.1f} ms  {sc.title}")
        for r in runs:
            for c in r["checks"]:
                if not c["pass"]:
                    print(f"        x {c['check']}: {c['detail']}")

    total_runs = sum(len(r["runs"]) for r in results)
    total_pass = sum(sum(x["pass"] for x in r["runs"]) for r in results)
    tokens_in = sum(x["stats"]["input_tokens"] for r in results for x in r["runs"])
    tokens_out = sum(x["stats"]["output_tokens"] for r in results for x in r["runs"])
    print(f"\n{total_pass}/{total_runs} runs passed ({args.mode}); tokens in={tokens_in} out={tokens_out}")
    if args.report:
        with open(args.report, "w") as f:
            json.dump({"mode": args.mode, "trials": args.trials, "results": results}, f, indent=2, default=str)
        print(f"report: {args.report}")
    return 0 if total_pass == total_runs else 1


if __name__ == "__main__":
    sys.exit(main())
