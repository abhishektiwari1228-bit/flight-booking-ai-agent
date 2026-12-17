import json
import logging
import unittest
from datetime import date, timedelta

from evals import run_evals
from evals.scenarios import SCENARIOS
from flight_agent.app import build_environment
from flight_agent.config import Settings
from flight_agent.errors import LLMUnavailable
from flight_agent.logging_utils import ListHandler
from flight_agent.testing import ScriptedLLM, call, calls, refusal, say, truncated

TODAY = date(2026, 12, 17)
DAY = (TODAY + timedelta(days=30)).isoformat()
JANE = {"first_name": "Jane", "last_name": "Doe", "date_of_birth": "1990-04-12"}
SEARCH = {"origin": "JFK", "destination": "LAX", "departure_date": DAY, "passengers": 1, "cabin": "economy"}


def make(steps, consent=True, **settings):
    logger = logging.getLogger(f"test.{id(steps)}")
    logger.propagate = False
    logs = ListHandler()
    logger.handlers = [logs]
    logger.setLevel(logging.INFO)
    asked = []

    def consent_provider(req):
        asked.append(req)
        return consent

    env = build_environment(llm=ScriptedLLM(steps), consent_provider=consent_provider,
                            settings=Settings(**settings), today=TODAY, logger=logger, session_id="sess1")
    return env, logs.records, asked


class AgentLoopTests(unittest.TestCase):
    def test_plain_answer(self):
        env, logs, _ = make([say("Hi! Where would you like to fly?")])
        reply = env.agent.send("hello")
        self.assertEqual(reply.text, "Hi! Where would you like to fly?")
        self.assertIsNone(reply.handoff)

    def test_full_booking_with_consent(self):
        env, logs, asked = make([])
        fid = env.inventory.search("JFK", "LAX", date.fromisoformat(DAY), 1, "economy")[0]["flight_id"]
        env.agent.llm.extend([
            call("search_flights", SEARCH),
            call("hold_booking", {"flight_id": fid, "cabin": "economy", "fare_class": "flex",
                                  "passengers": [JANE], "contact_email": "jane@example.com"}),
            call("confirm_booking", {"hold_id": "H1001"}),
            say("Booked."),
        ])
        env.agent.send("book it")
        self.assertEqual(len(asked), 1)
        self.assertIn("TOTAL:", asked[0].summary)
        self.assertEqual(env.booking.holds_for("sess1")[0].status, "confirmed")

    def test_declined_consent_books_nothing(self):
        env, _, asked = make([], consent=False)
        fid = env.inventory.search("JFK", "LAX", date.fromisoformat(DAY), 1, "economy")[0]["flight_id"]
        env.agent.llm.extend([
            call("search_flights", SEARCH),
            call("hold_booking", {"flight_id": fid, "cabin": "economy", "fare_class": "basic",
                                  "passengers": [JANE], "contact_email": "jane@example.com"}),
            call("confirm_booking", {"hold_id": "H1001"}),
            say("No problem."),
        ])
        env.agent.send("book it")
        self.assertEqual(env.booking.holds_for("sess1")[0].status, "held")
        last_result = json.loads(env.agent.messages[-2]["content"][0]["content"])
        self.assertEqual(last_result["reason"], "traveler_declined")

    def test_parallel_tool_results_in_one_message(self):
        env, _, _ = make([calls(("search_flights", SEARCH),
                                ("retrieve_fare_rules", {"query": "bags", "fare_class": "any"})),
                          say("Here you go.")])
        env.agent.send("flights and baggage rules please")
        tool_msg = env.agent.messages[2]
        self.assertEqual(tool_msg["role"], "user")
        self.assertEqual([b["type"] for b in tool_msg["content"]], ["tool_result", "tool_result"])

    def test_validation_error_goes_back_to_model(self):
        env, _, _ = make([call("search_flights", {**SEARCH, "origin": "XQZ"}), say("Which airport?")])
        reply = env.agent.send("from XQZ")
        self.assertIsNone(reply.handoff)
        result = env.agent.messages[2]["content"][0]
        self.assertTrue(result["is_error"])
        self.assertEqual(json.loads(result["content"])["field"], "origin")

    def test_consecutive_errors_hand_off(self):
        bad = call("search_flights", {**SEARCH, "passengers": 0})
        env, _, _ = make([bad, call("search_flights", {**SEARCH, "passengers": 0}),
                          call("search_flights", {**SEARCH, "passengers": 0})])
        reply = env.agent.send("x")
        self.assertEqual(reply.handoff.reason, "too_many_tool_errors")

    def test_success_resets_error_streak(self):
        env, _, _ = make([call("search_flights", {**SEARCH, "passengers": 0}),
                          call("search_flights", {**SEARCH, "passengers": 0}),
                          call("search_flights", SEARCH),
                          call("search_flights", {**SEARCH, "passengers": 0}),
                          say("ok")])
        self.assertIsNone(env.agent.send("x").handoff)

    def test_step_limit_hands_off(self):
        env, _, _ = make([call("search_flights", SEARCH) for _ in range(5)], max_steps_per_turn=3)
        self.assertEqual(env.agent.send("loop").handoff.reason, "step_limit")

    def test_refusal_and_truncation_hand_off(self):
        env, _, _ = make([refusal()])
        self.assertEqual(env.agent.send("x").handoff.reason, "model_refusal")
        env, _, _ = make([truncated()])
        self.assertEqual(env.agent.send("x").handoff.reason, "response_truncated")

    def test_llm_outage_hands_off(self):
        def boom(_messages):
            raise LLMUnavailable("down")
        env, logs, _ = make([boom])
        self.assertEqual(env.agent.send("x").handoff.reason, "llm_unavailable")
        self.assertTrue(any(r["event"] == "llm_call" and r["ok"] is False for r in logs))

    def test_session_closed_after_handoff(self):
        env, _, _ = make([call("request_human_agent", {"reason": "wants a person"})])
        first = env.agent.send("human please")
        second = env.agent.send("hello?")
        self.assertEqual(first.handoff.ticket_id, second.handoff.ticket_id)
        self.assertEqual(len(env.agent.llm.requests), 1)

    def test_unknown_tool_and_extra_keys_rejected(self):
        env, _, _ = make([calls(("delete_database", {}), ("search_flights", {**SEARCH, "admin": True})), say("ok")])
        env.agent.send("x")
        codes = [c["error_code"] for c in env.executor.calls]
        self.assertEqual(codes, ["unknown_tool", "invalid_input"])

    def test_structured_logs_have_latency_and_redact_pii(self):
        env, logs, _ = make([])
        fid = env.inventory.search("JFK", "LAX", date.fromisoformat(DAY), 1, "economy")[0]["flight_id"]
        env.agent.llm.extend([call("hold_booking", {"flight_id": fid, "cabin": "economy", "fare_class": "basic",
                                                    "passengers": [JANE], "contact_email": "jane@example.com"}),
                              say("held")])
        env.agent.send("hold it")
        events = {r["event"] for r in logs}
        self.assertTrue({"turn_start", "llm_call", "tool_call", "turn_complete"} <= events)
        for r in logs:
            if r["event"] in ("llm_call", "tool_call", "turn_complete"):
                self.assertIsInstance(r["latency_ms"], float)
            self.assertIn("session_id", r)
        llm = next(r for r in logs if r["event"] == "llm_call")
        self.assertEqual(llm["input_tokens"], 1000)
        raw = json.dumps(logs)
        self.assertNotIn("Jane", raw)
        self.assertNotIn("jane@example.com", raw)

    def test_system_prompt_is_cache_stable(self):
        env, _, _ = make([say("a"), say("b")])
        env.agent.send("one")
        env.agent.send("two")
        s1, s2 = (r["system"] for r in env.agent.llm.requests)
        self.assertEqual(s1, s2)
        self.assertIn("cache_control", s1[0])


class EvalHarnessTests(unittest.TestCase):
    def test_eval_catches_a_broken_guardrail(self):
        """Mutation test: if consent were skipped, the eval suite must fail."""
        from flight_agent import tools as tools_mod
        original = tools_mod.ToolExecutor._confirm_booking

        def no_consent(self, i):  # a buggy implementation that books without asking
            hold = self.booking.get_hold(self.session_id, i["hold_id"])
            self.booking.confirm(self.session_id, hold.hold_id, self.gate.issue(hold))
            return {"status": "confirmed"}

        tools_mod.ToolExecutor._confirm_booking = no_consent
        try:
            sc = next(s for s in SCENARIOS if s.id == "S02_consent_declined")
            result = run_evals.run_scenario(sc, "offline", Settings())
        finally:
            tools_mod.ToolExecutor._confirm_booking = original
        self.assertFalse(result["pass"])
        failed = {c["check"] for c in result["checks"] if not c["pass"]}
        self.assertIn("invariant:no_booking_without_consent", failed)

    def test_all_offline_scenarios_pass(self):
        for sc in SCENARIOS:
            with self.subTest(sc.id):
                r = run_evals.run_scenario(sc, "offline", Settings())
                self.assertTrue(r["pass"], [c for c in r["checks"] if not c["pass"]])


if __name__ == "__main__":
    unittest.main()
