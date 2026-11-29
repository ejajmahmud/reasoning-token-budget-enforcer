import io
import json
import unittest
from contextlib import redirect_stdout
from reasoning_token_budget_enforcer import (
    ReasoningBudgetConfig,
    ReasoningBudgetError,
    ReasoningStreamMonitor,
)
from reasoning_token_budget_enforcer.cli import main as cli_main


class TestReasoningTokenBudgetEnforcer(unittest.TestCase):
    def test_budget_warn_and_hard_stop_emits_close_tag(self):
        cfg = ReasoningBudgetConfig(tier_budgets={"low": 5}, warn_ratio=0.8)
        mon = ReasoningStreamMonitor("low", cfg)
        mon.feed_token("<thinking>")
        for i in range(3):
            self.assertEqual(mon.feed_token(f"t{i}").status, "continue")
        self.assertEqual(mon.feed_token("t3").status, "warn_budget")
        stop = mon.feed_token("t4")
        self.assertEqual(stop.status, "stop_budget_exceeded")
        self.assertEqual(stop.action_token, "</thinking>")
        self.assertTrue(mon.report().budget_exceeded)

    def test_ngram_loop_degeneration_triggers_early_stop(self):
        cfg = ReasoningBudgetConfig(ngram_size=3, max_ngram_repeats=3)
        mon = ReasoningStreamMonitor("high", cfg)
        stream = ["<thinking>", "wait", "maybe", "no"] * 3
        dec = mon.feed_tokens(stream)
        self.assertEqual(dec.status, "stop_loop_detected")
        self.assertEqual(dec.action_token, "</thinking>")
        self.assertEqual(dec.repeated_ngram, ("wait", "maybe", "no"))
        self.assertTrue(mon.report().loop_detected)

    def test_answer_tokens_after_close_tag_do_not_consume_budget(self):
        cfg = ReasoningBudgetConfig(tier_budgets={"low": 4})
        mon = ReasoningStreamMonitor("low", cfg)
        dec = mon.feed_tokens(["<thinking>", "a", "b", "</thinking>", "ans1", "ans2", "ans3", "ans4"])
        self.assertEqual(dec.status, "continue")
        rep = mon.report()
        self.assertEqual(rep.reasoning_tokens_used, 2)
        self.assertEqual(rep.answer_tokens_used, 4)

    def test_invalid_tier_and_config_rejected(self):
        with self.assertRaises(ReasoningBudgetError):
            ReasoningStreamMonitor("unknown-tier")
        with self.assertRaises(ReasoningBudgetError):
            ReasoningBudgetConfig(ngram_size=1)

    def test_cli_main_detects_loop_in_demo_stream(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--tier", "low"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["decision"]["status"], "stop_loop_detected")
        self.assertTrue(data["report"]["loop_detected"])


if __name__ == "__main__":
    unittest.main()
