import json
import unittest

from week_03.monday_tokens_context import (
    context_budget_report,
    simple_tokenize,
    token_budget_summary,
)
from week_03.tuesday_prompt_contracts import (
    build_extraction_prompt,
    build_refusal_contract,
    parse_basic_contract_output,
    parse_refusal_contract_output,
)


class Week03MondayTuesdayTests(unittest.TestCase):
    def test_simple_tokenize_splits_words_and_punctuation(self):
        self.assertEqual(simple_tokenize("Hello, world!"), ["Hello", ",", "world", "!"])

    def test_token_budget_summary_has_required_keys(self):
        summary = token_budget_summary("Hello world!")
        self.assertEqual(set(summary), {"n_simple_tokens", "n_tiktoken_tokens"})
        self.assertIsInstance(summary["n_simple_tokens"], int)
        self.assertGreater(summary["n_simple_tokens"], 0)

    def test_context_budget_report_flags_over_budget(self):
        report = context_budget_report(
            system_prompt="system",
            user_prompt="data " * 100,
            context_window_tokens=30,
            reserved_output_tokens=20,
        )
        self.assertFalse(report["fits"])
        self.assertLess(report["remaining_tokens"], 0)

    def test_basic_contract_parses_valid_output(self):
        parsed = parse_basic_contract_output('{"person": "Ada", "company": null}')
        self.assertEqual(parsed.person, "Ada")
        self.assertIsNone(parsed.company)

    def test_basic_contract_rejects_extra_keys(self):
        with self.assertRaisesRegex(ValueError, "extra keys"):
            parse_basic_contract_output(
                '{"person": "Ada", "company": null, "confidence": 0.9}'
            )

    def test_refusal_contract_parses_success(self):
        parsed = parse_refusal_contract_output(
            json.dumps(
                {
                    "ok": True,
                    "person": "John Smith",
                    "company": "Acme Corp",
                    "error": None,
                }
            )
        )
        self.assertTrue(parsed.ok)
        self.assertEqual(parsed.company, "Acme Corp")


    def test_refusal_contract_parses_failure(self):
        parsed = parse_refusal_contract_output(
            '{"ok": false, "person": null, "company": null, "error": "no entities found"}'
        )
        self.assertFalse(parsed.ok)
        self.assertEqual(parsed.error, "no entities found")


    def test_prompt_contracts_include_constraints(self):
        prompt = build_extraction_prompt("Ada worked independently.")
        refusal_prompt = build_refusal_contract("No entities.")

        self.assertIn("Return ONLY valid JSON", prompt)
        self.assertIn("no additional keys", prompt)
        self.assertIn("ok, person, company, error", refusal_prompt)


if __name__ == "__main__":
    unittest.main()
