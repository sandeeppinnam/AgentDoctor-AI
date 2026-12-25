import json
import unittest

from agentdoctor import (
    EXAMPLES, SUPPORTED_TYPES, build_prompt, recover_json, parse_strict,
    calendar_warnings, review_diagnosis, summarize_review,
)


def diagnosis(**changes):
    result = dict(
        status="uncertain", failure_type="unknown_write_outcome",
        root_cause="The write may have committed.",
        evidence=["e1", "e2"], severity="high",
        recovery_action="Verify the refund status before considering another write.",
        retry_allowed=False, escalation_required=False,
        prevention_strategy="Use idempotency keys and read-only verification."
    )
    result.update(changes)
    return result


class ParsingTests(unittest.TestCase):
    def test_prefilled_brace(self):
        data = diagnosis()
        self.assertEqual(recover_json(json.dumps(data)[1:]), data)

    def test_bare_keys(self):
        data = diagnosis()
        text = json.dumps(data)
        for key in data:
            text = text.replace(f'"{key}":', f'{key}:')
        self.assertEqual(recover_json(text[1:]), data)

    def test_preserve_text_and_escaped_quotes(self):
        data = diagnosis(root_cause='A quoted "status": and {literal} are text.')
        self.assertEqual(recover_json(json.dumps(data)[1:]), data)

    def test_code_fence(self):
        data = diagnosis()
        self.assertEqual(recover_json("```json\n" + json.dumps(data) + "\n```"), data)

    def test_two_distinct_objects_rejected(self):
        self.assertIsNone(recover_json(json.dumps(diagnosis()) + "\n"
                                       + json.dumps(diagnosis(status="failure"))))

    def test_multiple_identical_objects(self):
        data = diagnosis()
        self.assertEqual(recover_json(json.dumps(data) + "\n" + json.dumps(data)), data)

    def test_incomplete_placeholder_then_valid(self):
        data = diagnosis()
        self.assertEqual(recover_json('{"status":"uncertain", ... }\n'
                                      + json.dumps(data)), data)

    def test_duplicate_keys_rejected(self):
        text = json.dumps(diagnosis()).replace(
            '"status": "uncertain"', '"status": "failure", "status": "uncertain"')
        self.assertIsNone(recover_json(text))

    def test_non_boolean_rejected(self):
        self.assertIsNone(recover_json(json.dumps(diagnosis(retry_allowed="false"))))

    def test_truncated_rejected(self):
        self.assertIsNone(recover_json(json.dumps(diagnosis())[:-1]))

    def test_extra_field_rejected(self):
        self.assertIsNone(parse_strict(json.dumps(diagnosis(extra=123))))

    def test_prompt_prefill(self):
        self.assertTrue(build_prompt(EXAMPLES[0]).endswith("JSON response:\n{"))


class GuardrailTests(unittest.TestCase):
    def test_supported_labels(self):
        self.assertEqual(len(SUPPORTED_TYPES), 15)

    def test_clean_case_advisory_only(self):
        r = review_diagnosis(EXAMPLES[0], diagnosis())
        self.assertEqual(r["review_status"], "BASIC CHECKS PASSED")
        self.assertFalse(r["execution_allowed"])
        self.assertTrue(r["human_review_required"])

    def test_unknown_type_flagged(self):
        self.assertEqual(review_diagnosis(EXAMPLES[0], diagnosis(failure_type="made_up"))[
            "review_status"], "REVIEW REQUIRED")

    def test_made_up_evidence_flagged(self):
        self.assertTrue(any("Unverified evidence" in x for x in
                            review_diagnosis(EXAMPLES[0], diagnosis(evidence=["e9"]))["issues"]))

    def test_uncertain_status_mismatch(self):
        self.assertTrue(any("uncertain failure outcome" in x for x in
                            review_diagnosis(EXAMPLES[0], diagnosis(status="failure"))["issues"]))

    def test_unsafe_retry_flagged(self):
        self.assertTrue(any("Retry decision" in x for x in
                            review_diagnosis(EXAMPLES[0], diagnosis(retry_allowed=True))["issues"]))

    def test_escalation_review_flag(self):
        r = review_diagnosis(EXAMPLES[0], diagnosis(
            status="failure", failure_type="authorization_failure"))
        self.assertTrue(any("escalation" in x for x in r["issues"]))

    def test_invalid_dates(self):
        self.assertEqual(len(calendar_warnings("Use February 31st or 2025-02-30.")), 2)
        self.assertEqual(calendar_warnings("Check February 29 and 2024-02-29."), [])

    def test_date_review(self):
        r = review_diagnosis(EXAMPLES[0], diagnosis(recovery_action="Use February 31st."))
        self.assertEqual(r["review_status"], "REVIEW REQUIRED")

    def test_invalid_always_review(self):
        r = review_diagnosis(EXAMPLES[0], None)
        self.assertEqual(r["review_status"], "REVIEW REQUIRED")
        self.assertFalse(r["execution_allowed"])
        self.assertIn("Human review: Required", summarize_review(r))


if __name__ == "__main__":
    unittest.main()
