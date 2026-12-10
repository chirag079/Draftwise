"""Unit tests for Draftwise's deterministic NeMo custom actions.

Run with: python -m unittest discover -s tests -v
"""
import asyncio
import unittest

from guardrail_actions import detect_pii_in_input, redact_pii_in_output, _matches


class SensitiveDataDetectionTests(unittest.TestCase):
    def test_detects_email_from_neMo_025_context_key(self):
        found = asyncio.run(
            detect_pii_in_input(
                context={"last_user_message": "Contact me at jane.doe@example.com"}
            )
        )
        self.assertIn("email", found)

    def test_supports_legacy_context_fallback(self):
        found = asyncio.run(
            detect_pii_in_input(context={"user_message": "Reach me at jane@example.com"})
        )
        self.assertIn("email", found)

    def test_detects_secrets_and_personal_identifiers(self):
        sample = (
            "SSN 123-45-6789, card 4111 1111 1111 1111, "
            "token gsk_1234567890abcdefghijklmnop"
        )
        found = _matches(sample)
        self.assertIn("ssn", found)
        self.assertIn("credit_card", found)
        self.assertIn("groq_key", found)

    def test_card_and_ssn_are_not_mislabelled_as_phone_numbers(self):
        self.assertEqual(_matches("SSN 123-45-6789"), ["ssn"])
        found = _matches("Card 4111 1111 1111 1111")
        self.assertIn("credit_card", found)
        self.assertNotIn("phone", found)

    def test_detects_international_phone_number(self):
        self.assertIn("phone", _matches("Call me at +1 (415) 555-0132"))

    def test_detects_private_key_header(self):
        self.assertIn(
            "private_key",
            _matches("-----BEGIN PRIVATE KEY-----\nredacted\n-----END PRIVATE KEY-----"),
        )

    def test_safe_text_has_no_matches(self):
        self.assertEqual(_matches("A lesson learned while building a FastAPI project."), [])

    def test_output_action_reads_bot_message(self):
        found = asyncio.run(
            redact_pii_in_output(
                context={"bot_message": "Email the team at ops@example.com"}
            )
        )
        self.assertIn("email", found)

    def test_empty_context_fails_safe_without_crashing(self):
        self.assertEqual(asyncio.run(detect_pii_in_input(context=None)), [])
        self.assertEqual(asyncio.run(redact_pii_in_output(context=None)), [])


if __name__ == "__main__":
    unittest.main()
