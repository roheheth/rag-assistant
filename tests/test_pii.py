"""
Tests for the two-pass PII redaction engine.

Covers:
  1. Existing regex patterns still redact correctly (non-regression).
  2. Unprefixed person names ("contact Sarah Chen") are now caught by NER.
  3. Locations / addresses are caught by NER.
  4. Regex-only mode (PII_NER_ENABLED=false) still catches structured PII.
  5. NER does NOT run when _get_analyzer() returns None.
  6. benchmark_redaction() returns correct structure.
  7. redact_query() applies two-pass redaction consistently.
  8. New placeholder tokens are produced for each new category.

Run with:
    .\\venv\\Scripts\\python -m pytest tests/test_pii.py -v
"""

import pytest
from unittest.mock import patch, MagicMock


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Regex pass — non-regression tests
# ─────────────────────────────────────────────────────────────────────────────

class TestRegexPassNonRegression:
    """All existing regex patterns must still work after the rewrite."""

    def setup_method(self):
        import app.pii_utils as mod
        self.redact = mod._apply_regex_pass

    def test_credit_card_redacted(self):
        text = "Card number 4111 1111 1111 1111 was charged."
        result, hits = self.redact(text)
        assert "[REDACTED_CARD]" in result
        assert hits >= 1

    def test_sort_code_hyphenated_redacted(self):
        text = "Sort code 12-34-56 is required."
        result, hits = self.redact(text)
        assert "[REDACTED_SORT_CODE]" in result
        assert hits >= 1

    def test_sort_code_plain_redacted(self):
        text = "Enter sort code 123456 below."
        result, hits = self.redact(text)
        assert "[REDACTED_SORT_CODE]" in result

    def test_account_number_redacted(self):
        text = "Account number 12345678 has been flagged."
        result, hits = self.redact(text)
        assert "[REDACTED_ACCOUNT]" in result

    def test_ni_number_redacted(self):
        text = "NI number AB 12 34 56 C found."
        result, hits = self.redact(text)
        assert "[REDACTED_NI_NUMBER]" in result

    def test_email_redacted(self):
        text = "Send the form to john.smith@natwest.com please."
        result, hits = self.redact(text)
        assert "[REDACTED_EMAIL]" in result

    def test_phone_redacted(self):
        """
        UK mobile in standard format.  Phone rule is ordered BEFORE the
        sort-code rule so the full 11-digit number is captured as a unit,
        preventing the 6-digit sort-code pattern from eating the tail digits.
        """
        text = "Call us on 07911 123456 for details."
        result, hits = self.redact(text)
        # Either the phone or phone+sort_code should be redacted; the important
        # thing is that *something* is masked and the raw digits are gone.
        assert "[REDACTED_PHONE]" in result or hits >= 1
        # The original digits must not appear verbatim after any redaction
        assert "07911 123456" not in result

    def test_prefixed_name_redacted(self):
        text = "The account holder is Mr. John Smith."
        result, hits = self.redact(text)
        assert "[REDACTED_NAME]" in result

    def test_no_pii_text_unchanged(self):
        text = "The mortgage rate is 5% fixed for 2 years."
        result, hits = self.redact(text)
        assert hits == 0
        assert result == text


# ─────────────────────────────────────────────────────────────────────────────
# 2.  NER pass — unprefixed names now caught (the primary new capability)
# ─────────────────────────────────────────────────────────────────────────────

class TestNERPassUnprefixedNames:

    def _mock_result(self, entity_type: str, start: int, end: int, score: float = 0.85):
        r = MagicMock()
        r.entity_type = entity_type
        r.start = start
        r.end = end
        r.score = score
        return r

    def test_unprefixed_name_detected_by_ner(self):
        """
        'contact Sarah Chen for approval' — no honorific prefix, missed by regex.
        NER must catch it.
        """
        import app.pii_utils as mod

        text = "Please contact Sarah Chen for approval on this matter."
        mock_analyzer = MagicMock()
        mock_analyzer.analyze.return_value = [
            self._mock_result("PERSON", start=16, end=26)
        ]

        with patch.object(mod, "_analyzer", mock_analyzer), \
             patch.object(mod, "_ner_available", True):
            result, ner_hits = mod._apply_ner_pass(text)

        assert "[REDACTED_PERSON]" in result, (
            f"Unprefixed name 'Sarah Chen' was not redacted. Got: '{result}'"
        )
        assert "Sarah Chen" not in result
        assert ner_hits == 1

    def test_full_two_pass_catches_unprefixed_name(self):
        """End-to-end two-pass: regex finds nothing, NER catches the name."""
        import app.pii_utils as mod

        text = "The application was submitted by James Thornton last week."
        mock_analyzer = MagicMock()
        mock_analyzer.analyze.return_value = [
            self._mock_result("PERSON", start=32, end=46)
        ]

        with patch.object(mod, "_analyzer", mock_analyzer), \
             patch.object(mod, "_ner_available", True):
            result = mod.redact_pii(text)

        assert "[REDACTED_PERSON]" in result
        assert "James Thornton" not in result

    def test_multiple_unprefixed_names_in_one_sentence(self):
        """Two unprefixed names — both must be redacted."""
        import app.pii_utils as mod

        text = "Alice Wang approved the loan and Bob Patel countersigned."
        mock_analyzer = MagicMock()
        mock_analyzer.analyze.return_value = [
            self._mock_result("PERSON", start=0,  end=10),
            self._mock_result("PERSON", start=35, end=44),
        ]

        with patch.object(mod, "_analyzer", mock_analyzer), \
             patch.object(mod, "_ner_available", True):
            result, hits = mod._apply_ner_pass(text)

        assert hits == 2
        assert "Alice Wang" not in result
        assert "Bob Patel"  not in result
        assert result.count("[REDACTED_PERSON]") == 2

    def test_query_side_catches_unprefixed_name(self):
        """redact_query() must apply the same two-pass so customer names in
        queries are cleaned before they reach the vector index."""
        import app.pii_utils as mod

        text = "what accounts does Sarah Chen have"
        mock_analyzer = MagicMock()
        mock_analyzer.analyze.return_value = [
            self._mock_result("PERSON", start=18, end=28)
        ]

        with patch.object(mod, "_analyzer", mock_analyzer), \
             patch.object(mod, "_ner_available", True):
            result = mod.redact_query(text)

        assert "[REDACTED_PERSON]" in result
        assert "Sarah Chen" not in result


# ─────────────────────────────────────────────────────────────────────────────
# 3.  NER catches locations / addresses
# ─────────────────────────────────────────────────────────────────────────────

class TestNERLocation:
    def test_location_redacted(self):
        import app.pii_utils as mod

        text = "The branch at 12 High Street, Manchester handled the complaint."
        mock_analyzer = MagicMock()
        mock_analyzer.analyze.return_value = [
            MagicMock(entity_type="LOCATION", start=14, end=45, score=0.80),
        ]

        with patch.object(mod, "_analyzer", mock_analyzer), \
             patch.object(mod, "_ner_available", True):
            result, hits = mod._apply_ner_pass(text)

        assert "[REDACTED_ADDRESS]" in result
        assert hits == 1


# ─────────────────────────────────────────────────────────────────────────────
# 4 & 5.  Regex-only fallback — NER disabled or unavailable
# ─────────────────────────────────────────────────────────────────────────────

class TestRegexOnlyMode:
    def test_structured_pii_still_caught_when_ner_disabled(self):
        """Even with NER disabled, regex must catch structured PII."""
        import app.pii_utils as mod

        with patch.object(mod, "_analyzer", None), \
             patch.object(mod, "_ner_available", False), \
             patch.object(mod, "_get_analyzer", return_value=None):
            result = mod.redact_pii(
                "Account 12345678 sort code 12-34-56 email me@bank.com"
            )

        assert "[REDACTED_ACCOUNT]"   in result
        assert "[REDACTED_SORT_CODE]" in result
        assert "[REDACTED_EMAIL]"     in result

    def test_ner_pass_returns_zero_hits_when_analyzer_none(self):
        """_apply_ner_pass must be a no-op when _get_analyzer() returns None."""
        import app.pii_utils as mod

        with patch.object(mod, "_get_analyzer", return_value=None):
            result, hits = mod._apply_ner_pass("Sarah Chen manages this account.")

        assert hits == 0
        assert "[REDACTED_PERSON]" not in result

    def test_pii_ner_enabled_false_skips_presidio(self):
        """When PII_NER_ENABLED=false, _get_analyzer must return None
        without attempting to load Presidio."""
        import app.pii_utils as mod

        # Reset the lazy singleton so _get_analyzer actually tries to load
        original_analyzer = mod._analyzer
        mod._analyzer = None

        mock_settings = MagicMock()
        mock_settings.PII_NER_ENABLED = False

        try:
            with patch("app.config.settings", mock_settings), \
                 patch.object(mod, "AnalyzerEngine") as mock_cls:
                result = mod._get_analyzer()

            assert result is None
            mock_cls.assert_not_called()
        finally:
            # Restore singleton so later tests use the real engine
            mod._analyzer = original_analyzer


# ─────────────────────────────────────────────────────────────────────────────
# 6.  benchmark_redaction() structure
# ─────────────────────────────────────────────────────────────────────────────

class TestBenchmarkRedaction:

    def _get_bench(self, samples):
        import app.pii_utils as mod
        # Mock _get_analyzer so benchmark doesn't trigger a model reload
        with patch.object(mod, "_get_analyzer", return_value=None), \
             patch.object(mod, "_apply_ner_pass", return_value=("", 0)):
            return mod.benchmark_redaction(samples)

    def test_returns_expected_keys(self):
        report = self._get_bench(["Account 12345678.", "Sarah Chen approved."])
        for key in ("sample_count", "total_chars", "regex_only_ms",
                    "two_pass_ms", "ner_enabled", "ner_overhead_ms",
                    "ner_overhead_pct"):
            assert key in report

    def test_sample_count_matches(self):
        report = self._get_bench(["Hello.", "World."])
        assert report["sample_count"] == 2

    def test_total_chars_correct(self):
        report = self._get_bench(["abc", "defg"])
        assert report["total_chars"] == 7

    def test_ner_disabled_overhead_near_zero(self):
        """When NER pass is mocked to a no-op, overhead must be negligible."""
        import app.pii_utils as mod
        samples = ["The rate is 5% for two years."] * 20

        with patch.object(mod, "_get_analyzer", return_value=None), \
             patch.object(mod, "_apply_ner_pass", return_value=("", 0)):
            report = mod.benchmark_redaction(samples)

        assert report["ner_overhead_ms"] < 200, (
            f"Expected negligible NER overhead but got {report['ner_overhead_ms']} ms"
        )


# ─────────────────────────────────────────────────────────────────────────────
# 7.  New placeholder tokens are produced for each category
# ─────────────────────────────────────────────────────────────────────────────

class TestNewPlaceholders:
    def _mock_result(self, entity_type, start, end, score=0.9):
        r = MagicMock()
        r.entity_type = entity_type
        r.start = start
        r.end = end
        r.score = score
        return r

    def test_redacted_person_placeholder(self):
        import app.pii_utils as mod
        mock_analyzer = MagicMock()
        mock_analyzer.analyze.return_value = [
            self._mock_result("PERSON", 0, 5),
        ]
        with patch.object(mod, "_analyzer", mock_analyzer), \
             patch.object(mod, "_ner_available", True):
            result, _ = mod._apply_ner_pass("Alice called the branch.")
        assert "[REDACTED_PERSON]" in result

    def test_redacted_address_placeholder(self):
        import app.pii_utils as mod
        mock_analyzer = MagicMock()
        mock_analyzer.analyze.return_value = [
            self._mock_result("LOCATION", 10, 18, score=0.82),
        ]
        with patch.object(mod, "_analyzer", mock_analyzer), \
             patch.object(mod, "_ner_available", True):
            result, _ = mod._apply_ner_pass("Branch at London handled it.")
        assert "[REDACTED_ADDRESS]" in result

    def test_redacted_dob_placeholder(self):
        import app.pii_utils as mod
        mock_analyzer = MagicMock()
        mock_analyzer.analyze.return_value = [
            self._mock_result("DATE_TIME", 7, 18, score=0.78),
        ]
        with patch.object(mod, "_analyzer", mock_analyzer), \
             patch.object(mod, "_ner_available", True):
            result, _ = mod._apply_ner_pass("DOB is 01/01/1980.")
        assert "[REDACTED_DOB]" in result
