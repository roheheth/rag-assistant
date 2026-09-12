"""
PII (Personally Identifiable Information) Redaction Engine — Two-Pass.

Pass 1 (Regex):  Cheap, deterministic, high-precision for structured patterns.
Pass 2 (NER):    Microsoft Presidio + spaCy en_core_web_lg for unstructured PII
                 (unprefixed names, locations, dates-of-birth, etc.).

NER pass is toggled via config (PII_NER_ENABLED).  When disabled the engine
falls back to regex-only, which is appropriate for large batch ingestion where
NER latency is prohibitive.

Licensing note:
  presidio-analyzer + presidio-anonymizer are MIT-licensed by Microsoft.
  spaCy en_core_web_lg uses the MIT license for the model weights.
  Both are cleared for commercial banking production use.

Placeholder convention (extended):
  [REDACTED_SORT_CODE]   — UK sort code (regex)
  [REDACTED_ACCOUNT]     — UK account number (regex)
  [REDACTED_NI_NUMBER]   — National Insurance number (regex)
  [REDACTED_CARD]        — credit/debit card number (regex)
  [REDACTED_EMAIL]       — email address (regex)
  [REDACTED_PHONE]       — UK phone number (regex)
  [REDACTED_NAME]        — named individual with honorific (regex)
  [REDACTED_PERSON]      — person name detected by NER (new)
  [REDACTED_ADDRESS]     — location / address detected by NER (new)
  [REDACTED_DOB]         — date of birth detected by NER (new)
"""

import re
import time
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ── Optional Presidio imports (module-level for testability) ──────────────────
# Imported unconditionally so patch targets exist; actual usage is still
# gated by PII_NER_ENABLED and the try/except in _get_analyzer().
try:
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    PRESIDIO_AVAILABLE = True
except ImportError:  # pragma: no cover
    AnalyzerEngine = None          # type: ignore
    NlpEngineProvider = None       # type: ignore
    PRESIDIO_AVAILABLE = False

# ── Lazy singleton: Presidio AnalyzerEngine ───────────────────────────────────
# Loaded once on first use; subsequent calls reuse the same instance.

_analyzer: Optional[object] = None
_ner_available: bool = False


def _get_analyzer():
    """
    Lazy-load the Presidio AnalyzerEngine (and its spaCy NLP backend).

    Returns the engine instance, or None if NER is disabled or the
    required packages are not installed.
    """
    global _analyzer, _ner_available

    if _analyzer is not None:
        return _analyzer

    from app.config import settings
    if not settings.PII_NER_ENABLED:
        logger.info("🔍 [PII] NER disabled via PII_NER_ENABLED=false — regex-only mode.")
        return None

    if not PRESIDIO_AVAILABLE:
        logger.warning("⚠️ [PII] presidio-analyzer not installed — regex-only mode.")
        return None

    try:
        provider = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": settings.PII_NER_MODEL}],
        })
        nlp_engine = provider.create_engine()
        _analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
        _ner_available = True
        logger.info(
            f"✅ [PII] Presidio AnalyzerEngine loaded with model '{settings.PII_NER_MODEL}'"
        )
    except Exception as exc:
        logger.warning(
            f"⚠️ [PII] Could not load Presidio/spaCy NER engine ({exc}). "
            "Falling back to regex-only PII redaction."
        )
        _ner_available = False
        _analyzer = None

    return _analyzer


# ── Presidio entity → placeholder mapping ────────────────────────────────────
# Maps Presidio entity types to our placeholder convention.
# GPE is intentionally excluded — it's a spaCy entity type that Presidio does
# not natively recognise (causes warnings). LOCATION covers addresses adequately.

_PRESIDIO_ENTITY_MAP = {
    "PERSON":        "[REDACTED_PERSON]",
    "LOCATION":      "[REDACTED_ADDRESS]",
    "DATE_TIME":     "[REDACTED_DOB]",
    "EMAIL_ADDRESS": "[REDACTED_EMAIL]",
    "PHONE_NUMBER":  "[REDACTED_PHONE]",
    "CREDIT_CARD":   "[REDACTED_CARD]",
    "NRP":           "[REDACTED_PERSON]",   # Nationality / Religion / Political group
}

# ── Regex rules (Pass 1) ──────────────────────────────────────────────────────
# NOTE: Phone is ordered BEFORE sort codes so that a full UK mobile number
# (e.g. 07911 123456) is consumed as a unit before the 6-digit sort-code
# pattern gets a chance to eat the trailing digits.

_PII_RULES = [
    # Credit card: 16 digits with optional spaces or dashes between groups of 4
    (
        r'\b(?:\d{4}[- ]?){3}\d{4}\b',
        "[REDACTED_CARD]",
        "credit card",
    ),
    # UK phone numbers — matched BEFORE sort codes to avoid false splits
    (
        r'(?:\+44\s?|0)(?:\d\s?){9,10}',
        "[REDACTED_PHONE]",
        "phone number",
    ),
    # UK Sort Code: XX-XX-XX or XXXXXX (6 consecutive digits)
    (
        r'\b\d{2}-\d{2}-\d{2}\b',
        "[REDACTED_SORT_CODE]",
        "sort code (hyphenated)",
    ),
    (
        r'\b\d{6}\b(?!\d)',
        "[REDACTED_SORT_CODE]",
        "sort code (plain)",
    ),
    # UK Account Number: 8 consecutive digits
    (
        r'\b\d{8}\b',
        "[REDACTED_ACCOUNT]",
        "account number",
    ),
    # National Insurance Number: AB 12 34 56 C
    (
        r'\b[A-CEGHJ-PR-TW-Z]{2}\s*\d{2}\s*\d{2}\s*\d{2}\s*[A-D]\b',
        "[REDACTED_NI_NUMBER]",
        "NI number",
    ),
    # Email address
    (
        r'\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b',
        "[REDACTED_EMAIL]",
        "email",
    ),
    # Named individuals with honorifics (prefix-anchored, high precision)
    (
        r'\b(?:Mr\.|Mrs\.|Ms\.|Miss|Dr\.|Prof\.)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\b',
        "[REDACTED_NAME]",
        "named individual (honorific)",
    ),
]


def _apply_regex_pass(text: str) -> tuple[str, int]:
    """Apply all regex PII rules. Returns (redacted_text, total_hit_count)."""
    redacted = text
    total_hits = 0
    for pattern, replacement, label in _PII_RULES:
        new_text, count = re.subn(pattern, replacement, redacted)
        if count:
            total_hits += count
            logger.debug(f"🔒 [Regex PII] {count} × {label}")
        redacted = new_text
    return redacted, total_hits


def _apply_ner_pass(text: str) -> tuple[str, int]:
    """
    Run Presidio NER on text that has ALREADY been through the regex pass.
    Returns (redacted_text, ner_hit_count).
    """
    analyzer = _get_analyzer()
    if analyzer is None:
        return text, 0

    try:
        results = analyzer.analyze(
            text=text,
            language="en",
            entities=list(_PRESIDIO_ENTITY_MAP.keys()),
            score_threshold=0.75,
        )

        if not results:
            return text, 0

        # Replace right-to-left so earlier offsets remain valid
        results_sorted = sorted(results, key=lambda r: r.start, reverse=True)

        redacted = text
        hits = 0
        for result in results_sorted:
            placeholder = _PRESIDIO_ENTITY_MAP.get(result.entity_type, "[REDACTED_PII]")
            redacted = redacted[:result.start] + placeholder + redacted[result.end:]
            logger.debug(
                f"🔒 [NER PII] {result.entity_type} (score={result.score:.2f}) "
                f"@ [{result.start}:{result.end}] → {placeholder}"
            )
            hits += 1

        return redacted, hits

    except Exception as exc:
        logger.error(f"❌ [NER PII] Presidio analysis failed: {exc} — skipping NER pass.")
        return text, 0


# ── Public API ────────────────────────────────────────────────────────────────

def redact_pii(text: str, _benchmark: bool = False) -> str:
    """
    Two-pass PII redaction:
      Pass 1 — Regex (always runs): structured UK banking patterns.
      Pass 2 — NER  (if PII_NER_ENABLED=true): unstructured names / addresses.

    Returns sanitised text with all detected PII replaced by placeholders.
    """
    if not text:
        return text

    t0 = time.perf_counter()

    after_regex, regex_hits = _apply_regex_pass(text)
    t_regex = time.perf_counter()

    after_ner, ner_hits = _apply_ner_pass(after_regex)
    t_ner = time.perf_counter()

    total_hits = regex_hits + ner_hits

    if total_hits:
        logger.info(
            f"🔒 [PII] Masked {total_hits} items "
            f"(regex={regex_hits}, ner={ner_hits})"
        )

    if _benchmark:
        logger.info(
            f"⏱️ [PII Benchmark] regex={((t_regex-t0)*1000):.1f} ms  "
            f"ner={((t_ner-t_regex)*1000):.1f} ms  "
            f"total={((t_ner-t0)*1000):.1f} ms  "
            f"chars={len(text)}"
        )

    return after_ner


def redact_query(query: str) -> str:
    """
    Redact PII from a user query before embedding and search.
    Applies the same two-pass redaction as ingestion for consistency.
    """
    return redact_pii(query)


def benchmark_redaction(sample_texts: list[str]) -> dict:
    """
    Measure regex-only vs. two-pass (regex + NER) throughput.
    Returns a dict with timing breakdown for logging / CI reports.
    """
    from app.config import settings

    total_chars = sum(len(t) for t in sample_texts)

    # Regex-only baseline
    t_start = time.perf_counter()
    for t in sample_texts:
        _apply_regex_pass(t)
    regex_ms = (time.perf_counter() - t_start) * 1000

    # Full two-pass
    ner_enabled = settings.PII_NER_ENABLED and _get_analyzer() is not None
    t_start = time.perf_counter()
    for t in sample_texts:
        redact_pii(t)
    twopass_ms = (time.perf_counter() - t_start) * 1000

    result = {
        "sample_count":     len(sample_texts),
        "total_chars":      total_chars,
        "regex_only_ms":    round(regex_ms, 1),
        "two_pass_ms":      round(twopass_ms, 1),
        "ner_enabled":      ner_enabled,
        "ner_overhead_ms":  round(twopass_ms - regex_ms, 1),
        "ner_overhead_pct": round(
            (twopass_ms - regex_ms) / regex_ms * 100 if regex_ms > 0 else 0, 1
        ),
    }

    logger.info(
        f"📊 [PII Benchmark] samples={result['sample_count']} "
        f"chars={result['total_chars']} | "
        f"regex={result['regex_only_ms']} ms | "
        f"two-pass={result['two_pass_ms']} ms | "
        f"NER overhead={result['ner_overhead_ms']} ms "
        f"({result['ner_overhead_pct']}%) | "
        f"NER enabled={result['ner_enabled']}"
    )
    return result
