"""
PII Redaction Throughput Benchmark
===================================
Measures regex-only vs. two-pass (regex + NER) ingestion throughput and
prints a report suitable for inclusion in compliance documentation.

Usage:
    python scripts/benchmark_pii.py

Output (example):
    ┌──────────────────────────────────────────────────────────────────┐
    │  NatWest RAG — PII Redaction Throughput Benchmark               │
    ├──────────────────────────────────────────────────────────────────┤
    │  Samples        : 50                                             │
    │  Total chars    : 12 450                                         │
    │  Regex-only     : 4.2 ms                                         │
    │  Two-pass       : 1 840.5 ms                                     │
    │  NER overhead   : 1 836.3 ms  (+43 722 %)                        │
    │  NER enabled    : True                                            │
    │  Recommendation : For batch > 500 pages, set PII_NER_ENABLED=false│
    └──────────────────────────────────────────────────────────────────┘
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Representative banking text samples — typical policy document paragraphs
SAMPLES = [
    "The mortgage product requires a minimum 5% deposit for residential purchases.",
    "Please contact Sarah Chen in the Lending team regarding your application.",
    "Account number 12345678 with sort code 12-34-56 has been flagged for review.",
    "Customer email: john.smith@natwest.com. Phone: 07911 123456.",
    "Mr. James Thornton's application for a £250,000 mortgage was approved.",
    "The branch at 45 High Street, Manchester processed the complaint.",
    "NI number AB 12 34 56 C was verified against HMRC records.",
    "Fixed rate 5.49% applies for a 2-year term on balances up to £500,000.",
    "Bob Patel countersigned the agreement on behalf of NatWest Retail Banking.",
    "Credit card 4111 1111 1111 1111 was cancelled following the security alert.",
    "Consumer Duty requirements mandate clear, fair disclosure on all products.",
    "The FCA compliance team reviewed the policy on 15 March 2026.",
    "Alice Wang submitted the AML report for Q1 2026 to the Risk committee.",
    "Overdraft fees are capped at £8/month as per the revised fee schedule.",
    "LIBOR transition was completed; all legacy contracts now reference SONIA.",
    "Prof. David Okafor chairs the Credit Risk subcommittee at NatWest CIB.",
    "The Basel III capital ratio requirement is 10.5% CET1 for systemically important banks.",
    "Sort code 98-76-54 is associated with the Edinburgh Business Banking hub.",
    "The customer's date of birth was recorded as 01 January 1975.",
    "Fraud detection flagged a transaction to an account in Lagos, Nigeria.",
] * 5   # 100 samples total


def main():
    from app.pii_utils import benchmark_redaction, _get_analyzer

    print("\n" + "=" * 66)
    print("  NatWest RAG — PII Redaction Throughput Benchmark")
    print("=" * 66)

    # Warm-up: force NER model load before timing (load cost is amortised across requests)
    print("\n  Loading NER engine (one-time startup cost)...")
    _ = _get_analyzer()
    print("  NER engine ready.\n")

    report = benchmark_redaction(SAMPLES)

    print(f"  Samples        : {report['sample_count']}")
    print(f"  Total chars    : {report['total_chars']:,}")
    print(f"  Regex-only     : {report['regex_only_ms']:.1f} ms")
    print(f"  Two-pass       : {report['two_pass_ms']:.1f} ms")
    print(f"  NER overhead   : {report['ner_overhead_ms']:.1f} ms  "
          f"(+{report['ner_overhead_pct']:.0f}%)")
    print(f"  NER enabled    : {report['ner_enabled']}")

    if report["ner_overhead_ms"] > 5000:
        print("\n  ⚠️  Recommendation: NER overhead > 5 s for this sample set.")
        print("     For large batch ingestion (> 500 pages), consider setting")
        print("     PII_NER_ENABLED=false in .env to use regex-only mode.")
    else:
        print("\n  ✅ NER overhead is acceptable for normal ingestion workloads.")

    print("=" * 66 + "\n")


if __name__ == "__main__":
    main()
