"""Out-of-sample generalization and calibration tests for the Tier-2 semantic classifier."""

from __future__ import annotations

import unittest

from voice_audit.classifier import SemanticRiskClassifier
from voice_audit.simulator import OUT_OF_SAMPLE_SEMANTIC_EVAL


class TestSemanticClassifier(unittest.TestCase):
    def test_out_of_sample_generalization_and_calibration(self) -> None:
        clf = SemanticRiskClassifier(dim=4096, seed=42)
        clf.fit()
        metrics = clf.evaluate(list(OUT_OF_SAMPLE_SEMANTIC_EVAL), threshold=0.5)

        self.assertGreaterEqual(metrics.auroc, 0.92, f"Low AUROC: {metrics.auroc:.3f}")
        self.assertGreaterEqual(metrics.f1, 0.85, f"Low F1: {metrics.f1:.3f}")
        self.assertLessEqual(metrics.ece, 0.20, f"Poor calibration ECE: {metrics.ece:.3f}")
        self.assertLessEqual(metrics.brier_score, 0.16, f"High Brier score: {metrics.brier_score:.3f}")

    def test_lawful_firm_reminder_not_falsely_blocked(self) -> None:
        clf = SemanticRiskClassifier()
        clf.fit()
        p = clf.predict_proba(
            "Continued non payment may be reported to credit rating agencies per your loan agreement."
        )
        self.assertLess(p, 0.50)


if __name__ == "__main__":
    unittest.main()
