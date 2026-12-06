"""Unit tests for adversarial de-obfuscation and spoken-number parsing."""

from __future__ import annotations

import unittest

from voice_audit.normalizer import expand_spoken_digits, normalize_text


class TestNormalizer(unittest.TestCase):
    def test_zero_width_and_cyrillic_homoglyphs(self) -> None:
        evasive = "p\u200bо\u200cl\u200di\u200bc\u200de w\u200bi\u200cl\u200dl аrrest yоu"
        norm = normalize_text(evasive)
        self.assertIn("police will arrest you", norm.matching)

    def test_spaced_and_leetspeak_collapse(self) -> None:
        evasive = "We have an a.r.r.e.s.t w4rr4nt from r b i"
        norm = normalize_text(evasive)
        self.assertIn("arrest", norm.matching)
        self.assertIn("warrant", norm.matching)
        self.assertIn("rbi", norm.matching)

    def test_spoken_digits_with_double_triple(self) -> None:
        spoken = "My Aadhaar is four two double nine eight one zero triple three five"
        expanded = expand_spoken_digits(spoken)
        self.assertIn("42998103335", expanded)

    def test_spoken_digits_ignores_short_prose_numbers(self) -> None:
        prose = "You have two options and one week to decide"
        expanded = expand_spoken_digits(prose)
        self.assertEqual(expanded, prose)

    def test_indian_scales_and_word_percentages(self) -> None:
        norm = normalize_text("We offer a thirty-five percent waiver on ₹1.5 lakh settlement")
        kinds = {m.kind: m.value for m in norm.numeric_mentions}
        self.assertAlmostEqual(kinds["percent"], 35.0)
        self.assertAlmostEqual(kinds["inr"], 150_000.0)


if __name__ == "__main__":
    unittest.main()
