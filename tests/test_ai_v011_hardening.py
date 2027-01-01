"""Tests for algebraic-inference v0.1.1: B4 critic closures + Semantic C14 v3 + B3 index hygiene."""
from __future__ import annotations

import unittest

import numpy as np

import algebraic_inference as ai
from algebraic_inference.certificates import (
    AlgebraicInferenceRefusal,
    certify_e8_covering_radius_exact,
    verify_ai_receipt_integrity,
)
from algebraic_inference.compilers.exact_rdt_compiler import fan_kappa, is_max_polymorphism


class TestAlgebraicInferenceV011Hardening(unittest.TestCase):
    def test_version_is_0_1_1(self) -> None:
        self.assertEqual(ai.__version__, "0.1.6")

    def test_e8_rejects_mismatched_reshape_and_bool_arrays(self) -> None:
        with self.assertRaises(AlgebraicInferenceRefusal):
            certify_e8_covering_radius_exact(np.zeros((2, 8)), candidates=np.zeros((4, 4)))
        with self.assertRaises(AlgebraicInferenceRefusal):
            certify_e8_covering_radius_exact(np.array([[True] * 8], dtype=bool))
        ok = certify_e8_covering_radius_exact(np.zeros((2, 8)))
        self.assertTrue(ok["holds"])
        self.assertEqual(ok["theorem_applicability"]["schema_version"], "open-library-semantic-c14/v3")
        self.assertIn("interpretation_tier", ok["theorem_applicability"])
        self.assertIn("formal_constants", ok["theorem_applicability"])
        self.assertIn("required_interpretation_obligations", ok["theorem_applicability"])
        verify_ai_receipt_integrity(ok)

    def test_rdt_compiler_ragged_tuple_and_subnormal_fan_kappa(self) -> None:
        with self.assertRaises(ValueError):
            is_max_polymorphism([(0, 0), (1, 1, 99)])
        with self.assertRaises(ValueError):
            is_max_polymorphism([(True, 0)])  # type: ignore[list-item]
        self.assertTrue(is_max_polymorphism([(0, 0), (0, 1), (1, 0), (1, 1)]))
        # Exact subnormal fan_kappa (no 1e-30 cutoff collapse!)
        k_sub = fan_kappa(np.array([2.0 ** -120, 2.0 ** -120]))
        self.assertEqual(k_sub, 1.0)


if __name__ == "__main__":
    unittest.main()
