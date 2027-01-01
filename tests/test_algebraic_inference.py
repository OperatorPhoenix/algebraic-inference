"""Standalone `-I -P -B -O`-safe `unittest` suite for `algebraic-inference` (`v0.1.0`).

Zero bare `assert`s; verifies all 16 Arena #12 engines and all 4 Standing Cross-Library Requirements
(Resumption Equivalence, Bound Soundness, Predicate Relevance, Theorem Applicability) strictly on
`numpy` + `verification-kernel` (`0` torch, `0` scipy, `0` sympy, `0` economic_networks, `0` tools.*).
"""
from __future__ import annotations

from contextlib import redirect_stdout
import copy
from fractions import Fraction
import importlib
import io
import json
import pkgutil
import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np
import verification_kernel as vk
import algebraic_inference as ai
from algebraic_inference.cli import main as cli_main


class TestE8PadeAndQuantizationEngines(unittest.TestCase):
    def test_e8_covering_radius_and_nested_quantize_and_pade3_gelu(self) -> None:
        aud = ai.audit_e8_vs_z8_covering_radius(n_samples=256, seed=7)
        self.assertTrue(aud["all_in_e8"])
        self.assertLessEqual(aud["e8_max_sq_err"], 1.0 + 1e-12)
        self.assertGreaterEqual(aud["z8_deep_hole_sq_err"], 2.0 - 1e-12)
        self.assertEqual(aud["e8_at_z8_deep_hole_sq_err"], 0.0)

        rng = np.random.default_rng(11)
        M = rng.normal(size=(16, 16))
        _, _, meta = ai.nested_e8_lattice_quantize(M, b_hi=6, b_lo=4, group_size=8)
        self.assertEqual(meta["bit_exact_split_err"], 0.0)

        pade = ai.build_rational_pade3_gelu()
        self.assertEqual(pade["n_scalars"], 7)
        self.assertLess(pade["linf_err"], 1e-5)

        pts = np.array([[0.5] * 8, [0.25] * 8, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        rec = ai.certify_e8_covering_radius_exact(pts)
        ai.verify_ai_receipt_integrity(rec)
        self.assertTrue(rec["holds"])
        self.assertTrue(rec["theorem_applicability"]["all_hypotheses_satisfied"])

        # Negative counterexample: corrupted candidate violates covering radius -> holds=False, bounded_incomplete
        bad_c = np.zeros_like(pts)
        bad_c[0] = np.array([10.0] * 8)
        rec_bad = ai.certify_e8_covering_radius_exact(pts, candidates=bad_c)
        ai.verify_ai_receipt_integrity(rec_bad)
        self.assertFalse(rec_bad["holds"])
        self.assertEqual(rec_bad["certificate_status"], "bounded_incomplete")
        self.assertFalse(rec_bad["theorem_applicability"]["all_hypotheses_satisfied"])

        rec_split = ai.certify_e8_dyadic_split_exact(17, 5, 4, 1, Fraction(16), Fraction(1, 2), Fraction(1, 8))
        ai.verify_ai_receipt_integrity(rec_split)
        self.assertTrue(rec_split["holds"])
        self.assertEqual(rec_split["summary"]["measured_error"], "0")


class TestResumptionEquivalenceRequirement1(unittest.TestCase):
    def test_resumable_fused_chart_atlas_equivalence_and_mutation_refusals(self) -> None:
        self.assertEqual(ai.OUT_OF_ATLAS, "OUT_OF_ATLAS")
        self.assertEqual(ai.OUT_OF_CHART, "OUT_OF_CHART")
        A = np.array(
            [
                [2.5, 0.1, -0.2, 0.3],
                [-1.2, 2.4, 0.1, -0.2],
                [0.2, -1.0, 2.8, 0.1],
                [-0.3, 0.2, -0.5, 2.6],
            ],
            dtype=np.float64,
        )
        b = np.array([0.1, -0.05, 0.0, 0.05], dtype=np.float64)
        qs = [
            (np.array([1.0, 0.0, 0.0, 0.0]), 1.0),
            (np.array([1.02, 0.01, 0.0, 0.0]), 1.0),
            (np.array([0.0, 1.0, 0.0, 0.0]), 1.0),
            (np.array([0.0, 0.0, 1.0, 0.0]), 1.0),
            (np.array([0.0, 0.0, 1.01, 0.0]), 1.0),
        ]
        fresh = ai.compile_fused_chart_atlas_resumable(A, b, qs, source_id="res-test")
        self.assertEqual(fresh["silent_errors"], 0)
        self.assertGreaterEqual(fresh["hits"], 1)

        snaps: list[dict] = []
        with self.assertRaises(TimeoutError):
            ai.compile_fused_chart_atlas_resumable(
                A, b, qs, source_id="res-test", stop_after_queries=2, checkpoint=lambda s: snaps.append(copy.deepcopy(s))
            )
        self.assertEqual(len(snaps), 1)
        resumed = ai.compile_fused_chart_atlas_resumable(A, b, qs, source_id="res-test", resume=snaps[0])
        self.assertEqual(ai.atlas_result_digest(resumed), ai.atlas_result_digest(fresh))
        self.assertEqual(resumed["trace"], fresh["trace"])

        # Mutated weight matrix A -> MUST refuse fail-closed
        A_mut = A.copy()
        A_mut[0, 0] = -2.5
        with self.assertRaises(ValueError):
            ai.compile_fused_chart_atlas_resumable(A_mut, b, qs, source_id="res-test", resume=snaps[0])

        # Mutated query -> MUST refuse fail-closed
        qs_mut = list(qs)
        qs_mut[0] = (np.array([0.0, 0.0, 0.0, 1.0]), 1.0)
        with self.assertRaises(ValueError):
            ai.compile_fused_chart_atlas_resumable(A, b, qs_mut, source_id="res-test", resume=snaps[0])

        # Tampered chart winner inside checkpoint EVEN WITH recomputed checkpoint_sha256 -> MUST refuse!
        bad_snap = copy.deepcopy(snaps[0])
        bad_snap["charts"][0]["w"] = (bad_snap["charts"][0]["w"] + 1) % 4
        bad_snap["checkpoint_sha256"] = ai.resumable_atlas._checkpoint_digest(bad_snap)
        with self.assertRaises(ValueError):
            ai.compile_fused_chart_atlas_resumable(A, b, qs, source_id="res-test", resume=bad_snap)

    def test_astra_section2_binary64_cancellation_and_overflow_refusal(self) -> None:
        # Astra Counterexample 2A: catastrophic cancellation near binary64 ULP -> Query 2 MUST return OUT_OF_ATLAS, 0 silent errors
        A_b64 = np.array([[1.0, 2.0 ** -53], [0.0, 0.0]], dtype=np.float64)
        b_b64 = np.array([-1.0, 2.0 ** -54], dtype=np.float64)
        qs_b64 = [
            (np.array([1.0, 1.125], dtype=np.float64), 1.0),
            (np.array([1.0, -0.125], dtype=np.float64), 1.0),
        ]
        res_b64 = ai.compile_fused_chart_atlas_resumable(A_b64, b_b64, qs_b64, source_id="astra-2a")
        self.assertEqual(res_b64["silent_errors"], 0)
        self.assertEqual(res_b64["hits"], 0)
        self.assertEqual(res_b64["spawns"], 2)
        self.assertEqual(res_b64["trace"][1]["mode"], ai.OUT_OF_ATLAS)

        rec_b64 = ai.certify_self_growing_atlas_stream_exact(A_b64, b_b64, qs_b64, source_id="astra-2a-cert")
        ai.verify_ai_receipt_integrity(rec_b64)
        self.assertTrue(rec_b64["holds"])
        self.assertEqual(rec_b64["summary"]["silent_errors"], 0)
        self.assertEqual(rec_b64["summary"]["hits"], 0)
        self.assertEqual(rec_b64["summary"]["spawns"], 2)

        # Astra Counterexample 2B: overflowing finite inputs & nonfinite inputs -> MUST refuse fail-closed
        A_ov = np.array([[1e200, 1e200], [0.0, 0.0]], dtype=np.float64)
        b_ov = np.array([0.0, 0.0], dtype=np.float64)
        qs_ov = [(np.array([1e200, 1e200], dtype=np.float64), 1.0)]
        with self.assertRaises(ValueError):
            ai.compile_fused_chart_atlas_resumable(A_ov, b_ov, qs_ov, source_id="astra-2b")
        with self.assertRaises(ValueError):
            ai.compile_fused_chart_atlas_resumable(
                np.array([[np.nan, 0.0], [0.0, 1.0]]), b_ov, [(np.array([1.0, 0.0]), 1.0)]
            )

    def test_astra_section2_subnormal_underflow_and_exponent_stratified_suite(self) -> None:
        # Counterexample 1: 18-output 2^-600 row-difference norm underflow (x=[0]->[1])
        A1 = np.zeros((18, 1), dtype=np.float64)
        A1[17, 0] = 2.0 ** -600
        b1 = np.zeros(18, dtype=np.float64)
        b1[0] = 2.0 ** -601
        b1[1:17] = 2.0 ** -602
        qs1 = [(np.array([0.0], dtype=np.float64), 1.0), (np.array([1.0], dtype=np.float64), 1.0)]
        r1 = ai.compile_fused_chart_atlas_resumable(A1, b1, qs1, source_id="astra-2-sub1")
        self.assertEqual(r1["silent_errors"], 0)
        self.assertEqual(r1["hits"], 0)
        self.assertEqual(r1["spawns"], 2)
        self.assertEqual(r1["trace"][1]["mode"], ai.OUT_OF_ATLAS)
        rec1 = ai.certify_self_growing_atlas_stream_exact(A1, b1, qs1, source_id="astra-2-sub1-cert")
        ai.verify_ai_receipt_integrity(rec1)
        self.assertTrue(rec1["holds"])
        self.assertEqual(rec1["summary"]["silent_errors"], 0)
        self.assertEqual(rec1["summary"]["hits"], 0)

        # Counterexample 2: 18-output 2^-600 displacement norm underflow (A[17,0]=1, x=[0]->[2^-600])
        A2 = np.zeros((18, 1), dtype=np.float64)
        A2[17, 0] = 1.0
        qs2 = [(np.array([0.0], dtype=np.float64), 1.0), (np.array([2.0 ** -600], dtype=np.float64), 1.0)]
        r2 = ai.compile_fused_chart_atlas_resumable(A2, b1, qs2, source_id="astra-2-sub2")
        self.assertEqual(r2["silent_errors"], 0)
        self.assertEqual(r2["hits"], 0)
        self.assertEqual(r2["spawns"], 2)
        self.assertEqual(r2["trace"][1]["mode"], ai.OUT_OF_ATLAS)

        # Counterexample 3: 2^-600 * 2^-600 / 2^-700 scaling-safe product/division
        A3 = np.zeros((18, 1), dtype=np.float64)
        A3[17, 0] = 2.0 ** -600
        b3 = np.zeros(18, dtype=np.float64)
        b3[0] = 2.0 ** -501
        b3[1:17] = 2.0 ** -502
        qs3 = [
            (np.array([0.0], dtype=np.float64), 2.0 ** -700),
            (np.array([2.0 ** -600], dtype=np.float64), 2.0 ** -700),
        ]
        r3 = ai.compile_fused_chart_atlas_resumable(A3, b3, qs3, source_id="astra-2-sub3")
        self.assertEqual(r3["silent_errors"], 0)
        self.assertEqual(r3["hits"], 0)
        self.assertEqual(r3["trace"][1]["mode"], ai.OUT_OF_ATLAS)

        # Exponent-stratified adversarial suite across {-1074, -1022, -600, -53, 0, +53, +500, +1020} with V=24 > 16
        rng = np.random.default_rng(2026)
        for exp in (-1074, -1022, -600, -53, 0, 53, 500, 1020):
            s = float(np.ldexp(1.0, exp))
            A_e = np.zeros((24, 4), dtype=np.float64)
            A_e[0, 0] = s
            A_e[23, 0] = s
            for k in range(1, 23):
                A_e[k, k % 4] = float(np.ldexp(0.25 if (k % 2 == 0) else -0.25, exp))
            b_e = np.zeros(24, dtype=np.float64)
            b_e[0] = s
            b_e[1:23] = float(np.ldexp(0.5, exp))
            q_list = [
                (np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64), 1.0),
                (np.array([0.25, 0.0, 0.0, 0.0], dtype=np.float64), 1.0),
                (np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), 1.0),
                (np.array([2.0, -0.5, 0.25, 0.0], dtype=np.float64), 1.0),
            ]
            # Filter out any query whose float host logits overflow at +1020 (which must be refused fail-closed)
            finite_qs = []
            for xq, sx in q_list:
                lg = (A_e @ xq) / sx + b_e
                if np.all(np.isfinite(lg)):
                    finite_qs.append((xq, sx))
            if finite_qs:
                res_e = ai.compile_fused_chart_atlas_resumable(A_e, b_e, finite_qs, source_id=f"exp-{exp}")
                self.assertEqual(res_e["silent_errors"], 0, f"silent error at exp={exp}")

    def test_public_interface_consistency_c15(self) -> None:
        # 1. audit_runtime_observable_margin_guard vs certify_runtime_margin_guard_exact (0 1e-12 slack, fail-closed)
        sc = np.array([10.0, 2.0, 1.0], dtype=np.float64)
        sh_viol = np.array([10.0 - 1.0 - 2.0 ** -40, 2.0, 1.0], dtype=np.float64)
        mg_v = ai.audit_runtime_observable_margin_guard(sc, 1.0, l_read=1.0, score_host=sh_viol)
        self.assertFalse(mg_v["bound_valid"])
        self.assertFalse(mg_v["herr_verified"])
        rec_v = ai.certify_runtime_margin_guard_exact([Fraction(x) for x in sc], Fraction(1), score_host=[Fraction(x) for x in sh_viol])
        ai.verify_ai_receipt_integrity(rec_v)
        self.assertFalse(rec_v["holds"])
        for bad_b in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                ai.audit_runtime_observable_margin_guard(sc, bad_b, l_read=1.0)
        with self.assertRaises(ValueError):
            ai.audit_runtime_observable_margin_guard(np.array([float("nan"), 1.0]), 0.5, l_read=1.0)

        # 2. propagate_multilayer_error_budget vs evaluate_multilayer_error_recurrence_exact
        pm = ai.propagate_multilayer_error_budget([1.5, 2.0], [0.25, 0.125])
        ev = ai.evaluate_multilayer_error_recurrence_exact([Fraction(3, 2), Fraction(2)], [Fraction(1, 4), Fraction(1, 8)])
        self.assertEqual(Fraction(pm["final_body_error_budget_exact"]), Fraction(ev["summary"]["computed_budget"]))
        self.assertEqual(pm["certification_tier"], "symbolic_budget_only")
        self.assertFalse(pm["unconditional_theorem_certified"])
        # Subnormal upward-safe float check (never underestimates exact Fraction)
        pm_sub = ai.propagate_multilayer_error_budget([2.0 ** -600], [2.0 ** -1074])
        self.assertGreaterEqual(Fraction(pm_sub["final_body_error_budget"]), Fraction(pm_sub["final_body_error_budget_exact"]))
        for bad_L, bad_e in (([-1.0], [0.1]), ([1.0], [-0.1]), ([float("nan")], [0.1]), ([1.0], [float("inf")])):
            with self.assertRaises(ValueError):
                ai.propagate_multilayer_error_budget(bad_L, bad_e)

    def test_astra_section4_shared_chart_distinct_queries(self) -> None:
        # Astra §4: 2 distinct queries sharing 1 chart -> spawns == 1, hits == 1, silent_errors == 0, inherited F5a
        A_id = np.eye(2, dtype=np.float64)
        b_z = np.zeros(2, dtype=np.float64)
        qs_shared = [
            (np.array([1.00, 0.0], dtype=np.float64), 1.0),
            (np.array([1.01, 0.0], dtype=np.float64), 1.0),
        ]
        rec = ai.certify_self_growing_atlas_stream_exact(A_id, b_z, qs_shared, source_id="astra-s4")
        ai.verify_ai_receipt_integrity(rec)
        self.assertTrue(rec["holds"])
        self.assertEqual(rec["certificate_status"], "exact")
        self.assertEqual(rec["summary"]["n_queries"], 2)
        self.assertEqual(rec["summary"]["spawns"], 1)
        self.assertEqual(rec["summary"]["hits"], 1)
        self.assertEqual(rec["summary"]["silent_errors"], 0)
        self.assertGreater(rec["summary"]["min_certified_hit_margin_lb"], 0.0)
        ta = rec["theorem_applicability"]
        self.assertEqual(ta["theorem_fqn"], ai.THEOREM_FQNS["self_growing_stream"])
        self.assertEqual(ta["applicability_status"], "unconditionally_applicable")
        hspawn = [h for h in ta["hypotheses"] if h["lean_binder"] == "hSpawnSound"][0]
        self.assertEqual(hspawn["provenance_class"], "inherited")
        self.assertEqual(hspawn["evidence_ref"], ai.THEOREM_FQNS["rounded_chart_transport_margin"])


class TestBoundSoundnessPredicateRelevanceAndTheoremApplicability(unittest.TestCase):
    def test_bound_soundness_none_unbounded_zero_and_enclosure(self) -> None:
        # None & "unbounded" distinctly preserved and never forged as 0 or exact
        for bad_budget in (None, "unbounded"):
            r = ai.certify_runtime_margin_guard_exact([Fraction(10), Fraction(2)], bad_budget)
            ai.verify_ai_receipt_integrity(r)
            self.assertFalse(r["holds"])
            self.assertFalse(r["conditional_holds"])
            self.assertEqual(r["certificate_status"], "bounded_incomplete")
            self.assertEqual(r["theorem_applicability"]["applicability_status"], "unresolved")
            self.assertEqual(r["summary"]["upper_bound"], bad_budget)
            self.assertNotIn("upper_bound", r["verdict"]["emitted"])

        # Zero budget with exact zero error holds cleanly
        r0 = ai.certify_runtime_margin_guard_exact([Fraction(10), Fraction(2)], Fraction(0), score_host=[Fraction(10), Fraction(2)])
        ai.verify_ai_receipt_integrity(r0)
        self.assertTrue(r0["holds"])
        self.assertEqual(r0["summary"]["upper_bound"], "0")

        # Unverified host (score_host=None) -> herr unresolved -> bounded_incomplete, holds=False
        r_unv = ai.certify_runtime_margin_guard_exact([Fraction(10), Fraction(2)], Fraction(1))
        ai.verify_ai_receipt_integrity(r_unv)
        self.assertFalse(r_unv["holds"])
        self.assertEqual(r_unv["certificate_status"], "bounded_incomplete")
        self.assertEqual(r_unv["theorem_applicability"]["applicability_status"], "unresolved")
        self.assertIn("herr", r_unv["theorem_applicability"]["unresolved_hypotheses"])

        # Caller-assumed herr -> conditional, holds=False, conditional_holds=True
        r_cond_mg = ai.certify_runtime_margin_guard_exact([Fraction(10), Fraction(2)], Fraction(1), assume_herr=True)
        ai.verify_ai_receipt_integrity(r_cond_mg)
        self.assertFalse(r_cond_mg["holds"])
        self.assertTrue(r_cond_mg["conditional_holds"])
        self.assertEqual(r_cond_mg["certificate_status"], "conditional")
        self.assertEqual(r_cond_mg["theorem_applicability"]["applicability_status"], "conditionally_applicable")
        self.assertIn("herr", r_cond_mg["theorem_applicability"]["assumed_hypotheses"])

        # Violated herr (measured_error = 3 > delta = 1) -> holds=False, bounded_incomplete, refuted
        r_viol = ai.certify_runtime_margin_guard_exact([Fraction(10), Fraction(2)], Fraction(1), score_host=[Fraction(7), Fraction(2)])
        ai.verify_ai_receipt_integrity(r_viol)
        self.assertFalse(r_viol["holds"])
        self.assertEqual(r_viol["certificate_status"], "bounded_incomplete")
        self.assertEqual(r_viol["theorem_applicability"]["applicability_status"], "refuted")
        self.assertIsNone(r_viol["summary"]["upper_bound"])

    def test_astra_section3_multilayer_3tier_split_and_counterexamples(self) -> None:
        # Tier 1 symbolic recurrence nonnegativity (layerErrorBudget_nonneg)
        r_t1 = ai.evaluate_multilayer_error_recurrence_exact([Fraction(3, 2), Fraction(2)], [Fraction(1, 4), Fraction(1, 8)])
        ai.verify_ai_receipt_integrity(r_t1)
        self.assertTrue(r_t1["holds"])
        self.assertEqual(r_t1["summary"]["certification_tier"], "symbolic_budget_only")
        self.assertEqual(r_t1["summary"]["computed_budget"], "5/8")
        self.assertIsNone(r_t1["summary"]["measured_error"])

        # Astra §3 Counterexample A: no trajectory witness -> NEVER defaults measured_error to 0, holds=False, unresolved!
        r_unres = ai.certify_multilayer_error_budget_exact([1, 1], [0, 0])
        ai.verify_ai_receipt_integrity(r_unres)
        self.assertFalse(r_unres["holds"])
        self.assertFalse(r_unres["conditional_holds"])
        self.assertEqual(r_unres["certificate_status"], "bounded_incomplete")
        self.assertEqual(r_unres["theorem_applicability"]["applicability_status"], "unresolved")
        self.assertIsNone(r_unres["summary"]["measured_error"])
        self.assertEqual(r_unres["summary"]["certification_tier"], "symbolic_budget_only")
        self.assertIn("hlip", r_unres["theorem_applicability"]["unresolved_hypotheses"])
        self.assertIn("hloc", r_unres["theorem_applicability"]["unresolved_hypotheses"])

        # Explicit assume_layer_hypotheses=True -> conditional, holds=False, conditional_holds=True
        r_cond = ai.certify_multilayer_error_budget_exact([1, 1], [0, 0], assume_layer_hypotheses=True)
        ai.verify_ai_receipt_integrity(r_cond)
        self.assertFalse(r_cond["holds"])
        self.assertTrue(r_cond["conditional_holds"])
        self.assertEqual(r_cond["certificate_status"], "conditional")
        self.assertEqual(r_cond["theorem_applicability"]["applicability_status"], "conditionally_applicable")
        self.assertIn("hlip", r_cond["theorem_applicability"]["assumed_hypotheses"])
        self.assertIn("hloc", r_cond["theorem_applicability"]["assumed_hypotheses"])

        # Tier 2 measured final error enclosure without trajectory witness -> still unresolved (holds=False)
        r_t2 = ai.certify_measured_final_error_enclosure_exact([1, 1], [0, 0], Fraction(0))
        ai.verify_ai_receipt_integrity(r_t2)
        self.assertFalse(r_t2["holds"])
        self.assertEqual(r_t2["summary"]["certification_tier"], "measured_final_enclosure_only")
        self.assertEqual(r_t2["theorem_applicability"]["applicability_status"], "unresolved")

        # Astra §3 Counterexample B: +1 / -1 cancelling layers -> final_dist==0 but hloc_traj FALSIFIED -> refuted!
        r_cancel = ai.certify_multilayer_error_budget_exact(
            [1, 1],
            [0, 0],
            layer_trajectory_witness={
                "host_traj": [[0], [0], [0]],
                "comp_traj": [[0], [1], [0]],
                "host_on_comp_traj": [[0], [1]],
            },
        )
        ai.verify_ai_receipt_integrity(r_cancel)
        self.assertFalse(r_cancel["holds"])
        self.assertFalse(r_cancel["conditional_holds"])
        self.assertEqual(r_cancel["certificate_status"], "bounded_incomplete")
        self.assertEqual(r_cancel["theorem_applicability"]["applicability_status"], "refuted")
        self.assertIn("hloc_traj", r_cancel["theorem_applicability"]["falsified_hypotheses"])

        # Tier 3 verified 2-layer exact rational trajectory witness -> holds=True, exact, unconditionally_applicable!
        r_t3 = ai.certify_multilayer_error_budget_exact(
            [Fraction(3, 2), Fraction(2)],
            [Fraction(1, 4), Fraction(1, 8)],
            layer_trajectory_witness={
                "host_traj": [[Fraction(0), Fraction(0)], [Fraction(1), Fraction(0)], [Fraction(2), Fraction(0)]],
                "comp_traj": [[Fraction(0), Fraction(0)], [Fraction(5, 4), Fraction(0)], [Fraction(19, 8), Fraction(0)]],
                "host_on_comp_traj": [[Fraction(1), Fraction(0)], [Fraction(9, 4), Fraction(0)]],
            },
        )
        ai.verify_ai_receipt_integrity(r_t3)
        self.assertTrue(r_t3["holds"])
        self.assertFalse(r_t3["conditional_holds"])
        self.assertEqual(r_t3["certificate_status"], "exact")
        self.assertEqual(r_t3["theorem_applicability"]["applicability_status"], "unconditionally_applicable")
        self.assertEqual(r_t3["summary"]["measured_error"], "3/8")
        self.assertEqual(r_t3["summary"]["upper_bound"], "5/8")

    def test_predicate_relevance_semantic_c14_v2_and_tamper_refusals(self) -> None:
        # Negative counterexamples return holds=False, refuted cleanly
        r_mc_fail = ai.certify_multichart_contraction_exact(Fraction(4), Fraction(1), Fraction(1), Fraction(2))
        ai.verify_ai_receipt_integrity(r_mc_fail)
        self.assertFalse(r_mc_fail["holds"])
        self.assertEqual(r_mc_fail["certificate_status"], "bounded_incomplete")
        self.assertEqual(r_mc_fail["theorem_applicability"]["applicability_status"], "refuted")
        self.assertIn("halpha", r_mc_fail["theorem_applicability"]["falsified_hypotheses"])

        r_hc_zero = ai.certify_edit_hodge_curl_exact(Fraction(1), Fraction(1))
        ai.verify_ai_receipt_integrity(r_hc_zero)
        self.assertFalse(r_hc_zero["holds"])
        self.assertEqual(r_hc_zero["certificate_status"], "bounded_incomplete")
        self.assertEqual(r_hc_zero["theorem_applicability"]["applicability_status"], "refuted")
        self.assertIn("hcomm_ne", r_hc_zero["theorem_applicability"]["falsified_hypotheses"])

        # Refusal when holds=True with assumed or unresolved hypothesis (Semantic C14 v2)
        v_ok = vk.certificates.core.decide(
            "exact-identity",
            ai.THEOREM_FQNS["edit_hodge_curl"],
            {"hodge_l2_floor": Fraction(1, 4)},
            [("positive floor", "hodge_l2_floor", ">", Fraction(0))],
        )
        ta_assumed = ai.certificates._build_theorem_applicability(
            ai.THEOREM_FQNS["edit_hodge_curl"],
            [
                {"lean_binder": "hfactor", "statement": "factors", "executable_check": "ok", "satisfied": True, "provenance_class": "verified", "evidence_ref": None},
                {"lean_binder": "hcomm_ne", "statement": "comm != 0", "executable_check": "assumed", "satisfied": False, "provenance_class": "assumed", "evidence_ref": "caller_assumption:comm"},
            ],
        )
        with self.assertRaises(ai.AlgebraicInferenceRefusal):
            ai.certificates._seal_receipt(
                operation="edit_hodge_curl",
                proposition_id="ai.test",
                proposition_statement="test",
                theorem_applicability=ta_assumed,
                verdict=v_ok,
                certificate_status="exact",
                exhaustive=True,
            )

        # Refusal when unresolved has satisfied=True
        with self.assertRaises(ai.AlgebraicInferenceRefusal):
            ai.certificates._build_theorem_applicability(
                ai.THEOREM_FQNS["edit_hodge_curl"],
                [{"lean_binder": "hcomm_ne", "statement": "comm != 0", "executable_check": "missing", "satisfied": True, "provenance_class": "unresolved", "evidence_ref": None}],
            )

        # Refusal when inherited/assumed omits evidence_ref
        for pcls in ("inherited", "assumed"):
            with self.assertRaises(ai.AlgebraicInferenceRefusal):
                ai.certificates._build_theorem_applicability(
                    ai.THEOREM_FQNS["edit_hodge_curl"],
                    [{"lean_binder": "hcomm_ne", "statement": "comm != 0", "executable_check": "chk", "satisfied": pcls == "inherited", "provenance_class": pcls, "evidence_ref": None}],
                )

        # Refusal on vacuous count >= 1 predicate
        v_vac = vk.certificates.core.decide(
            "exact-identity",
            ai.THEOREM_FQNS["edit_hodge_curl"],
            {"count": Fraction(5)},
            [("non-empty", "count", ">=", 1)],
        )
        ta_ok = ai.certificates._build_theorem_applicability(
            ai.THEOREM_FQNS["edit_hodge_curl"],
            [
                {"lean_binder": "hfactor", "statement": "factors", "executable_check": "ok", "satisfied": True, "provenance_class": "verified", "evidence_ref": None},
                {"lean_binder": "hcomm_ne", "statement": "comm != 0", "executable_check": "1 != 0", "satisfied": True, "provenance_class": "verified", "evidence_ref": None},
            ],
        )
        with self.assertRaises(ai.AlgebraicInferenceRefusal):
            ai.certificates._seal_receipt(
                operation="edit_hodge_curl",
                proposition_id="ai.test",
                proposition_statement="test",
                theorem_applicability=ta_ok,
                verdict=v_vac,
                certificate_status="exact",
                exhaustive=True,
            )

        # Refusal on outer summary / conditional_holds tamper
        good = ai.certify_edit_hodge_curl_exact(Fraction(3, 2), Fraction(1, 2))
        t1 = copy.deepcopy(good)
        t1["summary"]["hodge_l2_floor"] = "999"
        t1["ai_receipt_sha256"] = ai.certificates._receipt_digest(t1)
        with self.assertRaises(ai.AlgebraicInferenceRefusal):
            ai.verify_ai_receipt_integrity(t1)

        t2 = copy.deepcopy(good)
        t2["conditional_holds"] = True
        t2["ai_receipt_sha256"] = ai.certificates._receipt_digest(t2)
        with self.assertRaises(ai.AlgebraicInferenceRefusal):
            ai.verify_ai_receipt_integrity(t2)

        # Planted bogus FQN refused by resolve_theorem_fqns
        with tempfile.TemporaryDirectory() as td:
            idx_p = Path(td) / "public_theorem_index.json"
            idx_p.write_text(json.dumps({
                "declarations": [
                    {"public_fqn": fqn, "kind": "theorem", "is_compiler_auxiliary": False}
                    for fqn in ai.THEOREM_FQNS.values()
                ]
            }), encoding="utf-8")
            ok_res = ai.resolve_theorem_fqns(list(ai.THEOREM_FQNS.values()), [idx_p])
            self.assertTrue(ok_res["passed"])
            bad_res = ai.resolve_theorem_fqns(["AlgebraicInference.NonExistent.bogus_theorem"], [idx_p])
            self.assertFalse(bad_res["passed"])
            self.assertEqual(bad_res["unresolved_theorem_refs"], ["AlgebraicInference.NonExistent.bogus_theorem"])


class TestCliAndFullModuleImportSweep(unittest.TestCase):
    def test_cli_subcommands(self) -> None:
        for argv in (["self-check"], ["inspect"], ["boundary"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            self.assertIsInstance(json.loads(buf.getvalue()), dict)

    def test_full_module_import_sweep_zero_forbidden_deps(self) -> None:
        imported = []
        for modinfo in pkgutil.walk_packages(ai.__path__, prefix="algebraic_inference."):
            if modinfo.name.endswith(".__main__"):
                continue
            importlib.import_module(modinfo.name)
            imported.append(modinfo.name)
        self.assertGreaterEqual(len(imported), 20)
        for forbidden in ("torch", "sympy", "scipy", "lightgbm", "economic_networks", "exact_numerics", "theia", "arche_dynamics"):
            self.assertNotIn(forbidden, sys.modules)
        self.assertFalse(any(m == "tools" or m.startswith("tools.") for m in sys.modules))


if __name__ == "__main__":
    unittest.main()
