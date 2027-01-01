"""Command-line interface for `algebraic-inference` (`python -m algebraic_inference`)."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from typing import Any

import numpy as np

from .certificates import THEOREM_FQNS, run_all_certificates
from .runtime.algebraic_e8_wave_pade_parity import build_rational_pade3_gelu

VERSION = "0.1.0"
BOUNDARIES: list[dict[str, Any]] = [
  {
    "id": "AI-B01",
    "title": "Exact Real-Field Lean Proofs vs. IEEE-754 Floating-Point Runtime Evaluation",
    "description": "Lean 4 theorems in AlgebraicInference prove exact inequalities over ℝ / ℤ / ℚ; Python runtime evaluators use IEEE-754 float64/NumPy with explicit conservative margin slack and abstain via OUT_OF_CHART / OUT_OF_ATLAS whenever certified envelopes are violated."
  },
  {
    "id": "AI-B02",
    "title": "Zero-Silent-Error Abstention Coverage vs. Global Chart Completeness",
    "description": "Certified multi-chart atlases guarantee zero silent decision errors inside verified balls/tubes, while inputs outside all certified charts must return OUT_OF_CHART / OUT_OF_ATLAS and fall back to the host model rather than extrapolating silently."
  },
  {
    "id": "AI-B03",
    "title": "Localized Jacobian / Bilinear Envelope Tightness Over Finite Radii",
    "description": "First-order Jacobian folding, Padé(3,3) GELU parity, and E8 quantization bounds hold strictly on their explicitly verified input domains and step-size budgets; domain violation triggers deterministic hypothesis refusal."
  },
  {
    "id": "AI-B04",
    "title": "Cross-Pillar Topological Betti, Stochastic QIF, and Hodge Commutator Bridges Deferred to atlas-whitebox",
    "description": "Seven bridge tail theorems (AI-SNIP-1..3: 5 SimplicialEckmannHodgeBetti, 1 StochasticQIF, 1 DiscreteHodge edit-commutator) are cleanly documented in ALGEBRAIC_INFERENCE_CROSS_PILLAR_BRIDGES.md and deferred to future atlas-whitebox composition so algebraic-inference depends strictly on mathlib + verification-kernel."
  }
]


def run_self_check() -> dict[str, Any]:
    receipts = run_all_certificates()
    pade = build_rational_pade3_gelu()

    ok = all(r["holds"] for r in receipts.values()) and pade["linf_err"] < 1e-5
    if not ok:
        raise RuntimeError("One or more algebraic-inference self-check certificates failed")

    return {
        "status": "PASS",
        "version": VERSION,
        "checks": {
            "e8_max_sq_err": receipts["e8_covering_radius"]["summary"]["measured_error"],
            "e8_dyadic_split_err": receipts["e8_dyadic_split"]["summary"]["measured_error"],
            "pade3_gelu_linf_err": pade["linf_err"],
            "runtime_margin_certified": receipts["runtime_margin_guard"]["holds"],
            "multilayer_budget": receipts["multilayer_error_budget"]["summary"]["upper_bound"],
            "multichart_err": receipts["multichart_contraction"]["summary"]["multi_chart_err"],
            "edit_hodge_l2_floor": receipts["edit_hodge_curl"]["summary"]["hodge_l2_floor"],
            "self_growing_spawns": receipts["self_growing_atlas_stream"]["summary"]["spawns"],
            "self_growing_silent_errors": receipts["self_growing_atlas_stream"]["summary"]["silent_errors"],
        },
        "receipts": receipts,
        "theorem_fqns_count": len(THEOREM_FQNS),
    }


def cmd_inspect() -> dict[str, Any]:
    return {
        "package": "algebraic-inference",
        "import_name": "algebraic_inference",
        "version": VERSION,
        "lean_root_namespace": "AlgebraicInference",
        "lean_module_count": 28,
        "runtime_dependencies": ["numpy>=1.24", "verification-kernel>=0.1.0,<0.2"],
        "zero_torch_core": True,
        "zero_scipy_core": True,
        "zero_sympy_core": True,
        "zero_economic_networks_dep": True,
        "theorem_fqns": THEOREM_FQNS,
        "boundary_ids": [b.get("boundary_id") or b.get("id") for b in BOUNDARIES],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="algebraic-inference", description="Zero-codebook E8 + multi-chart atlas verifier CLI.")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("self-check", help="Run algebraic-inference self-checks.")
    sub.add_parser("inspect", help="Report package version, dependencies, and Lean theorem bindings.")
    sub.add_parser("boundary", help="Display formal mathematical boundaries (AI-B01..AI-B04).")
    args = ap.parse_args(argv)
    if args.command == "self-check":
        print(json.dumps(run_self_check(), indent=2, sort_keys=True))
        return 0
    if args.command == "inspect":
        print(json.dumps(cmd_inspect(), indent=2, sort_keys=True))
        return 0
    if args.command == "boundary":
        print(json.dumps({"version": VERSION, "boundaries": BOUNDARIES}, indent=2, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
