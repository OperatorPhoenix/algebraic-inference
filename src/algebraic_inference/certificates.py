"""Immutable Certificate, Bound-Soundness & Semantic C14 v2 Theorem-Applicability Bridge for `algebraic-inference`.

Enforces all four Standing Cross-Library Requirements fail-closed (`0` bare `assert`s):
  1. Resumption Equivalence (`resumable_atlas.compile_fused_chart_atlas_resumable`)
  2. Bound Soundness (`None` / `"unbounded"` / `Fraction(0)` strictly distinct; exact `Fraction`
     enclosures with zero `limit_denominator` and zero float-tolerance masking)
  3. Predicate Relevance (`proposition_id`, `proposition_statement`, `decision_projection_sha256`,
     refusing vacuous sample-count-only claims)
  4. Semantic Theorem Applicability (`C14_THEOREM_APPLICABILITY` v2: 4-class hypothesis provenance
     `{"verified", "inherited", "assumed", "unresolved"}`, mandatory `evidence_ref` on
     `"inherited"` and `"assumed"`, strict verdict coupling forbidding `holds=True` or
     `certificate_status="exact"` unless `applicability_status=="unconditionally_applicable"`,
     binding `conditional_holds` and full `theorem_applicability` into `decision_projection_sha256`,
     plus compiled declaration resolver `resolve_theorem_fqns`).
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from verification_kernel.certificates.core import (
    Refusal,
    Verdict,
    decide,
    is_consistent_verdict_payload,
    q,
    verify_verdict,
)

from .runtime import algebraic_e8_wave_pade_parity as e8_mod
from .resumable_atlas import compile_fused_chart_atlas_resumable

AI_RECEIPT_SCHEMA = "algebraic-inference-receipt/v1"
_VACUOUS_COUNT_KEYS = frozenset({"count", "sample_count", "n", "size"})
VALID_PROVENANCE_CLASSES = frozenset({"verified", "inherited", "assumed", "unresolved"})
VALID_APPLICABILITY_STATUSES = frozenset({
    "unconditionally_applicable",
    "conditionally_applicable",
    "unresolved",
    "refuted",
})
VALID_CERTIFICATE_STATUSES = frozenset({"exact", "conditional", "bounded_incomplete"})

THEOREM_FQNS: dict[str, str] = {
    "chart_coverage_monotone_region": "AlgebraicInference.Runtime.SelfGrowingMultiChartAtlasAndRolloutClosure.chart_coverage_step_sound_and_monotone_region",
    "e8_covering_radius": "AlgebraicInference.Runtime.AlgebraicE8LatticeWavePadeParityAtlas.e8_covering_radius_sq_le_one",
    "e8_dyadic_split": "AlgebraicInference.Runtime.AlgebraicE8LatticeWavePadeParityAtlas.e8_bit_exact_dyadic_split",
    "edit_hodge_curl": "AlgebraicInference.Runtime.SelfGrowingMultiChartAtlasAndRolloutClosure.nonzero_edit_commutator_rules_out_commuting_quotient",
    "layer_error_budget_nonneg": "AlgebraicInference.Runtime.FusedWholeModelAtlasRuntime.layerErrorBudget_nonneg",
    "multichart_contraction": "AlgebraicInference.Runtime.SelfGrowingMultiChartAtlasAndRolloutClosure.multichart_quadratic_radius_contraction",
    "multilayer_error_budget": "AlgebraicInference.Runtime.FusedWholeModelAtlasRuntime.multilayer_depth_error_recursion",
    "multilayer_trajectory_recursion": "AlgebraicInference.Runtime.FusedWholeModelAtlasRuntime.multilayer_trajectory_local_error_recursion",
    "rounded_chart_transport_margin": "AlgebraicInference.Runtime.FusedWholeModelAtlasRuntime.rounded_chart_transport_margin_certifies_both_real_and_float_host",
    "runtime_margin_guard": "AlgebraicInference.Runtime.FusedWholeModelAtlasRuntime.runtime_observable_comp_margin_certifies_host",
    "self_growing_chart_count": "AlgebraicInference.Runtime.SelfGrowingMultiChartAtlasAndRolloutClosure.runChartCoverageStream_spawns_eq_chart_count_gain",
    "self_growing_spawns_card_gain": "AlgebraicInference.Runtime.SelfGrowingMultiChartAtlasAndRolloutClosure.runSelfGrowingStream_spawns_eq_card_gain",
    "self_growing_stream": "AlgebraicInference.Runtime.SelfGrowingMultiChartAtlasAndRolloutClosure.runChartCoverageStream_outputs_eq_host"
}


class AlgebraicInferenceRefusal(ValueError):
    """Fail-closed refusal raised on tampered receipts, unsound bounds, vacuous predicates, or unsatisfied hypotheses."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"AI_REFUSAL[{code}]: {detail}")


def _exact_q(value: Any) -> Fraction:
    """Exact rational conversion with ZERO `limit_denominator` or tolerance masking."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise AlgebraicInferenceRefusal("invalid-scalar", "Boolean not accepted as exact rational")
    if isinstance(value, int):
        return Fraction(value, 1)
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if not math.isfinite(fv):
            raise AlgebraicInferenceRefusal("nonfinite-scalar", f"Non-finite float {fv!r}")
        return Fraction(*fv.as_integer_ratio())
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise AlgebraicInferenceRefusal("invalid-rational-string", repr(value)) from exc
    raise AlgebraicInferenceRefusal("invalid-scalar", f"Unsupported scalar type {type(value).__name__}")


def _exact_q_vec(vec: Any) -> list[Fraction]:
    """Convert a scalar or 1-D vector into a non-empty list of exact `Fraction` coordinates."""
    if isinstance(vec, (int, float, Fraction, str, np.integer, np.floating)) and not isinstance(vec, bool):
        return [_exact_q(vec)]
    if isinstance(vec, np.ndarray):
        arr = vec.tolist()
        if not isinstance(arr, list):
            return [_exact_q(arr)]
        vec = arr
    if isinstance(vec, (list, tuple)) and len(vec) >= 1:
        return [_exact_q(v) for v in vec]
    raise AlgebraicInferenceRefusal("invalid-vector", f"Expected non-empty rational vector, got {vec!r}")


def _linf_dist_q(u: Sequence[Fraction], v: Sequence[Fraction]) -> Fraction:
    if len(u) != len(v) or len(u) == 0:
        raise AlgebraicInferenceRefusal("vector-dim-mismatch", f"Cannot compute l_inf distance for lens {len(u)} vs {len(v)}")
    return max(abs(a - b) for a, b in zip(u, v))


def _decision_projection_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    raw_v = payload.get("verdict")
    v_dict = raw_v if isinstance(raw_v, Mapping) else {}
    return {
        "operation": str(payload.get("operation", "")),
        "proposition_id": str(payload.get("proposition_id", "")),
        "proposition_statement": str(payload.get("proposition_statement", "")),
        "theorem_applicability": payload.get("theorem_applicability"),
        "certificate_status": str(payload.get("certificate_status", "")),
        "exhaustive": bool(payload.get("exhaustive")),
        "incompleteness_reasons": list(payload.get("incompleteness_reasons", [])),
        "holds": bool(payload.get("holds")),
        "conditional_holds": bool(payload.get("conditional_holds", False)),
        "summary": payload.get("summary") if isinstance(payload.get("summary"), Mapping) else {},
        "verdict_holds": bool(v_dict.get("holds")),
        "verdict_kind": v_dict.get("kind"),
        "verdict_theorem": v_dict.get("theorem"),
        "verdict_emitted": v_dict.get("emitted"),
        "verdict_predicates": v_dict.get("predicates"),
    }


def _decision_projection_digest(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(_decision_projection_payload(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _receipt_digest(payload: Mapping[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "ai_receipt_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _is_vacuous_count_only(predicates: Sequence[Any]) -> bool:
    if not predicates:
        return True
    for p in predicates:
        if hasattr(p, "lhs") and hasattr(p, "op") and hasattr(p, "rhs"):
            key, op, rhs_raw = str(p.lhs), str(p.op), p.rhs
        elif isinstance(p, Mapping):
            key, op, rhs_raw = str(p.get("lhs", p.get("key", ""))), str(p.get("op", "")), p.get("rhs", p.get("bound"))
        else:
            if len(p) < 4:
                return False
            key, op, rhs_raw = str(p[1]), str(p[2]), p[3]
        try:
            rhs_q = q(rhs_raw)
        except Exception:
            return False
        if not (key in _VACUOUS_COUNT_KEYS and op in (">=", ">") and rhs_q <= Fraction(1)):
            return False
    return True


def _build_theorem_applicability(
    theorem_fqn: str,
    hypotheses: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not isinstance(theorem_fqn, str) or not theorem_fqn.strip():
        raise AlgebraicInferenceRefusal("missing-theorem-fqn", "Non-empty theorem_fqn required")
    if not hypotheses:
        raise AlgebraicInferenceRefusal("empty-hypotheses", "theorem_applicability.hypotheses must be non-empty")

    norm_h: list[dict[str, Any]] = []
    counts: dict[str, int] = {"verified": 0, "inherited": 0, "assumed": 0, "unresolved": 0}
    assumed_h: list[str] = []
    unresolved_h: list[str] = []
    falsified_h: list[str] = []
    unsat_h: list[str] = []

    for h in hypotheses:
        binder = str(h["lean_binder"]).strip()
        stmt = str(h["statement"]).strip()
        chk = str(h["executable_check"]).strip()
        if not binder or not stmt or not chk:
            raise AlgebraicInferenceRefusal("invalid-hypothesis-entry", "lean_binder, statement, and executable_check must be non-empty")
        sat = h["satisfied"]
        if type(sat) is not bool:
            raise AlgebraicInferenceRefusal("invalid-hypothesis-flag", f"{binder}: satisfied must be bool")
        prov = h.get("provenance_class")
        if prov not in VALID_PROVENANCE_CLASSES:
            raise AlgebraicInferenceRefusal("invalid-provenance-class", f"{binder}: provenance_class={prov!r}")
        ev_ref = h.get("evidence_ref", None)
        if ev_ref is not None and not isinstance(ev_ref, str):
            raise AlgebraicInferenceRefusal("invalid-evidence-ref", f"{binder}: evidence_ref must be str | None")
        if prov in ("inherited", "assumed") and (not isinstance(ev_ref, str) or not ev_ref.strip()):
            raise AlgebraicInferenceRefusal("missing-evidence-ref", f"{binder}: provenance_class={prov!r} requires non-empty evidence_ref")
        if prov == "unresolved" and sat is not False:
            raise AlgebraicInferenceRefusal("unresolved-marked-satisfied", f"{binder}: provenance_class='unresolved' MUST have satisfied=False")

        counts[prov] += 1
        norm_h.append({
            "lean_binder": binder,
            "statement": stmt,
            "executable_check": chk,
            "satisfied": sat,
            "provenance_class": prov,
            "evidence_ref": ev_ref,
        })
        if prov == "assumed":
            assumed_h.append(binder)
            unsat_h.append(binder)
        elif prov == "unresolved":
            unresolved_h.append(binder)
            unsat_h.append(binder)
        else:
            if not sat:
                falsified_h.append(binder)
                unsat_h.append(binder)

    all_ver_or_inh = (len(norm_h) > 0) and (len(unsat_h) == 0)
    if falsified_h:
        app_status = "refuted"
    elif unresolved_h:
        app_status = "unresolved"
    elif assumed_h:
        app_status = "conditionally_applicable"
    else:
        app_status = "unconditionally_applicable"

    _tier = (
        "geometric_radius_bound"
        if any(k in theorem_fqn.lower() for k in ("radius", "margin", "contraction", "budget", "recursion"))
        else ("compositional_algebra_law" if any(k in theorem_fqn.lower() for k in ("stream", "spawns", "coverage")) else "algebraic_identity")
    )
    return {
        "schema_version": "open-library-semantic-c14/v3",
        "theorem_fqn": theorem_fqn,
        "interpretation_tier": _tier,
        "formal_constants": {},
        "required_interpretation_obligations": [],
        "provenance_counts": counts,
        "assumed_hypotheses": assumed_h,
        "unresolved_hypotheses": unresolved_h,
        "falsified_hypotheses": falsified_h,
        "unsatisfied_hypotheses": unsat_h,
        "all_hypotheses_verified_or_inherited": all_ver_or_inh,
        "all_hypotheses_satisfied": all_ver_or_inh,
        "applicability_status": app_status,
        "hypotheses": norm_h,
    }


def _validate_theorem_applicability(
    ta: Any,
    verdict: Verdict,
    *,
    certificate_status: str,
    conditional_holds: bool,
    incompleteness_reasons: Sequence[str],
) -> str:
    if not isinstance(ta, Mapping):
        raise AlgebraicInferenceRefusal("missing-theorem-applicability", "theorem_applicability must be a mapping")
    fqn = ta.get("theorem_fqn")
    hyps = ta.get("hypotheses")
    all_sat = ta.get("all_hypotheses_satisfied")
    all_vi = ta.get("all_hypotheses_verified_or_inherited")
    app_status = ta.get("applicability_status")
    prov_counts = ta.get("provenance_counts")
    assumed_h = ta.get("assumed_hypotheses")
    unresolved_h = ta.get("unresolved_hypotheses")
    falsified_h = ta.get("falsified_hypotheses")
    unsat = ta.get("unsatisfied_hypotheses")

    if not isinstance(fqn, str) or not fqn.strip():
        raise AlgebraicInferenceRefusal("invalid-theorem-fqn", repr(fqn))
    if verdict.theorem != fqn:
        raise AlgebraicInferenceRefusal(
            "theorem-fqn-mismatch",
            f"verdict.theorem={verdict.theorem!r} != theorem_applicability.theorem_fqn={fqn!r}",
        )
    if not isinstance(hyps, list) or len(hyps) == 0:
        raise AlgebraicInferenceRefusal("empty-hypotheses", "theorem_applicability.hypotheses must be a non-empty list")
    if type(all_sat) is not bool or type(all_vi) is not bool or all_sat != all_vi:
        raise AlgebraicInferenceRefusal(
            "invalid-theorem-applicability-flags",
            "all_hypotheses_satisfied must equal all_hypotheses_verified_or_inherited (bool)",
        )
    if app_status not in VALID_APPLICABILITY_STATUSES:
        raise AlgebraicInferenceRefusal("invalid-applicability-status", repr(app_status))
    if not isinstance(prov_counts, Mapping) or set(prov_counts.keys()) != VALID_PROVENANCE_CLASSES:
        raise AlgebraicInferenceRefusal("invalid-provenance-counts", repr(prov_counts))
    for lname, lval in (
        ("assumed_hypotheses", assumed_h),
        ("unresolved_hypotheses", unresolved_h),
        ("falsified_hypotheses", falsified_h),
        ("unsatisfied_hypotheses", unsat),
    ):
        if not isinstance(lval, list) or not all(isinstance(x, str) for x in lval):
            raise AlgebraicInferenceRefusal("invalid-hypothesis-list", f"{lname} must be list[str]")

    comp_counts: dict[str, int] = {"verified": 0, "inherited": 0, "assumed": 0, "unresolved": 0}
    comp_assumed: list[str] = []
    comp_unresolved: list[str] = []
    comp_falsified: list[str] = []
    comp_unsat: list[str] = []
    for h in hyps:
        if not isinstance(h, Mapping):
            raise AlgebraicInferenceRefusal("invalid-hypothesis-entry", repr(h))
        for k in ("lean_binder", "statement", "executable_check"):
            if not isinstance(h.get(k), str) or not h[k].strip():
                raise AlgebraicInferenceRefusal("invalid-hypothesis-entry", f"Missing {k}")
        if type(h.get("satisfied")) is not bool:
            raise AlgebraicInferenceRefusal("invalid-hypothesis-entry", "satisfied must be bool")
        prov = h.get("provenance_class")
        if prov not in VALID_PROVENANCE_CLASSES:
            raise AlgebraicInferenceRefusal("invalid-provenance-class", repr(prov))
        if "evidence_ref" not in h:
            raise AlgebraicInferenceRefusal("missing-evidence-ref-key", f"{h['lean_binder']} missing evidence_ref")
        ev = h.get("evidence_ref")
        if ev is not None and not isinstance(ev, str):
            raise AlgebraicInferenceRefusal("invalid-evidence-ref", repr(ev))
        if prov in ("inherited", "assumed") and (not isinstance(ev, str) or not ev.strip()):
            raise AlgebraicInferenceRefusal("missing-evidence-ref", f"{h['lean_binder']}: {prov} requires non-empty evidence_ref")
        if prov == "unresolved" and h["satisfied"] is not False:
            raise AlgebraicInferenceRefusal("unresolved-marked-satisfied", f"{h['lean_binder']}")

        comp_counts[prov] += 1
        binder = h["lean_binder"]
        if prov == "assumed":
            comp_assumed.append(binder)
            comp_unsat.append(binder)
        elif prov == "unresolved":
            comp_unresolved.append(binder)
            comp_unsat.append(binder)
        elif not h["satisfied"]:
            comp_falsified.append(binder)
            comp_unsat.append(binder)

    comp_all_vi = (len(hyps) > 0) and (len(comp_unsat) == 0)
    if comp_falsified:
        comp_status = "refuted"
    elif comp_unresolved:
        comp_status = "unresolved"
    elif comp_assumed:
        comp_status = "conditionally_applicable"
    else:
        comp_status = "unconditionally_applicable"

    if (
        dict(prov_counts) != comp_counts
        or assumed_h != comp_assumed
        or unresolved_h != comp_unresolved
        or falsified_h != comp_falsified
        or unsat != comp_unsat
        or all_vi != comp_all_vi
        or all_sat != comp_all_vi
        or app_status != comp_status
    ):
        raise AlgebraicInferenceRefusal(
            "theorem-applicability-inconsistent",
            f"Declared status={app_status} counts={dict(prov_counts)} vs computed status={comp_status} counts={comp_counts}",
        )

    # Strict Semantic C14 v2 Verdict Coupling
    if verdict.holds and comp_status != "unconditionally_applicable":
        raise AlgebraicInferenceRefusal(
            "holds-without-unconditional-applicability",
            f"holds=True forbidden under applicability_status={comp_status!r}",
        )
    if certificate_status == "exact" and (comp_status != "unconditionally_applicable" or not verdict.holds):
        raise AlgebraicInferenceRefusal(
            "exact-without-unconditional-applicability",
            f"certificate_status='exact' forbidden under applicability_status={comp_status!r}, holds={verdict.holds}",
        )
    if comp_status == "conditionally_applicable":
        if certificate_status != "conditional" or verdict.holds or (not conditional_holds):
            raise AlgebraicInferenceRefusal(
                "invalid-conditional-coupling",
                f"conditionally_applicable requires certificate_status='conditional', holds=False, conditional_holds=True",
            )
        for ab in comp_assumed:
            if not any(ab in r for r in incompleteness_reasons):
                raise AlgebraicInferenceRefusal(
                    "missing-assumed-incompleteness-reason",
                    f"incompleteness_reasons must list assumed hypothesis {ab!r}",
                )
    elif comp_status in ("unresolved", "refuted"):
        if certificate_status != "bounded_incomplete" or verdict.holds or conditional_holds:
            raise AlgebraicInferenceRefusal(
                "invalid-unresolved-or-refuted-coupling",
                f"{comp_status} requires certificate_status='bounded_incomplete', holds=False, conditional_holds=False",
            )
    else:
        if conditional_holds:
            raise AlgebraicInferenceRefusal(
                "conditional-holds-on-unconditional",
                "conditional_holds must be False when applicability_status=='unconditionally_applicable'",
            )
    return comp_status


def _verify_bound_soundness(
    *,
    reloaded: Verdict,
    summary: Mapping[str, Any],
    certificate_status: str,
    exhaustive: bool,
) -> None:
    em = reloaded.emitted
    if "bound_available" in em:
        avail = em["bound_available"]
        if avail not in (Fraction(0), Fraction(1)):
            raise AlgebraicInferenceRefusal("invalid-bound-availability", repr(avail))
        if avail == Fraction(0):
            if "upper_bound" in em:
                raise AlgebraicInferenceRefusal(
                    "forged-bound-when-unavailable",
                    "Numeric upper_bound must be omitted when bound_available == 0",
                )
            if summary.get("upper_bound") not in (None, "unbounded"):
                raise AlgebraicInferenceRefusal(
                    "forged-summary-bound-when-unavailable",
                    f"Summary upper_bound must be None or 'unbounded' when unavailable, got {summary.get('upper_bound')!r}",
                )
            if reloaded.holds or certificate_status != "bounded_incomplete" or exhaustive:
                raise AlgebraicInferenceRefusal(
                    "invalid-unavailable-bound-status",
                    "Unavailable/unbounded bound requires holds=False, bounded_incomplete, exhaustive=False",
                )
        else:
            if "upper_bound" not in em:
                raise AlgebraicInferenceRefusal("missing-upper-bound", "upper_bound required when bound_available == 1")
            ub = em["upper_bound"]
            if ub < Fraction(0):
                raise AlgebraicInferenceRefusal("negative-upper-bound", f"upper_bound={ub} < 0")
            if "measured_error" in em:
                me = em["measured_error"]
                if me < Fraction(0) or me > ub:
                    raise AlgebraicInferenceRefusal(
                        "unsound-error-bound",
                        f"measured_error={me} outside [0, {ub}]",
                    )
            if summary.get("upper_bound") != str(ub):
                raise AlgebraicInferenceRefusal(
                    "summary-bound-mismatch",
                    f"summary upper_bound={summary.get('upper_bound')!r} != {str(ub)!r}",
                )
    if "lower_bound" in em and "upper_bound" in em:
        if em["lower_bound"] > em["upper_bound"]:
            raise AlgebraicInferenceRefusal("inverted-interval", f"{em['lower_bound']} > {em['upper_bound']}")


def _seal_receipt(
    *,
    operation: str,
    proposition_id: str,
    proposition_statement: str,
    theorem_applicability: Mapping[str, Any],
    verdict: Verdict,
    certificate_status: str,
    exhaustive: bool,
    conditional_holds: bool = False,
    incompleteness_reasons: Sequence[str] = (),
    summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    verdict.verify_consistency()
    if not isinstance(proposition_id, str) or not proposition_id.strip():
        raise AlgebraicInferenceRefusal("missing-proposition-id", "Non-empty proposition_id required")
    if not isinstance(proposition_statement, str) or not proposition_statement.strip():
        raise AlgebraicInferenceRefusal("missing-proposition-statement", "Non-empty proposition_statement required")
    if _is_vacuous_count_only(verdict.predicates):
        raise AlgebraicInferenceRefusal("vacuous-predicate", f"{operation}: predicates test sample count only")
    if type(conditional_holds) is not bool:
        raise AlgebraicInferenceRefusal("invalid-conditional-holds", "conditional_holds must be bool")
    reasons = [str(r) for r in incompleteness_reasons]
    if certificate_status not in VALID_CERTIFICATE_STATUSES:
        raise AlgebraicInferenceRefusal("invalid-certificate-status", repr(certificate_status))
    if certificate_status == "exact" and (not exhaustive or bool(reasons)):
        raise AlgebraicInferenceRefusal(
            "invalid-exact-status",
            f"{operation}: cannot seal exact when exhaustive={exhaustive}, reasons={reasons}",
        )
    if certificate_status == "conditional" and (exhaustive or not reasons):
        raise AlgebraicInferenceRefusal(
            "invalid-conditional-status",
            f"{operation}: conditional requires exhaustive=False and non-empty reasons",
        )
    if certificate_status == "bounded_incomplete" and (exhaustive and not reasons):
        raise AlgebraicInferenceRefusal(
            "invalid-bounded-status",
            f"{operation}: bounded_incomplete requires exhaustive=False or non-empty reasons",
        )
    _validate_theorem_applicability(
        theorem_applicability,
        verdict,
        certificate_status=certificate_status,
        conditional_holds=conditional_holds,
        incompleteness_reasons=reasons,
    )
    summary_dict = dict(summary or {})
    _verify_bound_soundness(
        reloaded=verdict,
        summary=summary_dict,
        certificate_status=certificate_status,
        exhaustive=bool(exhaustive),
    )
    receipt: dict[str, Any] = {
        "schema": AI_RECEIPT_SCHEMA,
        "operation": operation,
        "proposition_id": proposition_id,
        "proposition_statement": proposition_statement,
        "theorem_applicability": dict(theorem_applicability),
        "certificate_status": certificate_status,
        "exhaustive": bool(exhaustive),
        "incompleteness_reasons": reasons,
        "holds": bool(verdict.holds),
        "conditional_holds": bool(conditional_holds),
        "verdict": verdict.to_dict(),
        "summary": summary_dict,
    }
    receipt["decision_projection_sha256"] = _decision_projection_digest(receipt)
    receipt["ai_receipt_sha256"] = _receipt_digest(receipt)
    return receipt


def verify_ai_receipt_integrity(receipt_or_verdict: Mapping[str, Any] | Verdict) -> dict[str, Any] | Verdict:
    """Fail-closed verifier enforcing digest binding, bound soundness, predicate relevance, and Semantic C14 v2."""
    if isinstance(receipt_or_verdict, Verdict):
        try:
            return verify_verdict(receipt_or_verdict)
        except Refusal as exc:
            raise AlgebraicInferenceRefusal("inconsistent-verdict", str(exc)) from exc
    if not isinstance(receipt_or_verdict, Mapping):
        raise AlgebraicInferenceRefusal("invalid-receipt", f"Expected mapping, got {type(receipt_or_verdict).__name__}")
    if receipt_or_verdict.get("schema") != AI_RECEIPT_SCHEMA:
        raise AlgebraicInferenceRefusal("invalid-receipt-schema", repr(receipt_or_verdict.get("schema")))
    if receipt_or_verdict.get("ai_receipt_sha256") != _receipt_digest(receipt_or_verdict):
        raise AlgebraicInferenceRefusal("receipt-digest-mismatch", "ai_receipt_sha256 mismatch")
    if receipt_or_verdict.get("decision_projection_sha256") != _decision_projection_digest(receipt_or_verdict):
        raise AlgebraicInferenceRefusal("decision-projection-mismatch", "decision_projection_sha256 mismatch")

    for k in ("proposition_id", "proposition_statement"):
        if not isinstance(receipt_or_verdict.get(k), str) or not receipt_or_verdict[k].strip():
            raise AlgebraicInferenceRefusal("missing-proposition-meta", f"{k} missing or empty")

    status = receipt_or_verdict.get("certificate_status")
    exhaustive = receipt_or_verdict.get("exhaustive")
    reasons = receipt_or_verdict.get("incompleteness_reasons")
    summary = receipt_or_verdict.get("summary")
    cond_holds = receipt_or_verdict.get("conditional_holds")
    if status not in VALID_CERTIFICATE_STATUSES or type(exhaustive) is not bool or type(cond_holds) is not bool:
        raise AlgebraicInferenceRefusal("invalid-status-or-flags", "Malformed certificate_status/exhaustive/conditional_holds")
    if not isinstance(reasons, list) or not all(isinstance(r, str) for r in reasons):
        raise AlgebraicInferenceRefusal("invalid-reasons", "incompleteness_reasons must be list[str]")
    if not isinstance(summary, Mapping):
        raise AlgebraicInferenceRefusal("invalid-summary", "summary must be mapping")
    if status == "exact" and (not exhaustive or len(reasons) > 0):
        raise AlgebraicInferenceRefusal("forged-exact-status", "exact contradicts exhaustive/reasons")
    if status == "conditional" and (exhaustive or len(reasons) == 0):
        raise AlgebraicInferenceRefusal("forged-conditional-status", "conditional requires exhaustive=False and reasons")
    if status == "bounded_incomplete" and (exhaustive and len(reasons) == 0):
        raise AlgebraicInferenceRefusal("invalid-bounded-status", "bounded_incomplete requires non-exhaustive or reasons")

    raw_v = receipt_or_verdict.get("verdict")
    if not isinstance(raw_v, Mapping) or not is_consistent_verdict_payload(raw_v):
        raise AlgebraicInferenceRefusal("inconsistent-embedded-verdict", "Embedded vk.Verdict failed consistency check")
    try:
        reloaded = verify_verdict(raw_v)
    except Refusal as exc:
        raise AlgebraicInferenceRefusal("inconsistent-embedded-verdict", str(exc)) from exc

    if _is_vacuous_count_only(reloaded.predicates):
        raise AlgebraicInferenceRefusal("vacuous-predicate", "Embedded verdict predicates test sample count only")
    if type(receipt_or_verdict.get("holds")) is not bool or receipt_or_verdict["holds"] != reloaded.holds:
        raise AlgebraicInferenceRefusal("holds-mismatch", "Outer holds disagrees with embedded verdict.holds")

    _validate_theorem_applicability(
        receipt_or_verdict.get("theorem_applicability"),
        reloaded,
        certificate_status=status,
        conditional_holds=cond_holds,
        incompleteness_reasons=reasons,
    )
    _verify_bound_soundness(reloaded=reloaded, summary=summary, certificate_status=status, exhaustive=exhaustive)
    return dict(receipt_or_verdict)


def resolve_theorem_fqns(
    fqns_or_receipts: Sequence[str | Mapping[str, Any]],
    index_paths: Sequence[Path | str],
) -> dict[str, Any]:
    """Resolve every theorem FQN against compiled non-auxiliary `kind == 'theorem'` entries in `public_theorem_index.json`."""
    valid_theorems: set[str] = set()
    for p in index_paths:
        ip = Path(p)
        if not ip.is_file():
            continue
        data = json.loads(ip.read_text(encoding="utf-8"))
        entries = data.get("declarations") or data.get("entries") or []
        for e in entries:
            fqn = e.get("public_fqn") or e.get("fqn") or e.get("name")
            is_aux = bool(e.get("is_compiler_auxiliary", False))
            kind = str(e.get("kind", ""))
            if fqn and not is_aux and kind == "theorem":
                valid_theorems.add(str(fqn))

    requested: list[str] = []
    for item in fqns_or_receipts:
        if isinstance(item, str):
            requested.append(item)
        elif isinstance(item, Mapping):
            ta = item.get("theorem_applicability")
            if isinstance(ta, Mapping) and isinstance(ta.get("theorem_fqn"), str):
                requested.append(ta["theorem_fqn"])
    uniq = sorted(set(requested))
    unresolved = [f for f in uniq if f not in valid_theorems]
    return {
        "passed": len(uniq) > 0 and len(unresolved) == 0,
        "resolved_count": len(uniq) - len(unresolved),
        "total_requested": len(uniq),
        "resolved_fqns": [f for f in uniq if f in valid_theorems],
        "unresolved_theorem_refs": unresolved,
    }


def _is_exact_in_e8(row_q: Sequence[Fraction]) -> bool:
    """Exact rational E8 membership (`0` float tolerance): D8 union (D8 + (1/2)^8)."""
    if len(row_q) != 8:
        return False
    if all(v.denominator == 1 for v in row_q):
        return (sum(v.numerator for v in row_q) & 1) == 0
    if all((v - Fraction(1, 2)).denominator == 1 for v in row_q):
        return (sum((v - Fraction(1, 2)).numerator for v in row_q) & 1) == 0
    return False


def certify_e8_covering_radius_exact(
    points: np.ndarray,
    *,
    candidates: np.ndarray | None = None,
) -> dict[str, Any]:
    """Certify exact rational `E8` membership & covering radius `||x - c||_2^2 <= 1` (`0` tolerance masking)."""
    def _strict_e8_array(raw: Any, *, label: str) -> tuple[np.ndarray, int]:
        if isinstance(raw, (str, bytes, Mapping)):
            raise AlgebraicInferenceRefusal(f"invalid-e8-{label}", f"{label} must be numeric 1D/2D array, got {type(raw).__name__}")
        arr_obj = np.asarray(raw, dtype=object)
        if arr_obj.ndim == 0 or arr_obj.ndim > 2 or arr_obj.size == 0:
            raise AlgebraicInferenceRefusal(f"invalid-e8-{label}", f"Expected non-empty 1D/2D array, got shape {arr_obj.shape}")
        if hasattr(raw, "dtype") and getattr(raw.dtype, "kind", "") == "b":
            raise AlgebraicInferenceRefusal("bool-input", f"{label}: boolean array rejected")
        for el in arr_obj.flat:
            if isinstance(el, (bool, np.bool_)):
                raise AlgebraicInferenceRefusal("bool-input", f"{label}: boolean element rejected")
        orig_ndim = int(arr_obj.ndim)
        try:
            arr_f = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise AlgebraicInferenceRefusal(f"invalid-e8-{label}", f"{label}: non-numeric or ragged input: {exc}") from exc
        if not bool(np.all(np.isfinite(arr_f))):
            raise AlgebraicInferenceRefusal(f"invalid-e8-{label}", f"{label}: non-finite values rejected")
        if arr_f.ndim == 1:
            if arr_f.shape[0] != 8:
                raise AlgebraicInferenceRefusal(f"invalid-e8-{label}", f"{label}: 1D vector must have length 8, got {arr_f.shape[0]}")
            arr_f = arr_f.reshape(1, 8)
        elif arr_f.shape[1] != 8 or arr_f.shape[0] < 1:
            raise AlgebraicInferenceRefusal(f"invalid-e8-{label}", f"{label}: expected (*, 8), got {arr_f.shape}")
        return arr_f, orig_ndim

    X, x_orig_ndim = _strict_e8_array(points, label="points")
    if candidates is None:
        C = e8_mod.nearest_e8(X)
    else:
        C, c_orig_ndim = _strict_e8_array(candidates, label="candidates")
        if C.shape != X.shape:
            raise AlgebraicInferenceRefusal(
                "e8-shape-mismatch",
                f"candidates shape {C.shape} != points shape {X.shape} (silent reshape forbidden)",
            )
        if x_orig_ndim == 2 and c_orig_ndim == 1 and X.shape[0] != 1:
            raise AlgebraicInferenceRefusal("e8-shape-mismatch", "1D candidates incompatible with multi-row 2D points")
    in_e8_count = 0
    max_sq = Fraction(0)
    for i in range(X.shape[0]):
        x_q = [_exact_q(float(v)) for v in X[i]]
        c_q = [_exact_q(float(v)) for v in C[i]]
        if _is_exact_in_e8(c_q):
            in_e8_count += 1
        d2 = sum((a - b) * (a - b) for a, b in zip(x_q, c_q))
        if d2 > max_sq:
            max_sq = d2

    all_in_e8 = in_e8_count == X.shape[0]
    ub = Fraction(1, 1)
    within_bound = max_sq <= ub
    ta = _build_theorem_applicability(
        THEOREM_FQNS["e8_covering_radius"],
        [
            {
                "lean_binder": "x",
                "statement": "x : Fin 8 -> R (finite 8-dimensional vector)",
                "executable_check": "shape[-1]==8 and all finite",
                "satisfied": True,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
            {
                "lean_binder": "c_in_E8",
                "statement": "InE8 c (every candidate lies strictly in D8 union (D8 + 1/2))",
                "executable_check": f"exact rational E8 parity check ({in_e8_count}/{X.shape[0]})",
                "satisfied": all_in_e8,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
            {
                "lean_binder": "sq_dist_le_one",
                "statement": "sum_i (x_i - c_i)^2 <= 1",
                "executable_check": f"exact max_sq={max_sq} <= 1",
                "satisfied": within_bound,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
        ],
    )
    if not (all_in_e8 and within_bound):
        reasons = []
        if not all_in_e8:
            reasons.append(f"in_e8_failures={X.shape[0] - in_e8_count}")
        if not within_bound:
            reasons.append(f"measured_sq_err={max_sq} exceeds theoretical E8 covering radius 1")
        v = decide(
            "exact-identity",
            THEOREM_FQNS["e8_covering_radius"],
            {
                "n_points": q(X.shape[0]),
                "in_e8_failures": q(X.shape[0] - in_e8_count),
                "measured_error": max_sq,
                "bound_available": q(0),
            },
            [
                ("zero E8 membership failures", "in_e8_failures", "==", 0),
                ("covering radius bound satisfied", "bound_available", "==", 1),
            ],
        )
        return _seal_receipt(
            operation="e8_covering_radius",
            proposition_id="ai.e8.covering_radius_sq_le_one",
            proposition_statement="Every decoded vector lies strictly in E8 and satisfies exact rational ||x - c||_2^2 <= 1.",
            theorem_applicability=ta,
            verdict=v,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=reasons,
            summary={
                "n_points": int(X.shape[0]),
                "all_in_e8": all_in_e8,
                "measured_error": str(max_sq),
                "upper_bound": None,
            },
        )

    v = decide(
        "exact-identity",
        THEOREM_FQNS["e8_covering_radius"],
        {
            "n_points": q(X.shape[0]),
            "in_e8_failures": q(X.shape[0] - in_e8_count),
            "measured_error": max_sq,
            "upper_bound": ub,
            "bound_available": q(1),
        },
        [
            ("zero E8 membership failures", "in_e8_failures", "==", 0),
            ("exact max squared distance <= 1", "measured_error", "<=", ub),
        ],
    )
    return _seal_receipt(
        operation="e8_covering_radius",
        proposition_id="ai.e8.covering_radius_sq_le_one",
        proposition_statement="Every decoded vector lies strictly in E8 and satisfies exact rational ||x - c||_2^2 <= 1.",
        theorem_applicability=ta,
        verdict=v,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={
            "n_points": int(X.shape[0]),
            "all_in_e8": all_in_e8,
            "measured_error": str(max_sq),
            "upper_bound": str(ub),
        },
    )


def certify_e8_dyadic_split_exact(
    U_hi: int, U_lo: int, b_lo: int, coset: int, off: Any, mid: Any, qsc: Any
) -> dict[str, Any]:
    """Exact rational verification of `e8_bit_exact_dyadic_split` (`0` residual)."""
    nat_ok = (
        type(U_hi) is int and U_hi >= 0
        and type(U_lo) is int and U_lo >= 0
        and type(b_lo) is int and b_lo >= 0
    )
    coset_ok = type(coset) is int and coset in (0, 1)
    off_q, mid_q, qsc_q = _exact_q(off), _exact_q(mid), _exact_q(qsc)
    shift = Fraction(1 << max(b_lo, 0), 1) if type(b_lo) is int and b_lo >= 0 else Fraction(1, 1)
    mid_off = (shift - Fraction(1)) / Fraction(2) + Fraction(1, 4)
    c_coarse = Fraction(U_hi) * shift + mid_off - off_q
    c_delta = Fraction(U_lo) + Fraction(coset, 2) - mid_off
    lhs = mid_q + qsc_q * (c_coarse + c_delta)
    rhs = mid_q + qsc_q * (Fraction((1 << max(b_lo, 0)) * U_hi + U_lo) + Fraction(coset, 2) - off_q)
    res = abs(lhs - rhs)
    ta = _build_theorem_applicability(
        THEOREM_FQNS["e8_dyadic_split"],
        [
            {
                "lean_binder": "U_hi_U_lo_b_lo",
                "statement": "U_hi U_lo b_lo : Nat",
                "executable_check": f"U_hi={U_hi}, U_lo={U_lo}, b_lo={b_lo} non-negative ints",
                "satisfied": nat_ok,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
            {
                "lean_binder": "coset",
                "statement": "coset in {0, 1}",
                "executable_check": f"coset={coset}",
                "satisfied": coset_ok,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
        ],
    )
    if not (nat_ok and coset_ok and res == Fraction(0)):
        v = decide(
            "exact-identity",
            THEOREM_FQNS["e8_dyadic_split"],
            {"measured_error": res, "bound_available": q(0), "hypotheses_ok": q(1 if (nat_ok and coset_ok) else 0)},
            [
                ("nat and coset hypotheses hold", "hypotheses_ok", "==", 1),
                ("exact dyadic split residual is zero", "measured_error", "==", Fraction(0)),
            ],
        )
        return _seal_receipt(
            operation="e8_dyadic_split",
            proposition_id="ai.e8.bit_exact_dyadic_split",
            proposition_statement="Nested 2-plane dyadic E8 split reconstructs the exact fine coordinate with zero residual.",
            theorem_applicability=ta,
            verdict=v,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=["nat_or_coset_hypothesis_falsified"],
            summary={"lhs": str(lhs), "rhs": str(rhs), "measured_error": str(res), "upper_bound": None},
        )

    v = decide(
        "exact-identity",
        THEOREM_FQNS["e8_dyadic_split"],
        {
            "measured_error": res,
            "upper_bound": Fraction(0),
            "bound_available": q(1),
            "hypotheses_ok": q(1),
        },
        [
            ("nat and coset hypotheses hold", "hypotheses_ok", "==", 1),
            ("exact dyadic split residual is zero", "measured_error", "==", Fraction(0)),
        ],
    )
    return _seal_receipt(
        operation="e8_dyadic_split",
        proposition_id="ai.e8.bit_exact_dyadic_split",
        proposition_statement="Nested 2-plane dyadic E8 split reconstructs the exact fine coordinate with zero residual.",
        theorem_applicability=ta,
        verdict=v,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={
            "lhs": str(lhs),
            "rhs": str(rhs),
            "measured_error": str(res),
            "upper_bound": "0",
        },
    )


def certify_runtime_margin_guard_exact(
    score_comp: Sequence[Any],
    body_error_budget: Any,
    *,
    l_read: Any = 1,
    score_host: Sequence[Any] | None = None,
    assume_herr: bool = False,
) -> dict[str, Any]:
    """Exact rational verification of `runtime_observable_comp_margin_certifies_host` with Semantic C14 v2."""
    sc_q = [_exact_q(v) for v in score_comp]
    if len(sc_q) < 2:
        raise AlgebraicInferenceRefusal("invalid-scores", "score_comp must have >= 2 classes")
    w_c = max(range(len(sc_q)), key=lambda i: sc_q[i])
    rivals = [sc_q[w_c] - sc_q[j] for j in range(len(sc_q)) if j != w_c]
    m_comp = min(rivals)
    hm_ok = m_comp > Fraction(0)

    # Distinguish None / "unbounded" / Fraction(0) strictly!
    if body_error_budget is None or body_error_budget == "unbounded":
        kind_tag = None if body_error_budget is None else "unbounded"
        ta = _build_theorem_applicability(
            THEOREM_FQNS["runtime_margin_guard"],
            [
                {
                    "lean_binder": "hm",
                    "statement": "forall c != w, m_comp <= scoreComp w - scoreComp c (m_comp > 0)",
                    "executable_check": f"m_comp={m_comp} > 0",
                    "satisfied": hm_ok,
                    "provenance_class": "verified",
                    "evidence_ref": None,
                },
                {
                    "lean_binder": "herr",
                    "statement": "forall c, |scoreComp c - scoreHost c| <= delta",
                    "executable_check": f"body_error_budget={kind_tag!r} unavailable",
                    "satisfied": False,
                    "provenance_class": "unresolved",
                    "evidence_ref": None,
                },
                {
                    "lean_binder": "hguard",
                    "statement": "2 * delta < m_comp",
                    "executable_check": "cannot verify without finite delta",
                    "satisfied": False,
                    "provenance_class": "unresolved",
                    "evidence_ref": None,
                },
            ],
        )
        v = decide(
            "exact-identity",
            THEOREM_FQNS["runtime_margin_guard"],
            {"m_comp": m_comp, "bound_available": q(0)},
            [("finite error bound available", "bound_available", "==", 1)],
        )
        return _seal_receipt(
            operation="runtime_margin_guard",
            proposition_id="ai.fused.runtime_observable_margin_certifies_host",
            proposition_statement="Exact 2 * delta < m_comp and uniform score-error enclosure certify host top-1 winner.",
            theorem_applicability=ta,
            verdict=v,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=[f"body_error_budget={kind_tag!r} is not a finite numerical bound"],
            summary={
                "comp_winner": w_c,
                "m_comp": str(m_comp),
                "upper_bound": kind_tag,
                "analytical_bound_status": "unavailable_or_unbounded",
            },
        )

    l_q = _exact_q(l_read)
    eb_q = _exact_q(body_error_budget)
    delta_q = l_q * eb_q
    if delta_q < Fraction(0):
        raise AlgebraicInferenceRefusal("negative-delta-bound", f"delta={delta_q} < 0")
    hguard_ok = (Fraction(2) * delta_q) < m_comp

    if score_host is None:
        if assume_herr and hm_ok and hguard_ok:
            ta = _build_theorem_applicability(
                THEOREM_FQNS["runtime_margin_guard"],
                [
                    {
                        "lean_binder": "hm",
                        "statement": "forall c != w, m_comp <= scoreComp w - scoreComp c (m_comp > 0)",
                        "executable_check": f"m_comp={m_comp} > 0",
                        "satisfied": hm_ok,
                        "provenance_class": "verified",
                        "evidence_ref": None,
                    },
                    {
                        "lean_binder": "herr",
                        "statement": "forall c, |scoreComp c - scoreHost c| <= delta",
                        "executable_check": f"caller assumed |scoreComp - scoreHost| <= {delta_q}",
                        "satisfied": False,
                        "provenance_class": "assumed",
                        "evidence_ref": "caller_assumption:uniform_score_error_le_delta",
                    },
                    {
                        "lean_binder": "hguard",
                        "statement": "2 * delta < m_comp",
                        "executable_check": f"2*{delta_q} < {m_comp}",
                        "satisfied": hguard_ok,
                        "provenance_class": "verified",
                        "evidence_ref": None,
                    },
                ],
            )
            v = decide(
                "exact-identity",
                THEOREM_FQNS["runtime_margin_guard"],
                {
                    "m_comp": m_comp,
                    "upper_bound": delta_q,
                    "bound_available": q(1),
                    "herr_verified": q(0),
                    "guard_margin": m_comp - Fraction(2) * delta_q,
                },
                [
                    ("herr directly verified against score_host", "herr_verified", "==", 1),
                    ("2 * delta < m_comp", "guard_margin", ">", Fraction(0)),
                ],
            )
            return _seal_receipt(
                operation="runtime_margin_guard",
                proposition_id="ai.fused.runtime_observable_margin_certifies_host",
                proposition_statement="Exact 2 * delta < m_comp and uniform score-error enclosure certify host top-1 winner.",
                theorem_applicability=ta,
                verdict=v,
                certificate_status="conditional",
                exhaustive=False,
                conditional_holds=True,
                incompleteness_reasons=["assumed_hypothesis:herr"],
                summary={
                    "comp_winner": w_c,
                    "m_comp": str(m_comp),
                    "upper_bound": str(delta_q),
                    "analytical_bound_status": "conditional_herr_assumed",
                },
            )

        ta = _build_theorem_applicability(
            THEOREM_FQNS["runtime_margin_guard"],
            [
                {
                    "lean_binder": "hm",
                    "statement": "forall c != w, m_comp <= scoreComp w - scoreComp c (m_comp > 0)",
                    "executable_check": f"m_comp={m_comp} > 0",
                    "satisfied": hm_ok,
                    "provenance_class": "verified",
                    "evidence_ref": None,
                },
                {
                    "lean_binder": "herr",
                    "statement": "forall c, |scoreComp c - scoreHost c| <= delta",
                    "executable_check": "score_host omitted (herr unresolved)",
                    "satisfied": False,
                    "provenance_class": "unresolved",
                    "evidence_ref": None,
                },
                {
                    "lean_binder": "hguard",
                    "statement": "2 * delta < m_comp",
                    "executable_check": f"2*{delta_q} < {m_comp}",
                    "satisfied": hguard_ok,
                    "provenance_class": "verified",
                    "evidence_ref": None,
                },
            ],
        )
        v = decide(
            "exact-identity",
            THEOREM_FQNS["runtime_margin_guard"],
            {"m_comp": m_comp, "upper_bound": delta_q, "bound_available": q(1), "herr_verified": q(0), "guard_margin": m_comp - Fraction(2) * delta_q},
            [
                ("herr directly verified against score_host", "herr_verified", "==", 1),
                ("2 * delta < m_comp", "guard_margin", ">", Fraction(0)),
            ],
        )
        return _seal_receipt(
            operation="runtime_margin_guard",
            proposition_id="ai.fused.runtime_observable_margin_certifies_host",
            proposition_statement="Exact 2 * delta < m_comp and uniform score-error enclosure certify host top-1 winner.",
            theorem_applicability=ta,
            verdict=v,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=["score_host_not_provided_herr_unresolved"],
            summary={
                "comp_winner": w_c,
                "m_comp": str(m_comp),
                "upper_bound": str(delta_q),
                "analytical_bound_status": "herr_unresolved",
            },
        )

    sh_q = [_exact_q(v) for v in score_host]
    if len(sh_q) != len(sc_q):
        raise AlgebraicInferenceRefusal("score-length-mismatch", "score_host length differs from score_comp")
    measured_err = max(abs(a - b) for a, b in zip(sc_q, sh_q))
    herr_ok = measured_err <= delta_q
    w_h = max(range(len(sh_q)), key=lambda i: sh_q[i])
    strict_host_win = all(sh_q[j] < sh_q[w_c] for j in range(len(sh_q)) if j != w_c)

    ta = _build_theorem_applicability(
        THEOREM_FQNS["runtime_margin_guard"],
        [
            {
                "lean_binder": "hm",
                "statement": "forall c != w, m_comp <= scoreComp w - scoreComp c (m_comp > 0)",
                "executable_check": f"m_comp={m_comp} > 0",
                "satisfied": hm_ok,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
            {
                "lean_binder": "herr",
                "statement": "forall c, |scoreComp c - scoreHost c| <= delta",
                "executable_check": f"exact max |sc - sh|={measured_err} <= {delta_q}",
                "satisfied": herr_ok,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
            {
                "lean_binder": "hguard",
                "statement": "2 * delta < m_comp",
                "executable_check": f"2*{delta_q} < {m_comp}",
                "satisfied": hguard_ok,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
        ],
    )
    if not herr_ok:
        v = decide(
            "exact-identity",
            THEOREM_FQNS["runtime_margin_guard"],
            {"m_comp": m_comp, "measured_error": measured_err, "bound_available": q(0)},
            [("uniform score error bound encloses measured error", "bound_available", "==", 1)],
        )
        return _seal_receipt(
            operation="runtime_margin_guard",
            proposition_id="ai.fused.runtime_observable_margin_certifies_host",
            proposition_statement="Exact 2 * delta < m_comp and uniform score-error enclosure certify host top-1 winner.",
            theorem_applicability=ta,
            verdict=v,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=[f"measured_score_error={measured_err} exceeds declared delta={delta_q}"],
            summary={
                "comp_winner": w_c,
                "host_winner": w_h,
                "m_comp": str(m_comp),
                "measured_error": str(measured_err),
                "declared_delta": str(delta_q),
                "upper_bound": None,
                "analytical_bound_status": "herr_violated",
            },
        )

    v = decide(
        "exact-identity",
        THEOREM_FQNS["runtime_margin_guard"],
        {
            "m_comp": m_comp,
            "measured_error": measured_err,
            "upper_bound": delta_q,
            "bound_available": q(1),
            "guard_margin": m_comp - Fraction(2) * delta_q,
            "strict_host_winner_certified": q(1 if strict_host_win else 0),
        },
        [
            ("exact uniform error enclosed by delta", "measured_error", "<=", delta_q),
            ("strict compressed margin guard 2 * delta < m_comp", "guard_margin", ">", Fraction(0)),
            ("compressed winner strictly beats all host rivals", "strict_host_winner_certified", "==", 1),
        ],
    )
    if not (hm_ok and hguard_ok and strict_host_win):
        return _seal_receipt(
            operation="runtime_margin_guard",
            proposition_id="ai.fused.runtime_observable_margin_certifies_host",
            proposition_statement="Exact 2 * delta < m_comp and uniform score-error enclosure certify host top-1 winner.",
            theorem_applicability=ta,
            verdict=v,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=["margin_guard_or_strict_winner_unsatisfied"],
            summary={
                "comp_winner": w_c,
                "host_winner": w_h,
                "m_comp": str(m_comp),
                "measured_error": str(measured_err),
                "upper_bound": str(delta_q),
                "analytical_bound_status": "guard_not_cleared",
            },
        )
    return _seal_receipt(
        operation="runtime_margin_guard",
        proposition_id="ai.fused.runtime_observable_margin_certifies_host",
        proposition_statement="Exact 2 * delta < m_comp and uniform score-error enclosure certify host top-1 winner.",
        theorem_applicability=ta,
        verdict=v,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={
            "comp_winner": w_c,
            "host_winner": w_h,
            "m_comp": str(m_comp),
            "measured_error": str(measured_err),
            "upper_bound": str(delta_q),
            "analytical_bound_status": "certified_exact_enclosure",
        },
    )


def certify_rounded_chart_transport_margin_exact(
    s_real: Sequence[Any],
    s_float: Sequence[Any],
    m_hat: Sequence[Any],
    tau: Sequence[Any],
    eta_x: Sequence[Any],
    winner: int,
) -> dict[str, Any]:
    """Exact rational verification of `F5a` (`rounded_chart_transport_margin_certifies_both_real_and_float_host`)."""
    sr = [_exact_q(v) for v in s_real]
    sf = [_exact_q(v) for v in s_float]
    mh = [_exact_q(v) for v in m_hat]
    tq = [_exact_q(v) for v in tau]
    eq = [_exact_q(v) for v in eta_x]
    n = len(sr)
    if n < 2 or not (len(sf) == len(mh) == len(tq) == len(eq) == n):
        raise AlgebraicInferenceRefusal("length-mismatch", "All score/error vectors must have equal length >= 2")
    w = int(winner)
    if w < 0 or w >= n:
        raise AlgebraicInferenceRefusal("invalid-winner", f"winner={w} out of range [0, {n})")

    rivals = [c for c in range(n) if c != w]
    h_trans_ok = all(abs(mh[c] - (sr[w] - sr[c])) <= tq[c] for c in rivals)
    h_host_ok = all(abs(sf[c] - sr[c]) <= eq[c] for c in range(n))
    lower_bounds = [mh[c] - (tq[c] + eq[w] + eq[c]) for c in rivals]
    min_lb = min(lower_bounds)
    h_lower_ok = min_lb > Fraction(0)
    real_strict = all(sr[c] < sr[w] for c in rivals)
    float_strict = all(sf[c] < sf[w] for c in rivals)

    ta = _build_theorem_applicability(
        THEOREM_FQNS["rounded_chart_transport_margin"],
        [
            {
                "lean_binder": "hTrans",
                "statement": "hTrans : forall c != w, |mHat c - (sReal w - sReal c)| <= tau c",
                "executable_check": f"exact rational transport enclosure across {len(rivals)} rivals",
                "satisfied": h_trans_ok,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
            {
                "lean_binder": "hHost",
                "statement": "hHost : forall c, |sFloat c - sReal c| <= etaX c",
                "executable_check": f"exact rational float-host enclosure across {n} classes",
                "satisfied": h_host_ok,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
            {
                "lean_binder": "hLower",
                "statement": "hLower : forall c != w, 0 < mHat c - (tau c + etaX w + etaX c)",
                "executable_check": f"min_certified_lower_bound={min_lb} > 0",
                "satisfied": h_lower_ok,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
        ],
    )
    all_ok = h_trans_ok and h_host_ok and h_lower_ok and real_strict and float_strict
    v = decide(
        "exact-identity",
        THEOREM_FQNS["rounded_chart_transport_margin"],
        {
            "min_certified_margin_lb": min_lb,
            "all_hyps_ok": q(1 if (h_trans_ok and h_host_ok and h_lower_ok) else 0),
            "both_real_and_float_strict": q(1 if (real_strict and float_strict) else 0),
        },
        [
            ("transport, host-rounding, and positive lower-bound hypotheses hold", "all_hyps_ok", "==", 1),
            ("certified margin lower bound strictly positive", "min_certified_margin_lb", ">", Fraction(0)),
            ("both exact real and float64 host winners strictly certified", "both_real_and_float_strict", "==", 1),
        ],
    )
    if not all_ok:
        return _seal_receipt(
            operation="rounded_chart_transport_margin",
            proposition_id="ai.fused.rounded_chart_transport_margin_certifies_both_real_and_float_host",
            proposition_statement="Positive rounding-safe transported margin certifies both exact real and IEEE-754 float64 host winners.",
            theorem_applicability=ta,
            verdict=v,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=["rounding_transport_margin_hypotheses_falsified"],
            summary={"winner": w, "min_certified_margin_lb": str(min_lb), "real_strict": real_strict, "float_strict": float_strict},
        )
    return _seal_receipt(
        operation="rounded_chart_transport_margin",
        proposition_id="ai.fused.rounded_chart_transport_margin_certifies_both_real_and_float_host",
        proposition_statement="Positive rounding-safe transported margin certifies both exact real and IEEE-754 float64 host winners.",
        theorem_applicability=ta,
        verdict=v,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={"winner": w, "min_certified_margin_lb": str(min_lb), "real_strict": real_strict, "float_strict": float_strict},
    )


def evaluate_multilayer_error_recurrence_exact(
    layer_lipschitz: Sequence[Any],
    layer_local_errors: Sequence[Any],
) -> dict[str, Any]:
    """Tier-1 symbolic recurrence evaluation (`F5b` `layerErrorBudget_nonneg`): computes `layerErrorBudget >= 0` only."""
    if len(layer_lipschitz) != len(layer_local_errors):
        raise AlgebraicInferenceRefusal("length-mismatch", "layer_lipschitz and layer_local_errors lengths differ")
    Ls = [_exact_q(v) for v in layer_lipschitz]
    Es = [_exact_q(v) for v in layer_local_errors]
    hL_nn = all(v >= Fraction(0) for v in Ls)
    heps_nn = all(v >= Fraction(0) for v in Es)
    budget = Fraction(0)
    traj = [str(budget)]
    for L_k, eps_k in zip(Ls, Es):
        budget = L_k * budget + eps_k
        traj.append(str(budget))
    ta = _build_theorem_applicability(
        THEOREM_FQNS["layer_error_budget_nonneg"],
        [
            {
                "lean_binder": "hL_nn",
                "statement": "forall k, 0 <= L k",
                "executable_check": f"all {len(Ls)} layer Lipschitz factors >= 0",
                "satisfied": hL_nn,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
            {
                "lean_binder": "heps_nn",
                "statement": "forall k, 0 <= eps k",
                "executable_check": f"all {len(Es)} local layer error bounds >= 0",
                "satisfied": heps_nn,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
        ],
    )
    if not (hL_nn and heps_nn):
        v = decide(
            "exact-identity",
            THEOREM_FQNS["layer_error_budget_nonneg"],
            {"nonneg_hyps_ok": q(0), "computed_budget": budget},
            [("all L_k >= 0 and eps_k >= 0", "nonneg_hyps_ok", "==", 1)],
        )
        return _seal_receipt(
            operation="layer_error_budget_nonneg",
            proposition_id="ai.fused.layer_error_budget_nonneg",
            proposition_statement="Symbolic recurrence layerErrorBudget(L, eps, k) is nonnegative whenever L_k >= 0 and eps_k >= 0.",
            theorem_applicability=ta,
            verdict=v,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=["negative_lipschitz_or_local_error_factor"],
            summary={
                "certification_tier": "symbolic_budget_only",
                "computed_budget": str(budget),
                "measured_error": None,
                "trajectory": traj,
            },
        )
    v = decide(
        "exact-identity",
        THEOREM_FQNS["layer_error_budget_nonneg"],
        {"nonneg_hyps_ok": q(1), "computed_budget": budget, "layers": q(len(Ls))},
        [
            ("all L_k >= 0 and eps_k >= 0", "nonneg_hyps_ok", "==", 1),
            ("symbolic recurrence budget is nonnegative", "computed_budget", ">=", Fraction(0)),
        ],
    )
    return _seal_receipt(
        operation="layer_error_budget_nonneg",
        proposition_id="ai.fused.layer_error_budget_nonneg",
        proposition_statement="Symbolic recurrence layerErrorBudget(L, eps, k) is nonnegative whenever L_k >= 0 and eps_k >= 0.",
        theorem_applicability=ta,
        verdict=v,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={
            "certification_tier": "symbolic_budget_only",
            "computed_budget": str(budget),
            "measured_error": None,
            "trajectory": traj,
        },
    )


def certify_measured_final_error_enclosure_exact(
    layer_lipschitz: Sequence[Any],
    layer_local_errors: Sequence[Any],
    measured_final_error: Any,
    *,
    assume_layer_hypotheses: bool = False,
) -> dict[str, Any]:
    """Tier-2 measured final-error enclosure: requires explicit `measured_final_error` (never defaults to 0)."""
    if measured_final_error is None:
        raise AlgebraicInferenceRefusal(
            "missing-measured-final-error",
            "Tier-2 enclosure requires explicit non-None measured_final_error",
        )
    return certify_multilayer_error_budget_exact(
        layer_lipschitz,
        layer_local_errors,
        measured_final_error=measured_final_error,
        layer_trajectory_witness=None,
        assume_layer_hypotheses=assume_layer_hypotheses,
    )


def certify_multilayer_error_budget_exact(
    layer_lipschitz: Sequence[Any],
    layer_local_errors: Sequence[Any],
    *,
    measured_final_error: Any = None,
    layer_trajectory_witness: Mapping[str, Any] | None = None,
    assume_layer_hypotheses: bool = False,
) -> dict[str, Any]:
    """3-Tier Exact Rational Multi-Layer Error Certification (Semantic C14 v2, zero silent default=0!).

    - Tier 3 (`layer_trajectory_witness` provided): directly verifies `htri`, `hL_nn`, `hdist0`,
      `hlip_traj`, and `hloc_traj` at every step `k` over `Q^d` under exact `l_inf` distance against
      `multilayer_trajectory_local_error_recursion` (`holds=True`, `exact` iff all 5 hold!).
    - Without `layer_trajectory_witness`: `hlip` & `hloc` are `"unresolved"` (`holds=False`,
      `bounded_incomplete`, `measured_error=None` when omitted), or `"assumed"` when
      `assume_layer_hypotheses=True` (`certificate_status="conditional"`, `holds=False`,
      `conditional_holds=True`).
    """
    if len(layer_lipschitz) != len(layer_local_errors):
        raise AlgebraicInferenceRefusal("length-mismatch", "layer_lipschitz and layer_local_errors lengths differ")
    Ls = [_exact_q(v) for v in layer_lipschitz]
    Es = [_exact_q(v) for v in layer_local_errors]
    K = len(Ls)
    hL_nn = all(v >= Fraction(0) for v in Ls)
    hE_nn = all(v >= Fraction(0) for v in Es)
    budget = Fraction(0)
    traj_budgets = [budget]
    for L_k, eps_k in zip(Ls, Es):
        budget = L_k * budget + eps_k
        traj_budgets.append(budget)
    traj_str = [str(b) for b in traj_budgets]

    # --- Tier 3: Concrete step-by-step rational trajectory witness ---
    if layer_trajectory_witness is not None:
        if not isinstance(layer_trajectory_witness, Mapping):
            raise AlgebraicInferenceRefusal("invalid-trajectory-witness", "layer_trajectory_witness must be a mapping")
        for req_k in ("host_traj", "comp_traj", "host_on_comp_traj"):
            if req_k not in layer_trajectory_witness:
                raise AlgebraicInferenceRefusal("invalid-trajectory-witness", f"Missing key {req_k}")
        host_raw = layer_trajectory_witness["host_traj"]
        comp_raw = layer_trajectory_witness["comp_traj"]
        hoc_raw = layer_trajectory_witness["host_on_comp_traj"]
        if len(host_raw) != K + 1 or len(comp_raw) != K + 1 or len(hoc_raw) != K:
            raise AlgebraicInferenceRefusal(
                "invalid-trajectory-length",
                f"Expected host/comp len={K + 1} and host_on_comp len={K}",
            )
        host_t = [_exact_q_vec(v) for v in host_raw]
        comp_t = [_exact_q_vec(v) for v in comp_raw]
        hoc_t = [_exact_q_vec(v) for v in hoc_raw]
        dim = len(host_t[0])
        if any(len(v) != dim for v in host_t + comp_t + hoc_t):
            raise AlgebraicInferenceRefusal("trajectory-dim-mismatch", "All trajectory states must share equal dimension")

        d0 = _linf_dist_q(comp_t[0], host_t[0])
        hdist0_ok = d0 == Fraction(0)
        htri_ok = True
        hlip_ok = True
        hloc_ok = True
        lip_failures: list[str] = []
        loc_failures: list[str] = []
        for k in range(K):
            dk = _linf_dist_q(comp_t[k], host_t[k])
            dk1 = _linf_dist_q(comp_t[k + 1], host_t[k + 1])
            d_loc = _linf_dist_q(comp_t[k + 1], hoc_t[k])
            d_lip = _linf_dist_q(hoc_t[k], host_t[k + 1])
            if dk1 > d_loc + d_lip:
                htri_ok = False
            if d_lip > Ls[k] * dk:
                hlip_ok = False
                lip_failures.append(f"k={k}: {d_lip} > {Ls[k]}*{dk}")
            if d_loc > Es[k]:
                hloc_ok = False
                loc_failures.append(f"k={k}: {d_loc} > {Es[k]}")

        final_dist = _linf_dist_q(comp_t[K], host_t[K])
        if measured_final_error is not None:
            me_arg = _exact_q(measured_final_error)
            if me_arg != final_dist:
                raise AlgebraicInferenceRefusal(
                    "measured-error-witness-mismatch",
                    f"measured_final_error={me_arg} disagrees with trajectory witness final distance={final_dist}",
                )

        fqn_traj = THEOREM_FQNS["multilayer_trajectory_recursion"]
        ta = _build_theorem_applicability(
            fqn_traj,
            [
                {
                    "lean_binder": "htri",
                    "statement": "forall a b c, dist a c <= dist a b + dist b c (l_inf on Q^d)",
                    "executable_check": f"exact l_inf triangle inequality checked across {K} layers",
                    "satisfied": htri_ok,
                    "provenance_class": "verified",
                    "evidence_ref": None,
                },
                {
                    "lean_binder": "hL_nn",
                    "statement": "forall k, 0 <= L k",
                    "executable_check": f"all {K} L_k >= 0",
                    "satisfied": hL_nn,
                    "provenance_class": "verified",
                    "evidence_ref": None,
                },
                {
                    "lean_binder": "hdist0",
                    "statement": "dist (compTraj 0) (hostTraj 0) = 0",
                    "executable_check": f"exact dist(comp[0], host[0])={d0} == 0",
                    "satisfied": hdist0_ok,
                    "provenance_class": "verified",
                    "evidence_ref": None,
                },
                {
                    "lean_binder": "hlip_traj",
                    "statement": "forall k, dist (F k (compTraj k)) (F k (hostTraj k)) <= L k * dist (compTraj k) (hostTraj k)",
                    "executable_check": "all layers passed" if hlip_ok else "; ".join(lip_failures),
                    "satisfied": hlip_ok,
                    "provenance_class": "verified",
                    "evidence_ref": None,
                },
                {
                    "lean_binder": "hloc_traj",
                    "statement": "forall k, dist (G k (compTraj k)) (F k (compTraj k)) <= eps k",
                    "executable_check": "all layers passed" if hloc_ok else "; ".join(loc_failures),
                    "satisfied": hloc_ok,
                    "provenance_class": "verified",
                    "evidence_ref": None,
                },
            ],
        )
        all_ok = htri_ok and hL_nn and hdist0_ok and hlip_ok and hloc_ok and (Fraction(0) <= final_dist <= budget)
        if not all_ok:
            reasons = []
            if not hL_nn:
                reasons.append("falsified_hypothesis:hL_nn")
            if not hdist0_ok:
                reasons.append("falsified_hypothesis:hdist0")
            if not hlip_ok:
                reasons.append("falsified_hypothesis:hlip_traj")
            if not hloc_ok:
                reasons.append("falsified_hypothesis:hloc_traj")
            if not htri_ok:
                reasons.append("falsified_hypothesis:htri")
            if final_dist > budget:
                reasons.append(f"final_dist={final_dist} > budget={budget}")
            v = decide(
                "exact-identity",
                fqn_traj,
                {"measured_error": final_dist, "bound_available": q(0), "trajectory_hyps_ok": q(0)},
                [
                    ("all trajectory-local hypotheses hold", "trajectory_hyps_ok", "==", 1),
                    ("compositional budget sound and available", "bound_available", "==", 1),
                ],
            )
            return _seal_receipt(
                operation="multilayer_error_budget",
                proposition_id="ai.fused.multilayer_trajectory_local_error_recursion",
                proposition_statement="Exact stepwise l_inf trajectory witness certifies dist(compTraj k, hostTraj k) <= layerErrorBudget(L, eps, k).",
                theorem_applicability=ta,
                verdict=v,
                certificate_status="bounded_incomplete",
                exhaustive=False,
                conditional_holds=False,
                incompleteness_reasons=reasons,
                summary={
                    "certification_tier": "trajectory_witness_refuted",
                    "measured_error": str(final_dist),
                    "computed_budget": str(budget),
                    "upper_bound": None,
                    "trajectory": traj_str,
                },
            )

        v = decide(
            "exact-identity",
            fqn_traj,
            {"measured_error": final_dist, "upper_bound": budget, "bound_available": q(1), "layers": q(K)},
            [("verified trajectory depth-k error <= recursive budget", "measured_error", "<=", budget)],
        )
        return _seal_receipt(
            operation="multilayer_error_budget",
            proposition_id="ai.fused.multilayer_trajectory_local_error_recursion",
            proposition_statement="Exact stepwise l_inf trajectory witness certifies dist(compTraj k, hostTraj k) <= layerErrorBudget(L, eps, k).",
            theorem_applicability=ta,
            verdict=v,
            certificate_status="exact",
            exhaustive=True,
            conditional_holds=False,
            summary={
                "certification_tier": "trajectory_witness_verified",
                "measured_error": str(final_dist),
                "computed_budget": str(budget),
                "upper_bound": str(budget),
                "trajectory": traj_str,
            },
        )

    # --- Tier 1 / Tier 2 (NO layer_trajectory_witness supplied) ---
    tier_tag = "symbolic_budget_only" if measured_final_error is None else "measured_final_enclosure_only"
    me_q = None if measured_final_error is None else _exact_q(measured_final_error)
    enclosure_ok = True if me_q is None else ((Fraction(0) <= me_q) and (me_q <= budget))
    fqn_depth = THEOREM_FQNS["multilayer_error_budget"]

    # If a verified precondition is directly falsified (negative L_k, negative eps_k, or measured_error > budget) -> refuted!
    if (not hL_nn) or (not hE_nn) or (not enclosure_ok):
        hyps_ref = [
            {
                "lean_binder": "htri",
                "statement": "forall a b c, dist a c <= dist a b + dist b c",
                "executable_check": "no trajectory metric supplied",
                "satisfied": False,
                "provenance_class": "unresolved",
                "evidence_ref": None,
            },
            {
                "lean_binder": "hL_nn",
                "statement": "forall k, 0 <= L k",
                "executable_check": f"all {K} L_k >= 0",
                "satisfied": hL_nn,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
            {
                "lean_binder": "hdist0",
                "statement": "dist x0 x0 = 0",
                "executable_check": "no initial state witness supplied",
                "satisfied": False,
                "provenance_class": "unresolved",
                "evidence_ref": None,
            },
            {
                "lean_binder": "hlip",
                "statement": "forall k u v, dist (F k u) (F k v) <= L k * dist u v",
                "executable_check": "no per-layer Lipschitz witness supplied",
                "satisfied": False,
                "provenance_class": "unresolved",
                "evidence_ref": None,
            },
            {
                "lean_binder": "hloc",
                "statement": "forall k u, dist (G k u) (F k u) <= eps k",
                "executable_check": (
                    f"falsified: eps_k >= 0 is {hE_nn}, measured_error={me_q} <= budget={budget} is {enclosure_ok}"
                ),
                "satisfied": False,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
        ]
        ta = _build_theorem_applicability(fqn_depth, hyps_ref)
        em_ref: dict[str, Any] = {"bound_available": q(0), "preconditions_ok": q(0)}
        if me_q is not None:
            em_ref["measured_error"] = me_q
        v = decide(
            "exact-identity",
            fqn_depth,
            em_ref,
            [("compositional budget preconditions and enclosure hold", "bound_available", "==", 1)],
        )
        return _seal_receipt(
            operation="multilayer_error_budget",
            proposition_id="ai.fused.multilayer_depth_error_recursion",
            proposition_statement="Recursive Lipschitz + local error budget encloses depth-k trajectory error when stepwise hypotheses hold.",
            theorem_applicability=ta,
            verdict=v,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=["verified_precondition_or_final_enclosure_falsified"],
            summary={
                "certification_tier": tier_tag,
                "measured_error": None if me_q is None else str(me_q),
                "computed_budget": str(budget),
                "upper_bound": None,
                "trajectory": traj_str,
            },
        )

    if assume_layer_hypotheses:
        hyps_cond = [
            {
                "lean_binder": "htri",
                "statement": "forall a b c, dist a c <= dist a b + dist b c",
                "executable_check": "caller assumed metric triangle inequality",
                "satisfied": False,
                "provenance_class": "assumed",
                "evidence_ref": "caller_assumption:metric_triangle_inequality",
            },
            {
                "lean_binder": "hL_nn",
                "statement": "forall k, 0 <= L k",
                "executable_check": f"all {K} L_k >= 0",
                "satisfied": True,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
            {
                "lean_binder": "hdist0",
                "statement": "dist x0 x0 = 0",
                "executable_check": "caller assumed identical initial state x0",
                "satisfied": False,
                "provenance_class": "assumed",
                "evidence_ref": "caller_assumption:identical_initial_state",
            },
            {
                "lean_binder": "hlip",
                "statement": "forall k u v, dist (F k u) (F k v) <= L k * dist u v",
                "executable_check": "caller assumed per-layer host Lipschitz bounds L_k",
                "satisfied": False,
                "provenance_class": "assumed",
                "evidence_ref": "caller_assumption:layer_lipschitz_bounds",
            },
            {
                "lean_binder": "hloc",
                "statement": "forall k u, dist (G k u) (F k u) <= eps k",
                "executable_check": "caller assumed per-layer local approximation bounds eps_k",
                "satisfied": False,
                "provenance_class": "assumed",
                "evidence_ref": "caller_assumption:layer_local_error_bounds",
            },
        ]
        ta = _build_theorem_applicability(fqn_depth, hyps_cond)
        em_cond: dict[str, Any] = {
            "upper_bound": budget,
            "bound_available": q(1),
            "all_layer_hypotheses_verified": q(0),
            "layers": q(K),
        }
        preds_cond: list[tuple[str, str, str, Any]] = [
            ("all stepwise layer hypotheses directly verified (not merely assumed)", "all_layer_hypotheses_verified", "==", 1),
            ("symbolic recurrence budget is nonnegative", "upper_bound", ">=", Fraction(0)),
        ]
        if me_q is not None:
            em_cond["measured_error"] = me_q
            preds_cond.append(("measured final error <= recursive budget", "measured_error", "<=", budget))
        v = decide("exact-identity", fqn_depth, em_cond, preds_cond)
        return _seal_receipt(
            operation="multilayer_error_budget",
            proposition_id="ai.fused.multilayer_depth_error_recursion",
            proposition_statement="Recursive Lipschitz + local error budget encloses depth-k trajectory error conditionally on caller-assumed layer hypotheses.",
            theorem_applicability=ta,
            verdict=v,
            certificate_status="conditional",
            exhaustive=False,
            conditional_holds=True,
            incompleteness_reasons=[
                "assumed_hypothesis:htri",
                "assumed_hypothesis:hdist0",
                "assumed_hypothesis:hlip",
                "assumed_hypothesis:hloc",
            ],
            summary={
                "certification_tier": tier_tag,
                "measured_error": None if me_q is None else str(me_q),
                "computed_budget": str(budget),
                "upper_bound": str(budget),
                "trajectory": traj_str,
            },
        )

    # Default without layer_trajectory_witness and without assume_layer_hypotheses -> unresolved, bounded_incomplete!
    hyps_unres = [
        {
            "lean_binder": "htri",
            "statement": "forall a b c, dist a c <= dist a b + dist b c",
            "executable_check": "no trajectory metric supplied (unresolved)",
            "satisfied": False,
            "provenance_class": "unresolved",
            "evidence_ref": None,
        },
        {
            "lean_binder": "hL_nn",
            "statement": "forall k, 0 <= L k",
            "executable_check": f"all {K} L_k >= 0",
            "satisfied": True,
            "provenance_class": "verified",
            "evidence_ref": None,
        },
        {
            "lean_binder": "hdist0",
            "statement": "dist x0 x0 = 0",
            "executable_check": "no trajectory witness supplied (unresolved)",
            "satisfied": False,
            "provenance_class": "unresolved",
            "evidence_ref": None,
        },
        {
            "lean_binder": "hlip",
            "statement": "forall k u v, dist (F k u) (F k v) <= L k * dist u v",
            "executable_check": "no layer_trajectory_witness supplied (hlip unresolved)",
            "satisfied": False,
            "provenance_class": "unresolved",
            "evidence_ref": None,
        },
        {
            "lean_binder": "hloc",
            "statement": "forall k u, dist (G k u) (F k u) <= eps k",
            "executable_check": "no layer_trajectory_witness supplied (hloc unresolved)",
            "satisfied": False,
            "provenance_class": "unresolved",
            "evidence_ref": None,
        },
    ]
    ta = _build_theorem_applicability(fqn_depth, hyps_unres)
    em_u: dict[str, Any] = {"bound_available": q(0), "layer_witness_verified": q(0), "layers": q(K)}
    if me_q is not None:
        em_u["measured_error"] = me_q
    v = decide(
        "exact-identity",
        fqn_depth,
        em_u,
        [
            ("layer trajectory witness verified for hlip and hloc", "layer_witness_verified", "==", 1),
            ("certified trajectory error upper bound available", "bound_available", "==", 1),
        ],
    )
    return _seal_receipt(
        operation="multilayer_error_budget",
        proposition_id="ai.fused.multilayer_depth_error_recursion",
        proposition_statement="Recursive Lipschitz + local error budget encloses depth-k trajectory error when stepwise hypotheses are verified.",
        theorem_applicability=ta,
        verdict=v,
        certificate_status="bounded_incomplete",
        exhaustive=False,
        conditional_holds=False,
        incompleteness_reasons=[
            "unresolved_hypothesis:htri",
            "unresolved_hypothesis:hdist0",
            "unresolved_hypothesis:hlip",
            "unresolved_hypothesis:hloc",
        ],
        summary={
            "certification_tier": tier_tag,
            "measured_error": None if me_q is None else str(me_q),
            "computed_budget": str(budget),
            "upper_bound": None,
            "trajectory": traj_str,
        },
    )


def certify_multichart_contraction_exact(H: Any, R: Any, alpha: Any, margin: Any) -> dict[str, Any]:
    """Exact rational verification of `multichart_quadratic_radius_contraction`."""
    Hq, Rq, aq, mq = _exact_q(H), _exact_q(R), _exact_q(alpha), _exact_q(margin)
    hH = Hq > Fraction(0)
    hR = Rq > Fraction(0)
    halpha = aq > Fraction(1)
    single_err = Hq * Rq * Rq
    multi_err = Hq * (Rq / aq) * (Rq / aq) if aq != 0 else Fraction(0)
    hfail = mq <= single_err
    hpass = (aq > Fraction(0)) and (multi_err < mq)
    ta = _build_theorem_applicability(
        THEOREM_FQNS["multichart_contraction"],
        [
            {"lean_binder": "hH", "statement": "0 < H", "executable_check": f"{Hq} > 0", "satisfied": hH, "provenance_class": "verified", "evidence_ref": None},
            {"lean_binder": "hR", "statement": "0 < R", "executable_check": f"{Rq} > 0", "satisfied": hR, "provenance_class": "verified", "evidence_ref": None},
            {"lean_binder": "halpha", "statement": "1 < alpha", "executable_check": f"{aq} > 1", "satisfied": halpha, "provenance_class": "verified", "evidence_ref": None},
            {"lean_binder": "_hfail", "statement": "m <= H * R^2", "executable_check": f"{mq} <= {single_err}", "satisfied": hfail, "provenance_class": "verified", "evidence_ref": None},
            {"lean_binder": "hpass", "statement": "H * (R / alpha)^2 < m", "executable_check": f"{multi_err} < {mq}", "satisfied": hpass, "provenance_class": "verified", "evidence_ref": None},
        ],
    )
    all_sat = ta["all_hypotheses_satisfied"]
    v = decide(
        "exact-identity",
        THEOREM_FQNS["multichart_contraction"],
        {
            "single_chart_err": single_err,
            "multi_chart_err": multi_err,
            "margin": mq,
            "all_hyps": q(1 if all_sat else 0),
        },
        [
            ("all Lean contraction hypotheses hold", "all_hyps", "==", 1),
            ("multi-chart error strictly below margin", "multi_chart_err", "<", mq),
            ("multi-chart error strictly below single-chart error", "multi_chart_err", "<", single_err),
        ],
    )
    if not all_sat:
        return _seal_receipt(
            operation="multichart_contraction",
            proposition_id="ai.multichart.quadratic_radius_contraction",
            proposition_statement="Subdividing radius R by alpha > 1 strictly contracts H*(R/alpha)^2 < min(H*R^2, m).",
            theorem_applicability=ta,
            verdict=v,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=[f"falsified_hypothesis:{b}" for b in ta["falsified_hypotheses"]],
            summary={"single_chart_err": str(single_err), "multi_chart_err": str(multi_err), "margin": str(mq)},
        )
    return _seal_receipt(
        operation="multichart_contraction",
        proposition_id="ai.multichart.quadratic_radius_contraction",
        proposition_statement="Subdividing radius R by alpha > 1 strictly contracts H*(R/alpha)^2 < min(H*R^2, m).",
        theorem_applicability=ta,
        verdict=v,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={
            "single_chart_err": str(single_err),
            "multi_chart_err": str(multi_err),
            "margin": str(mq),
        },
    )


def certify_edit_hodge_curl_exact(
    P_ab: Any,
    P_ba: Any,
    *,
    quotient_witness: Mapping[Any, tuple[Any, Any]] | None = None,
) -> dict[str, Any]:
    """Exact rational verification of `nonzero_edit_commutator_rules_out_commuting_quotient` & Hodge `L^2` floor."""
    pab, pba = _exact_q(P_ab), _exact_q(P_ba)
    comm = pab - pba
    hcomm_ne = comm != Fraction(0)
    floor = (comm * comm) / Fraction(4)

    # Verify hfactor : exists Pq, forall x, P x = Pq (q x) on the concrete finite quotient witness
    if quotient_witness is None:
        witness_items: list[tuple[Any, Fraction]] = [(pab, pab), (pba, pba)]
        hfactor_ok = True
        hfactor_chk = "canonical 2-state quotient q(s)=P(s), Pq=id verified on {s_ab, s_ba}"
    else:
        seen_q: dict[Any, Fraction] = {}
        hfactor_ok = len(quotient_witness) >= 2
        for _state, (qv, pv) in quotient_witness.items():
            pq = _exact_q(pv)
            if qv in seen_q and seen_q[qv] != pq:
                hfactor_ok = False
            else:
                seen_q[qv] = pq
        hfactor_chk = f"verified P factors through q on {len(quotient_witness)} states: {hfactor_ok}"

    ta = _build_theorem_applicability(
        THEOREM_FQNS["edit_hodge_curl"],
        [
            {
                "lean_binder": "hfactor",
                "statement": "exists Pq : Q -> R, forall x, P x = Pq (q x)",
                "executable_check": hfactor_chk,
                "satisfied": hfactor_ok,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
            {
                "lean_binder": "hcomm_ne",
                "statement": "P (Eb (Ea s)) != P (Ea (Eb s))",
                "executable_check": f"{pab} != {pba} (comm={comm})",
                "satisfied": hcomm_ne,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
        ],
    )
    v = decide(
        "exact-identity",
        THEOREM_FQNS["edit_hodge_curl"],
        {"commutator": comm, "hodge_l2_floor": floor, "hfactor_ok": q(1 if hfactor_ok else 0)},
        [
            ("observable factors through quotient q", "hfactor_ok", "==", 1),
            ("irreducible Hodge L2 floor strictly positive", "hodge_l2_floor", ">", Fraction(0)),
        ],
    )
    if not (hfactor_ok and hcomm_ne):
        return _seal_receipt(
            operation="edit_hodge_curl",
            proposition_id="ai.multiturn.nonabelian_quotient_and_hodge_floor",
            proposition_statement="Nonzero edit commutator rules out commuting quotients with exact Hodge L^2 floor comm^2/4 > 0.",
            theorem_applicability=ta,
            verdict=v,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=[f"falsified_hypothesis:{b}" for b in ta["falsified_hypotheses"]],
            summary={"commutator": str(comm), "hodge_l2_floor": str(floor)},
        )
    return _seal_receipt(
        operation="edit_hodge_curl",
        proposition_id="ai.multiturn.nonabelian_quotient_and_hodge_floor",
        proposition_statement="Nonzero edit commutator rules out commuting quotients with exact Hodge L^2 floor comm^2/4 > 0.",
        theorem_applicability=ta,
        verdict=v,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={"commutator": str(comm), "hodge_l2_floor": str(floor)},
    )


def certify_self_growing_atlas_stream_exact(
    A: np.ndarray,
    b: np.ndarray,
    queries: Sequence[tuple[np.ndarray, float]],
    *,
    source_id: str = "fused-atlas",
) -> dict[str, Any]:
    """Run resumable online geometric chart atlas and certify `runChartCoverageStream_outputs_eq_host` (`W2d`)."""
    res = compile_fused_chart_atlas_resumable(A, b, queries, source_id=source_id)
    hits = int(res["hits"])
    spawns = int(res["spawns"])
    final_charts = int(res["final_charts"])
    silent_errors = int(res["silent_errors"])
    min_lb = res.get("min_certified_hit_margin_lb")
    zero_silent = silent_errors == 0
    spawns_match = spawns == final_charts

    if hits > 0:
        margin_lb_ok = (min_lb is not None) and math.isfinite(float(min_lb)) and (float(min_lb) > 0.0)
        hspawn_entry: dict[str, Any] = {
            "lean_binder": "hSpawnSound",
            "statement": "forall q x, covers (spawn q) x = true -> chartWinner (spawn q) = host x",
            "executable_check": (
                f"inherited F5a rounding-sound margin certification: hits={hits}, "
                f"min_certified_hit_margin_lb={min_lb}, silent_errors={silent_errors}"
            ),
            "satisfied": bool(zero_silent and margin_lb_ok),
            "provenance_class": "inherited",
            "evidence_ref": THEOREM_FQNS["rounded_chart_transport_margin"],
        }
    else:
        hspawn_entry = {
            "lean_binder": "hSpawnSound",
            "statement": "forall q x, covers (spawn q) x = true -> chartWinner (spawn q) = host x",
            "executable_check": f"vacuous on stream with hits=0 (all {spawns} queries escalated to host; silent_errors={silent_errors})",
            "satisfied": bool(zero_silent),
            "provenance_class": "verified",
            "evidence_ref": None,
        }

    ta = _build_theorem_applicability(
        THEOREM_FQNS["self_growing_stream"],
        [
            {
                "lean_binder": "hInitSound",
                "statement": "forall c in charts_0, forall x, covers c x = true -> chartWinner c = host x",
                "executable_check": "initial chart roster charts_0 = [] (vacuously sound)",
                "satisfied": True,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
            hspawn_entry,
        ],
    )
    all_sat = ta["all_hypotheses_satisfied"]
    v = decide(
        "exact-identity",
        THEOREM_FQNS["self_growing_stream"],
        {
            "spawns": q(spawns),
            "final_charts": q(final_charts),
            "silent_errors": q(silent_errors),
            "spawns_minus_chart_gain": q(spawns - final_charts),
            "spawn_sound_certified": q(1 if all_sat else 0),
        },
        [
            ("initial and spawned charts certified sound", "spawn_sound_certified", "==", 1),
            ("spawns equal final chart count gain", "spawns_minus_chart_gain", "==", 0),
            ("zero silent errors", "silent_errors", "==", 0),
        ],
    )
    summ = {
        "n_queries": res["n_queries"],
        "hits": hits,
        "spawns": spawns,
        "final_charts": final_charts,
        "silent_errors": silent_errors,
        "spawns_eq_final_charts": spawns_match,
        "min_certified_hit_margin_lb": min_lb,
        "result_sha256": res["result_sha256"],
    }
    if not (all_sat and zero_silent and spawns_match):
        return _seal_receipt(
            operation="self_growing_atlas_stream",
            proposition_id="ai.self_growing.chart_coverage_outputs_eq_host",
            proposition_statement="Online geometric OUT_OF_ATLAS chart coverage reproduces host identically with zero silent errors.",
            theorem_applicability=ta,
            verdict=v,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=["spawn_soundness_or_zero_silent_error_falsified"],
            summary=summ,
        )
    return _seal_receipt(
        operation="self_growing_atlas_stream",
        proposition_id="ai.self_growing.chart_coverage_outputs_eq_host",
        proposition_statement="Online geometric OUT_OF_ATLAS chart coverage reproduces host identically with zero silent errors.",
        theorem_applicability=ta,
        verdict=v,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary=summ,
    )


def certify_self_growing_chart_count_exact(
    A: np.ndarray,
    b: np.ndarray,
    queries: Sequence[tuple[np.ndarray, float]],
    *,
    source_id: str = "fused-atlas",
) -> dict[str, Any]:
    """Certify `W2e` (`runChartCoverageStream_spawns_eq_chart_count_gain`) on a geometric query stream."""
    res = compile_fused_chart_atlas_resumable(A, b, queries, source_id=source_id)
    spawns = int(res["spawns"])
    final_charts = int(res["final_charts"])
    ta = _build_theorem_applicability(
        THEOREM_FQNS["self_growing_chart_count"],
        [
            {
                "lean_binder": "charts",
                "statement": "charts : List Chart (initial empty chart roster)",
                "executable_check": "initial len(charts) == 0",
                "satisfied": True,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
            {
                "lean_binder": "qs",
                "statement": "qs : List X (finite query stream)",
                "executable_check": f"len(qs)={len(queries)}, final_charts={final_charts} == spawns={spawns}",
                "satisfied": final_charts == spawns,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
        ],
    )
    v = decide(
        "exact-identity",
        THEOREM_FQNS["self_growing_chart_count"],
        {
            "spawns": q(spawns),
            "final_charts": q(final_charts),
            "spawns_minus_chart_gain": q(spawns - final_charts),
        },
        [("final chart count equals initial charts + spawns", "spawns_minus_chart_gain", "==", 0)],
    )
    return _seal_receipt(
        operation="self_growing_chart_count",
        proposition_id="ai.self_growing.spawns_eq_chart_count_gain",
        proposition_statement="Geometric chart-coverage stream satisfies final_charts == initial_charts + spawns even when multiple distinct queries share a chart.",
        theorem_applicability=ta,
        verdict=v,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={
            "n_queries": res["n_queries"],
            "hits": res["hits"],
            "spawns": spawns,
            "final_charts": final_charts,
            "result_sha256": res["result_sha256"],
        },
    )


def run_all_certificates() -> dict[str, dict[str, Any]]:
    """Execute all 10 flagship unconditional exact certificates (harvested by Semantic C14 v2 runtime probe)."""
    pts = np.array([[0.5] * 8, [0.25] * 8, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    A = np.array([[2.0, 0.1, -0.2, 0.3], [-1.5, 1.8, 0.2, -0.1], [0.1, -1.2, 2.2, 0.4]], dtype=np.float64)
    b = np.array([0.1, -0.1, 0.05], dtype=np.float64)
    qs = [
        (np.array([1.0, 0.0, 0.0, 0.0]), 1.0),
        (np.array([1.01, 0.0, 0.0, 0.0]), 1.0),
        (np.array([0.0, 0.0, 1.0, 0.0]), 1.0),
    ]
    # Genuine verified 2-layer exact rational trajectory witness over Q^2 under exact l_inf distance:
    # Layer 0 (L_0 = 3/2, eps_0 = 1/4): dist_0=0, lip=0<=0, loc=1/4<=1/4, dist_1=1/4 <= budget_1=1/4
    # Layer 1 (L_1 = 2, eps_1 = 1/8):   lip=1/4<=1/2, loc=1/8<=1/8, dist_2=3/8 <= budget_2=5/8
    verified_2layer_witness = {
        "host_traj": [[Fraction(0), Fraction(0)], [Fraction(1), Fraction(0)], [Fraction(2), Fraction(0)]],
        "comp_traj": [[Fraction(0), Fraction(0)], [Fraction(5, 4), Fraction(0)], [Fraction(19, 8), Fraction(0)]],
        "host_on_comp_traj": [[Fraction(1), Fraction(0)], [Fraction(9, 4), Fraction(0)]],
    }
    receipts = {
        "e8_covering_radius": certify_e8_covering_radius_exact(pts),
        "e8_dyadic_split": certify_e8_dyadic_split_exact(17, 5, 4, 1, Fraction(16), Fraction(1, 2), Fraction(1, 8)),
        "runtime_margin_guard": certify_runtime_margin_guard_exact(
            [Fraction(10), Fraction(2), Fraction(1)],
            Fraction(1, 2),
            l_read=Fraction(2),
            score_host=[Fraction(19, 2), Fraction(5, 2), Fraction(1)],
        ),
        "rounded_chart_transport_margin": certify_rounded_chart_transport_margin_exact(
            [Fraction(5), Fraction(2), Fraction(1)],
            [Fraction(5), Fraction(2), Fraction(1)],
            [Fraction(0), Fraction(3), Fraction(4)],
            [Fraction(0), Fraction(1, 16), Fraction(1, 16)],
            [Fraction(1, 64), Fraction(1, 64), Fraction(1, 64)],
            0,
        ),
        "layer_error_budget_nonneg": evaluate_multilayer_error_recurrence_exact(
            [Fraction(3, 2), Fraction(2)],
            [Fraction(1, 4), Fraction(1, 8)],
        ),
        "multilayer_error_budget": certify_multilayer_error_budget_exact(
            [Fraction(3, 2), Fraction(2)],
            [Fraction(1, 4), Fraction(1, 8)],
            layer_trajectory_witness=verified_2layer_witness,
        ),
        "multichart_contraction": certify_multichart_contraction_exact(Fraction(4), Fraction(1), Fraction(2), Fraction(2)),
        "edit_hodge_curl": certify_edit_hodge_curl_exact(Fraction(3, 2), Fraction(1, 2)),
        "self_growing_atlas_stream": certify_self_growing_atlas_stream_exact(A, b, qs, source_id="c14-default-stream"),
        "self_growing_chart_count": certify_self_growing_chart_count_exact(A, b, qs, source_id="c14-default-count"),
    }
    for rec in receipts.values():
        verify_ai_receipt_integrity(rec)
    return receipts
