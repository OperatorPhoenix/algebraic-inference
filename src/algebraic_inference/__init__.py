"""`algebraic-inference` (`v0.1.0`) — Zero-Codebook E8 Root-Lattice Quantization,
Rational Padé(3,3) Algebraic Activations, Zero-Silent-Error Multi-Chart Atlases & Exact RDT Compilers.

100% pure NumPy + `verification-kernel>=0.1.1,<0.2` (`0` torch, `0` scipy, `0` sympy, `0` DLLs).
"""
from __future__ import annotations

from . import _datasheet_shim, _rdt_helpers, compilers, rollout, runtime, resumable_atlas
from . import certificates
from .runtime.algebraic_e8_wave_pade_parity import (
    audit_e8_vs_z8_covering_radius,
    build_boundary_wave_plus_e8_wpe,
    build_rational_pade3_gelu,
    eval_rational_pade3_gelu,
    nearest_e8,
    nested_e8_lattice_quantize,
    verify_in_e8,
)
from .runtime.fused_whole_model_atlas import (
    FusedSubspaceChartRouter,
    audit_runtime_observable_margin_guard,
    propagate_multilayer_error_budget,
)
from .resumable_atlas import (
    OUT_OF_ATLAS,
    OUT_OF_CHART,
    atlas_model_digest,
    atlas_result_digest,
    compile_fused_chart_atlas_resumable,
)
from .certificates import (
    AI_RECEIPT_SCHEMA,
    THEOREM_FQNS,
    AlgebraicInferenceRefusal,
    certify_e8_covering_radius_exact,
    certify_e8_dyadic_split_exact,
    certify_edit_hodge_curl_exact,
    certify_measured_final_error_enclosure_exact,
    certify_multichart_contraction_exact,
    certify_multilayer_error_budget_exact,
    certify_rounded_chart_transport_margin_exact,
    certify_runtime_margin_guard_exact,
    certify_self_growing_atlas_stream_exact,
    certify_self_growing_chart_count_exact,
    evaluate_multilayer_error_recurrence_exact,
    resolve_theorem_fqns,
    run_all_certificates,
    verify_ai_receipt_integrity,
)

__version__ = "0.1.6"

__all__ = [
    "__version__",
    "OUT_OF_ATLAS",
    "OUT_OF_CHART",
    "AI_RECEIPT_SCHEMA",
    "THEOREM_FQNS",
    "AlgebraicInferenceRefusal",
    "compilers",
    "rollout",
    "runtime",
    "resumable_atlas",
    "certificates",
    "nearest_e8",
    "verify_in_e8",
    "nested_e8_lattice_quantize",
    "build_rational_pade3_gelu",
    "eval_rational_pade3_gelu",
    "build_boundary_wave_plus_e8_wpe",
    "audit_e8_vs_z8_covering_radius",
    "FusedSubspaceChartRouter",
    "propagate_multilayer_error_budget",
    "audit_runtime_observable_margin_guard",
    "atlas_model_digest",
    "atlas_result_digest",
    "compile_fused_chart_atlas_resumable",
    "certify_e8_covering_radius_exact",
    "certify_e8_dyadic_split_exact",
    "certify_runtime_margin_guard_exact",
    "certify_rounded_chart_transport_margin_exact",
    "evaluate_multilayer_error_recurrence_exact",
    "certify_measured_final_error_enclosure_exact",
    "certify_multilayer_error_budget_exact",
    "certify_multichart_contraction_exact",
    "certify_edit_hodge_curl_exact",
    "certify_self_growing_atlas_stream_exact",
    "certify_self_growing_chart_count_exact",
    "resolve_theorem_fqns",
    "run_all_certificates",
    "verify_ai_receipt_integrity",
]
