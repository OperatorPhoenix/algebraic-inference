"""Semantic Circuit Re-Compiler: Recovered Datasheets -> Compact Canonical `Binary32` Nets (`algebraic_inference.compilers.semantic_recompiler`).

Pure Python stdlib + `fractions.Fraction` + `numpy` (DLL-free, zero external Node/`Handwired`
dependency, zero PyTorch/organism imports, `-B -O`-safe with zero bare `assert`s).

Operationalizes `AtlasTheory.Crystallization.SemanticCircuitRecompilation` (`ENS9-ENS12`),
`AtlasTheory.SwiGLU.CertifiedDataFreeSwiGLUPruning` (`CP2` collinear gate merging), and
`AtlasTheory.Numerics.OptimalFiberBinary32NetSynthesis` (`ENS5-ENS7`):

  1. **Crystallized Inter-Stage Bottleneck Re-Compilation (`ENS9`):**
     Compresses high-dimensional (`D`-wide) linear/readout stages through their exact minimal
     future-sufficient / decision-sufficient subspace `Q` (`rank = r << D`), preserving static
     and dynamic RDTs with `CMD == 0.0`, while catching and refusing destructive rank truncations
     (`target_rank < r`) that collide distinct decision fibers (`DESTRUCTIVE_FIBER_COLLAPSE`).
  2. **Pythagorean `(r + 1)`-Width Standard Neural `RMSNorm` + Collinear `SwiGLU` Distillation (`ENS11`, `CP2`):**
     Merges collinear `(gate, down)` `SwiGLU` neurons (`residual == 0`) and compiles any ambient
     `D`-dimensional `C`-class `RMSNorm` readout (`rank = r`) into an unmodified `(r + 1)`-wide
     standard neural `RMSNorm` + Hahn-Jordan `kappa = 1` `Binary32` head via
     `z(x) = (<q_0, x>, ..., <q_{r-1}, x>, ||x - Q Q^T x||_2)`, achieving `0.0` exact real score
     discrepancy across all `x in R^D` while refusing `r`-coordinate projections that omit the
     orthogonal norm coordinate (`MISSING_ORTHOGONAL_NORM_COORDINATE`).
  3. **Multi-Site Canonical Shared-Component Re-Compilation (`ENS10`, benchmark model 4-Refinement Generalization):**
     Verifies whether `K` residual blocks (such as squeeze-and-excitation / gated refinement stages)
     share a single canonical datasheet law `F_canon` up to per-site linear adapters `(A_k, B_k)`
     within `eps_k`, bounds end-to-end `K`-stage trajectory drift by `sum_{k < K} (1 + L)^{K - 1 - k} eps_k`,
     and emits one shared canonical `binary32` component instead of `K` unrolled weight copies.
  4. **Closed-Loop `Read -> Datasheet -> Re-Compile -> Cold Readback` & `ED10` Policy Synthesis:**
     Eliminates balanced `(+c, -c)` fan cancellation (`CS -> 1`, `kappa -> 1`), verifies Cech-nerve
     Eckmann-Hodge Betti preservation (`ENS12`), issues validated `recovered-component-datasheet/v1`
     entries (`datasheet.py`), and exposes the `ED10` parameter-facing shared-bias synthesis check.

Declared Blind Class & Scope Boundaries:
  - `(r + 1)`-coordinate `RMSNorm` distillation (`ENS11`) requires downstream consumers to depend on
    `V_read^perp` solely via its Euclidean norm `||P_perp x||_2`; if a subsequent stage reads an
    explicit direction in `V_read^perp`, `Demand` / `CrystalState` expands `V_read` to include it.
"""
from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Sequence

import numpy as np

from .. import _datasheet_shim as DS
from verification_kernel.certificates.core import decide
try:
    from . import joint_policy_synthesis as JPS
except ImportError:
    JPS = None  # type: ignore[assignment]
try:
    from . import spatial_program as SP
except ImportError:
    SP = None  # type: ignore[assignment]
from .exact_rdt_compiler import (
    fan_kappa,
    materialize_optimal_b32_classifier,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"[semantic_recompiler] {message}")


# =============================================================================
# 1. Crystallized Inter-Stage Bottleneck Re-Compilation (`ENS9`)
# =============================================================================


@dataclass(frozen=True)
class CrystallizedBottleneckStage:
    """Re-compiled minimal-rank `(W_enc : (r, d_in), W_dec : (d_out, r))` stage (`ENS9`)."""

    W_enc: np.ndarray  # (r, d_in)
    W_dec: np.ndarray  # (d_out, r)
    bias_out: np.ndarray  # (d_out,)
    ambient_width: int
    crystal_rank: int
    parameter_compression_ratio: float

    def forward(self, x: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(x, dtype=np.float64))
        single = np.asarray(x).ndim == 1
        out = (pts @ self.W_enc.T) @ self.W_dec.T + self.bias_out[None, :]
        return out[0] if single else out


def recompile_crystallized_bottleneck(
    W_up: np.ndarray,
    W_down: np.ndarray,
    bias_out: np.ndarray | None = None,
    *,
    target_rank: int | None = None,
    sv_tol: float = 1e-10,
) -> dict[str, Any]:
    """Factor a 2-matrix stage `W_down @ (W_up @ x) + b` through its minimal `CrystalState` subspace (`ENS9`)."""
    Wu = np.asarray(W_up, dtype=np.float64)
    Wd = np.asarray(W_down, dtype=np.float64)
    ambient_D, d_in = Wu.shape
    d_out, d_mid = Wd.shape
    _require(d_mid == ambient_D, f"Inter-stage width mismatch: {d_mid} != {ambient_D}")
    b_out = np.zeros(d_out, dtype=np.float64) if bias_out is None else np.asarray(bias_out, dtype=np.float64).ravel()

    M_comp = Wd @ Wu  # (d_out, d_in)
    U, svals, Vt = np.linalg.svd(M_comp, full_matrices=False)
    true_rank = int(np.sum(svals > sv_tol))
    eff_rank = max(1, true_rank)

    if target_rank is not None and int(target_rank) < true_rank:
        # Construct explicit fiber-colliding witness along omitted singular mode `r_omit = target_rank`!
        r_omit = int(target_rank)
        v_omit = Vt[r_omit]  # unit vector in ker(truncated encoder) with nonzero M_comp response!
        delta_logit = M_comp @ v_omit
        # Exhibit an anchor x0 near a decision boundary between top-2 contrasting classes of delta_logit
        c_hi = int(np.argmax(delta_logit))
        c_lo = int(np.argmin(delta_logit))
        gap = float(delta_logit[c_hi] - delta_logit[c_lo])
        return {
            "status": "DESTRUCTIVE_FIBER_COLLAPSE",
            "true_crystal_rank": true_rank,
            "requested_rank": int(target_rank),
            "omitted_singular_value": float(svals[r_omit]),
            "colliding_direction": v_omit,
            "contrast_classes": (c_hi, c_lo),
            "contrast_gap": gap,
            "mib_cmd_lower_bound": 0.5,
        }

    sqrt_s = np.sqrt(svals[:eff_rank])
    W_enc = sqrt_s[:, None] * Vt[:eff_rank, :]
    W_dec = U[:, :eff_rank] * sqrt_s[None, :]

    orig_params = int(Wu.size + Wd.size + b_out.size)
    comp_params = int(W_enc.size + W_dec.size + b_out.size)
    stage = CrystallizedBottleneckStage(
        W_enc=W_enc,
        W_dec=W_dec,
        bias_out=b_out,
        ambient_width=ambient_D,
        crystal_rank=true_rank,
        parameter_compression_ratio=float(orig_params) / float(max(1, comp_params)),
    )
    return {
        "status": "CRYSTALLIZED_EXACT",
        "stage": stage,
        "true_crystal_rank": true_rank,
        "orig_params": orig_params,
        "comp_params": comp_params,
    }


# =============================================================================
# 2. Collinear `SwiGLU` Merge (`CP2`) + `(r + 1)`-Width Standard `RMSNorm` Distillation (`ENS11`)
# =============================================================================


def merge_collinear_swiglu_neurons(
    W_g: np.ndarray,
    W_u: np.ndarray,
    W_d: np.ndarray,
    *,
    cos_tol: float = 1e-10,
) -> dict[str, Any]:
    """Merge collinear `(gate, down)` SwiGLU neurons with identically zero forward error (`CP2`)."""
    Wg = np.asarray(W_g, dtype=np.float64)
    Wu = np.asarray(W_u, dtype=np.float64)
    Wd = np.asarray(W_d, dtype=np.float64)
    k_orig, d_in = Wg.shape
    d_out, k_d = Wd.shape
    _require(Wu.shape == (k_orig, d_in) and k_d == k_orig, "SwiGLU tensor shape mismatch")

    used = np.zeros(k_orig, dtype=bool)
    merged_wg: list[np.ndarray] = []
    merged_wu: list[np.ndarray] = []
    merged_wd: list[np.ndarray] = []

    for i in range(k_orig):
        if used[i]:
            continue
        ng_i = float(np.linalg.norm(Wg[i]))
        nd_i = float(np.linalg.norm(Wd[:, i]))
        nu_i = float(np.linalg.norm(Wu[i]))
        if ng_i <= 1e-15 or nd_i <= 1e-15 or nu_i <= 1e-15:
            used[i] = True
            continue
        wg_ref = Wg[i]
        d_unit = Wd[:, i] / nd_i
        wu_acc = nd_i * Wu[i].copy()
        used[i] = True
        for j in range(i + 1, k_orig):
            if used[j]:
                continue
            # Require identical gate vector `Wg[j] == Wg[i]` (so silu(<w_g, x>) matches globally!)
            # and collinear down vector `Wd[:, j] = alpha_j * d_unit` (`CP2`)
            if float(np.linalg.norm(Wg[j] - wg_ref)) <= cos_tol * max(1.0, ng_i):
                alpha_j = float(np.dot(d_unit, Wd[:, j]))
                orth_res = float(np.linalg.norm(Wd[:, j] - alpha_j * d_unit))
                if orth_res <= cos_tol * max(1.0, float(np.linalg.norm(Wd[:, j]))):
                    wu_acc = wu_acc + alpha_j * Wu[j]
                    used[j] = True
        if float(np.linalg.norm(wu_acc)) > 1e-15:
            merged_wg.append(wg_ref)
            merged_wu.append(wu_acc)
            merged_wd.append(d_unit)

    if not merged_wg:
        Wg_m = np.zeros((1, d_in), dtype=np.float64)
        Wu_m = np.zeros((1, d_in), dtype=np.float64)
        Wd_m = np.zeros((d_out, 1), dtype=np.float64)
    else:
        Wg_m = np.stack(merged_wg, axis=0)
        Wu_m = np.stack(merged_wu, axis=0)
        Wd_m = np.stack(merged_wd, axis=1)

    return {
        "W_g": Wg_m,
        "W_u": Wu_m,
        "W_d": Wd_m,
        "orig_neurons": k_orig,
        "merged_neurons": int(Wg_m.shape[0]) if merged_wg else 0,
    }


@dataclass(frozen=True)
class DistilledRMSNormReadout:
    """Standard `(r + 1)`-coordinate neural `RMSNorm` + Linear readout (`ENS11`)."""

    Q_basis: np.ndarray  # (D, r) orthonormal columns
    W_comp: np.ndarray  # (C, r + 1) with last column == 0
    bias_out: np.ndarray  # (C,)
    eps: float
    ambient_dim: int
    subspace_rank: int

    def project_state(self, h: np.ndarray) -> np.ndarray:
        """Map ambient `h in R^D` to `z in R^{r+1} = (<q_0, h>, ..., <q_{r-1}, h>, ||P_perp h||_2)`."""
        pts = np.atleast_2d(np.asarray(h, dtype=np.float64))
        single = np.asarray(h).ndim == 1
        coords = pts @ self.Q_basis  # (N, r)
        recon = coords @ self.Q_basis.T  # (N, D)
        orth_norm = np.linalg.norm(pts - recon, axis=1, keepdims=True)  # (N, 1)
        z = np.concatenate([coords, orth_norm], axis=1)
        return z[0] if single else z

    def forward_from_compressed(self, z: np.ndarray) -> np.ndarray:
        """Standard `(r + 1)`-dimensional neural `RMSNorm` (using `ambient_dim` denominator scale) + Linear."""
        zs = np.atleast_2d(np.asarray(z, dtype=np.float64))
        single = np.asarray(z).ndim == 1
        rms = np.sqrt(self.eps + np.sum(zs * zs, axis=1, keepdims=True) / float(self.ambient_dim))
        z_norm = zs / rms
        logits = z_norm @ self.W_comp.T + self.bias_out[None, :]
        return logits[0] if single else logits

    def forward_ambient(self, h: np.ndarray) -> np.ndarray:
        return self.forward_from_compressed(self.project_state(h))


def distill_rmsnorm_readout(
    W_read: np.ndarray,
    bias_out: np.ndarray | None = None,
    *,
    eps: float = 1e-5,
    include_orth_norm_coord: bool = True,
    sv_tol: float = 1e-11,
) -> dict[str, Any]:
    """Compile a `D`-dimensional `RMSNorm` linear head into an exact `(r + 1)`-coordinate `RMSNorm` head (`ENS11`)."""
    W = np.asarray(W_read, dtype=np.float64)
    num_classes, ambient_D = W.shape
    b_out = np.zeros(num_classes, dtype=np.float64) if bias_out is None else np.asarray(bias_out, dtype=np.float64).ravel()
    _require(b_out.shape == (num_classes,) and eps > 0.0, "Invalid bias shape or non-positive eps")

    # SVD of W^T to extract exact orthonormal basis Q of rowspace(W)
    U_col, svals, _Vt = np.linalg.svd(W.T, full_matrices=False)
    rank_r = max(1, int(np.sum(svals > sv_tol)))

    if not include_orth_norm_coord and rank_r < ambient_D:
        return {
            "status": "MISSING_ORTHOGONAL_NORM_COORDINATE",
            "ambient_dim": ambient_D,
            "subspace_rank": rank_r,
            "reason": "Omitting (r+1)-th ||P_perp x||_2 coordinate breaks RMSNorm denominator invariance on V_read^perp.",
        }

    Q_basis = U_col[:, :rank_r]  # (D, r) orthonormal
    alpha = W @ Q_basis  # (C, r)
    W_comp = np.concatenate([alpha, np.zeros((num_classes, 1), dtype=np.float64)], axis=1)

    distilled = DistilledRMSNormReadout(
        Q_basis=Q_basis,
        W_comp=W_comp,
        bias_out=b_out,
        eps=float(eps),
        ambient_dim=ambient_D,
        subspace_rank=rank_r,
    )
    return {
        "status": "DISTILLED_RMSNORM_EXACT",
        "module": distilled,
        "ambient_dim": ambient_D,
        "compressed_width": rank_r + 1,
        "head_param_reduction_ratio": float(W.size) / float(W_comp.size),
    }


# =============================================================================
# 3. Multi-Site Canonical Component Re-Compilation (`ENS10`) & `ED10` Suite
# =============================================================================


def recompile_multisite_canonical_blocks(
    site_blocks: Sequence[Callable[[np.ndarray], np.ndarray]],
    canonical_fn: Callable[[np.ndarray], np.ndarray],
    site_adapters_in: Sequence[np.ndarray],
    site_adapters_out: Sequence[np.ndarray],
    probe_inputs: np.ndarray,
    *,
    block_lipschitz_L: float,
    max_allowed_site_err: float = 1e-6,
) -> dict[str, Any]:
    """Verify and compile `K` residual blocks into 1 canonical law + thin site adapters (`ENS10`)."""
    K = len(site_blocks)
    _require(
        K >= 2 and len(site_adapters_in) == K and len(site_adapters_out) == K and block_lipschitz_L >= 0.0,
        "Invalid multi-site block/adapter counts or negative Lipschitz constant",
    )
    pts = np.atleast_2d(np.asarray(probe_inputs, dtype=np.float64))

    eps_per_site: list[float] = []
    for k in range(K):
        A_k = np.asarray(site_adapters_in[k], dtype=np.float64)
        B_k = np.asarray(site_adapters_out[k], dtype=np.float64)
        max_k = 0.0
        for x in pts:
            y_true = np.asarray(site_blocks[k](x), dtype=np.float64)
            y_canon = B_k @ np.asarray(canonical_fn(A_k @ x), dtype=np.float64)
            err = float(np.linalg.norm(y_true - y_canon))
            if err > max_k:
                max_k = err
        if max_k > max_allowed_site_err:
            return {
                "status": "SITE_LAW_MISMATCH",
                "failed_site": k,
                "site_residual": max_k,
                "max_allowed_site_err": max_allowed_site_err,
            }
        eps_per_site.append(max_k)

    # ENS10 quantitative telescope bound: sum_{k < K} (1 + L)^{K - 1 - k} eps_k
    telescope_bound = sum(((1.0 + block_lipschitz_L) ** (K - 1 - k)) * eps_per_site[k] for k in range(K))

    # Measure empirical trajectory drift across all K residual stages
    max_traj_drift = 0.0
    for x0 in pts:
        h_orig = x0.copy()
        h_comp = x0.copy()
        for k in range(K):
            A_k = np.asarray(site_adapters_in[k], dtype=np.float64)
            B_k = np.asarray(site_adapters_out[k], dtype=np.float64)
            h_orig = h_orig + np.asarray(site_blocks[k](h_orig), dtype=np.float64)
            h_comp = h_comp + B_k @ np.asarray(canonical_fn(A_k @ h_comp), dtype=np.float64)
        drift = float(np.linalg.norm(h_comp - h_orig))
        if drift > max_traj_drift:
            max_traj_drift = drift

    return {
        "status": "COMPILED_SHARED_CANONICAL",
        "num_sites": K,
        "eps_per_site": tuple(eps_per_site),
        "ens10_telescope_bound": float(telescope_bound),
        "empirical_max_trajectory_drift": max_traj_drift,
    }


class _ExactB32RNEOracle:
    """Exact rational IEEE-754 RNE rounding wrapper for `_check_joint_policy_synthesis` (`ED10`)."""

    @staticmethod
    def _val(word: int) -> float:
        return float(struct.unpack("<f", struct.pack("<I", int(word)))[0])

    @staticmethod
    def _bits(val: float) -> int:
        return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])

    @staticmethod
    def _ordered(word: int) -> int:
        return word ^ (0xFFFFFFFF if word & 0x80000000 else 0x80000000)

    @staticmethod
    def _at(index: int) -> int:
        return index ^ (0x80000000 if index & 0x80000000 else 0xFFFFFFFF)

    @classmethod
    def rational(cls, word: int) -> Fraction:
        return Fraction(cls._val(int(word)))

    @classmethod
    def nearest(cls, exact: Fraction) -> int:
        exact_q = Fraction(exact)
        if exact_q == 0:
            return 0
        boundary = Fraction(2) ** 128 - Fraction(2) ** 103
        if abs(exact_q) >= boundary:
            return 0xFF800000 if exact_q < 0 else 0x7F800000
        nominee = cls._bits(float(np.float32(float(exact_q))))
        if (nominee & 0x7F800000) == 0x7F800000:
            nominee = 0xFF7FFFFF if exact_q < 0 else 0x7F7FFFFF
        k = cls._ordered(nominee)
        cands = [cls._at(j) for j in range(max(0x00800000, k - 2), min(0xFF7FFFFF, k + 2) + 1)]
        cands = [w for w in cands if w not in (0, 0x80000000) or bool(w >> 31) == (exact_q < 0)]
        return min(cands, key=lambda w: (abs(Fraction(cls._val(w)) - exact_q), w & 1))


def run_ed10_parameter_rdt_verification() -> dict[str, Any]:
    """Execute the `ED10` parameter-facing `Binary32` shared-bias synthesis & cycle-exclusion check."""
    try:
        from .. import _check_joint_policy_synthesis as CJPS
    except ImportError as exc:
        raise RuntimeError('optional joint-policy check harness not installed') from exc

    return CJPS.run(JPS, SP, _ExactB32RNEOracle)


# =============================================================================
# 4. End-to-End Closed-Loop Re-Compilation (`Read -> Datasheet -> Re-Compile -> Readback`)
# =============================================================================


def closed_loop_recompile_entangled_classifier(
    W_up_entangled: np.ndarray,
    W_down_entangled: np.ndarray,
    bias_entangled: np.ndarray,
    *,
    box_bound_B: float = 1.0,
    cover_centers: np.ndarray,
    cover_radii: np.ndarray,
    cover_labels: Sequence[int],
) -> dict[str, Any]:
    """Cold-read an over-parameterized, high-cancellation 2-layer linear/readout net and re-compile to a minimal `kappa = 1` `Binary32` net."""
    Wu = np.asarray(W_up_entangled, dtype=np.float64)
    Wd = np.asarray(W_down_entangled, dtype=np.float64)
    b = np.asarray(bias_entangled, dtype=np.float64).ravel()

    # Measure original hidden-unit fan cancellation at first cover center
    x_ref = np.asarray(cover_centers, dtype=np.float64)[0]
    hidden_ref = Wu @ x_ref
    orig_fan_contribs = Wd[0] * hidden_ref
    orig_kappa = fan_kappa(orig_fan_contribs)

    # Step 1: Crystallize bottleneck (`ENS9`)
    cryst = recompile_crystallized_bottleneck(Wu, Wd, b)
    _require(cryst["status"] == "CRYSTALLIZED_EXACT", f"Crystallization failed: {cryst['status']}")
    W_eff = cryst["stage"].W_dec @ cryst["stage"].W_enc

    # Step 2: Materialize optimal-fiber `kappa = 1` Binary32 net & verify Cech-nerve Betti + Datasheet (`ENS5-ENS7`, `ENS12`)
    mat = materialize_optimal_b32_classifier(
        W_eff,
        b,
        box_bound_B=box_bound_B,
        cover_centers=cover_centers,
        cover_radii=cover_radii,
        cover_labels=cover_labels,
    )
    _require(mat["status"] == "CERTIFIED_B32_RDT_NET", f"Binary32 materialization failed: {mat['status']}")

    orig_params = int(Wu.size + Wd.size + b.size)
    recomp_params = int(mat["classifier"].W_pos_b32.size + mat["classifier"].W_neg_b32.size + 2 * b.size)

    # Issue a re-compilation provenance datasheet linking source digest -> re-compiled digest
    src_sha = hashlib.sha256(Wu.tobytes() + Wd.tobytes() + b.tobytes()).hexdigest()
    verdict = decide(
        kind="exact-identity",
        theorem="AlgebraicInference.Compilers.SemanticCircuitRecompilation.crystallized_pullback_eq",
        emitted={
            "betti_mismatch": Fraction(int(mat["betti_by_label_spec"] != mat["betti_by_label_net"])),
            "branch_kappa_err": Fraction(mat["max_branch_kappa_err"]),
        },
        claims=(
            ("closed-loop Betti mismatch zero", "betti_mismatch", "==", 0),
            ("Hahn-Jordan branch kappa error zero", "branch_kappa_err", "==", 0),
        ),
    )
    c_id = DS.ref_verdict("c-recomp-eq", verdict, establishes="iff", role="rdt-equivalence")
    c_src = DS.ref_record("c-src-weights", "in-memory://entangled-source", src_sha, role="donor-binding")
    recomp_sheet = DS.entry(
        name="recompiled-canonical-b32-net",
        kind="semantic-recompilation",
        grain="functional",
        partition="crystallized-optimal-fiber",
        subject={"source_sha256": src_sha, "crystal_rank": cryst["true_crystal_rank"]},
        source={"domain": "certified-ball-cover", "semantics": "IEEE-754 binary32"},
        admission={
            "grade": "iff",
            "statement": "Exact pullback RDT & Cech-nerve Betti equivalence on certified cover.",
            "certificates": ["c-recomp-eq", "c-src-weights"],
            "refusal_meaning": "Mismatch refutes crystallized pullback equivalence.",
        },
        observable_state=[
            {
                "consumer_class": "argmax-winner",
                "consumer_kind": "choice",
                "required_state": "crystallized-score-differences",
                "grade": "exact",
                "certificates": ["c-recomp-eq"],
            }
        ],
        update_law={"kind": "static", "statement": "Crystallized Hahn-Jordan kappa=1 binary32 readout."},
        future_contract={"statement": "Preserves static & dynamic RDT across certified cover.", "scope": "single-step"},
        certificates=[c_id, c_src],
        arithmetic={"semantics": "binary32-rne"},
        nonclaims=["Does not preserve unread orthogonal hidden-layer coordinates dropped by CrystalState."],
        provenance={"producer": "semantic_recompiler", "owner": "algebraic_inference.compilers.semantic_recompiler", "date": "2026-12-03"},
    )
    recomp_verdict = DS.validate(recomp_sheet)
    _require(recomp_verdict.holds, f"Recompiled datasheet failed validation: {recomp_verdict.notes}")

    return {
        "status": "CLOSED_LOOP_RECOMPILED",
        "orig_fan_kappa": orig_kappa,
        "recompiled_branch_kappa_err": mat["max_branch_kappa_err"],
        "orig_params": orig_params,
        "recomp_params": recomp_params,
        "param_compression_ratio": float(orig_params) / float(recomp_params),
        "betti_by_label": mat["betti_by_label_net"],
        "datasheet": recomp_sheet,
        "datasheet_verdict": recomp_verdict,
        "classifier": mat["classifier"],
    }
