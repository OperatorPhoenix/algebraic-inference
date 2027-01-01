"""Whole-Block (`GQA + SwiGLU + Softmax-Quotient`) `Binary32` Micro-Net Decompiler,
Localized Prompt-Ball Deciding Certifier & Clean-Room Edit/Graft Engine
(`algebraic_inference.compilers.whole_block_decompiler`).

Pure Python stdlib + `fractions.Fraction` + `numpy` (DLL-free, zero PyTorch/safetensors C-extension
or organism imports, `-B -O`-safe with zero bare `assert`s; reads `.safetensors` byte ranges via
`PureSafetensorsReader`).

Operationalizes Round 3 (`ENS25-ENS36`):
  1. `AtlasTheory.SwiGLU.LocalizedBallFoldingAndBilinearBounds` (`ENS25-ENS28`):
     - Symmetrized `D x D` even-half quadratic operator bound (`ENS25`), zero-width ball-center
       pruned-bias folding `b_fold = F_P(x0)` + Khatri-Rao differential Jacobian `3 R sqrt(lam_d lam_kr) rho`
       (`ENS26`), and anchor-augmented orthonormal subspace contraction `||P_perp x_tilde||_2 <= rho`
       (`ENS27`), collapsing real-model (`SmolLM2-135M`, `Qwen2.5-0.5B`) `SwiGLU` micro-net bounds
       from unlocalized `outer (~5e4)` to prompt-ball `deciding` (`2 * eps_total < eta_star`).
  2. `AtlasTheory.Attention.WholeBlockGQASwiGLUMicroNet` (`ENS29-ENS32`):
     - Decompiles a complete causal `Pre-RMSNorm + GQA Self-Attention (with RoPE + optional QKV bias)
       + Residual + Pre-RMSNorm + SwiGLU + Residual + Softmax-Quotient` decoder block into a
       two-stage standalone `Binary32` micro-net with convex attention-simplex head pruning (`ENS29`),
       `(r_q + 1)`-width `RMSNorm` `QK` RoPE score exactness (`ENS30`), Softmax-quotient common-mode
       cancellation (`ENS31`), and end-to-end `BallCover` + Cech-nerve Betti certification (`ENS32`).
  3. `AtlasTheory.Editing.CleanRoomDecompileEditGraftRoundTrip` (`ENS33-ENS36`):
     - Executes clean-room datasheet edits (both `2 r_ed`-neuron antipodal quadratic `SwiGLU` cones
       `ENS33` and zero-slab pure-`ReLU` polytope half-space cones `ENS36`) simultaneously on the
       standalone `Binary32` micro-net and via zero-ghost `Prune-and-Graft` into vacated slots of
       the ambient `D x k` host block, certifying protected-ball winner preservation (`ENS34`) and
       active-cone target flips (`ENS35`).

Declared Blind Class & Scope Boundaries:
  - Deciding (`2 * eps_total < eta_star`) real-layer certificates are local to each declared prompt
    ball `closedBall(c_0, r_0)` (`c_0 != 0`); unlocalized global-in-`R^D` bounds remain `outer`
    (`O(D)`) as separated formally by `ENS28`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .. import _datasheet_shim as DS
from verification_kernel.certificates.core import decide
from .._rdt_helpers import (
    cech_nerve_from_boxes,
    certify_cech_nerve_homology,
)
from .exact_rdt_compiler import (
    U_FP32,
    MaterializedBinary32LinearClassifier,
    materialize_optimal_b32_classifier,
)
from .real_subcircuit_micronet import (
    PureSafetensorsReader,
    StandaloneBinary32SubcircuitMicroNet,
    _silu_f64,
)
from .tropical_multistage_compiler import (
    CompiledZeroSlabReLUNet,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"[whole_block_decompiler] {message}")


# =============================================================================
# 1. Symmetrized `D x D` Bilinear Bounds & Anchor-Augmented Localized Certifier (`ENS25-ENS28`)
# =============================================================================


def compute_symmetrized_even_half_bound(
    Wg: np.ndarray,
    Wu: np.ndarray,
    wd: np.ndarray,
    radius_R: float,
) -> dict[str, Any]:
    """Compute the `n x n` symmetrized quadratic operator bound `(1/2) mu R^2` (`ENS25`)."""
    Wg_f = np.asarray(Wg, dtype=np.float64)
    Wu_f = np.asarray(Wu, dtype=np.float64)
    wd_f = np.asarray(wd, dtype=np.float64).ravel()
    p, n = Wg_f.shape
    _require(Wu_f.shape == (p, n) and wd_f.shape == (p,) and radius_R >= 0.0, "ENS25 shape/radius mismatch")

    # `S = (1/2) (Wg^T diag(wd) Wu + Wu^T diag(wd) Wg)` has shape `(n, n)` (never `p x p`!)
    M_raw = Wg_f.T @ (wd_f[:, None] * Wu_f)
    S_sym = 0.5 * (M_raw + M_raw.T)
    eigs = np.linalg.eigvalsh(S_sym)
    mu = float(max(abs(float(eigs[0])), abs(float(eigs[-1])))) * (1.0 + 1e-12)
    bound_val = 0.5 * mu * (float(radius_R) ** 2)
    return {
        "S_sym": S_sym,
        "spectral_norm_mu": mu,
        "even_half_bound": bound_val,
    }


def _khatri_rao_lam_upper_bound(Wg_P: np.ndarray, Wu_P: np.ndarray) -> float:
    """Rigorous PSD upper bound on `lambda_max((Wg_P Wg_P^T) o (Wu_P Wu_P^T))` (`SP2` / Schur).

    Uses exact `eigvalsh` when `|P| <= 1600`, and Schur's PSD Hadamard domination
    `Wg_P Wg_P^T <= ||Wg_P||_op^2 I` -> `(Wg_P Wg_P^T) o (Wu_P Wu_P^T) <= ||Wg_P||_op^2 diag(||wu_i||_2^2)`
    (via `D x D` Gram `Wg_P^T Wg_P`) when `|P| > 1600`, avoiding multi-GB `|P| x |P|` allocations.
    """
    p_cnt = Wg_P.shape[0]
    if p_cnt == 0:
        return 0.0
    if p_cnt <= 1600:
        Gg = Wg_P @ Wg_P.T
        Gu = Wu_P @ Wu_P.T
        H = 0.5 * ((Gg * Gu) + (Gg * Gu).T)
        return max(0.0, float(np.linalg.eigvalsh(H)[-1])) * ((1.0 + 1e-12) ** 2)
    # `D x D` exact Gram eigenvalues + Schur diagonal majorization
    lam_g = max(0.0, float(np.linalg.eigvalsh(Wg_P.T @ Wg_P)[-1]))
    lam_u = max(0.0, float(np.linalg.eigvalsh(Wu_P.T @ Wu_P)[-1]))
    max_row_u_sq = float(np.max(np.sum(Wu_P * Wu_P, axis=1)))
    max_row_g_sq = float(np.max(np.sum(Wg_P * Wg_P, axis=1)))
    return min(lam_g * max_row_u_sq, lam_u * max_row_g_sq) * ((1.0 + 1e-12) ** 2)


def _build_anchor_augmented_orthonormal_basis(
    anchors: np.ndarray,
    weight_stack: np.ndarray,
    rank_r: int,
) -> np.ndarray:
    """Construct an orthonormal basis `Q in R^{r x D}` guaranteed to contain `span(anchors)` (`ENS27`)."""
    anc = np.atleast_2d(np.asarray(anchors, dtype=np.float64))
    D = weight_stack.shape[1]
    r = min(max(1, int(rank_r)), D - 1 if D > 1 else 1)

    basis_rows: list[np.ndarray] = []
    for row in anc:
        if len(basis_rows) >= r:
            break
        v = row.copy()
        for q in basis_rows:
            v = v - float(np.dot(q, v)) * q
        nv = float(np.linalg.norm(v))
        if nv > 1e-12:
            basis_rows.append(v / nv)

    rem = r - len(basis_rows)
    if rem > 0:
        if basis_rows:
            Q_anc = np.stack(basis_rows, axis=0)
            W_proj = weight_stack - (weight_stack @ Q_anc.T) @ Q_anc
        else:
            W_proj = weight_stack
        _u, _s, Vt = np.linalg.svd(W_proj, full_matrices=False)
        for cand in Vt:
            if len(basis_rows) >= r:
                break
            v = cand.copy()
            for q in basis_rows:
                v = v - float(np.dot(q, v)) * q
            nv = float(np.linalg.norm(v))
            if nv > 1e-12:
                basis_rows.append(v / nv)

    # Pad with standard basis vectors if `weight_stack` was rank-deficient
    e_idx = 0
    while len(basis_rows) < r and e_idx < D:
        v = np.zeros(D, dtype=np.float64)
        v[e_idx] = 1.0
        e_idx += 1
        for q in basis_rows:
            v = v - float(np.dot(q, v)) * q
        nv = float(np.linalg.norm(v))
        if nv > 1e-12:
            basis_rows.append(v / nv)

    Q = np.stack(basis_rows[:r], axis=0)
    # Re-orthonormalize via QR to achieve machine-precision `Orthonormal R q`
    Q_orth, _ = np.linalg.qr(Q.T, mode="reduced")
    # Preserve positive alignment with first anchor for deterministic sign
    if anc.shape[0] > 0 and np.linalg.norm(anc[0]) > 1e-12:
        if float(np.dot(Q_orth[:, 0], anc[0])) < 0.0:
            Q_orth[:, 0] = -Q_orth[:, 0]
    return Q_orth.T.copy()


def certify_localized_ball_swiglu_micronet(
    rms_gamma: np.ndarray,
    W_gate: np.ndarray,
    W_up: np.ndarray,
    W_down: np.ndarray,
    U_readout: np.ndarray,
    ball_center: np.ndarray,
    ball_radius: float,
    bias_readout: np.ndarray | None = None,
    *,
    rms_eps: float = 1e-5,
    keep_neurons: int = 64,
    subspace_rank_r: int = 16,
    fold_center_bias: bool = True,
    include_anchor_in_subspace: bool = True,
    include_residual_readout: bool = False,
) -> dict[str, Any]:
    """Compile & certify a prompt-ball `deciding` `(r + 1)`-width `Binary32` `SwiGLU` micro-net (`ENS25-ENS28`).

    When `fold_center_bias=True` (`ENS26`) and `include_anchor_in_subspace=True` (`ENS27`), both
    `eps_prune_local` and `eps_svd_local` contract as `O(ball_radius)`, turning real-model bounds
    from `outer (~5e4)` into `deciding` (`2 * eps_total_local < eta_star`) on localized prompt balls.
    """
    gamma = np.asarray(rms_gamma, dtype=np.float64).ravel()
    Wg = np.asarray(W_gate, dtype=np.float64)
    Wu = np.asarray(W_up, dtype=np.float64)
    Wd = np.asarray(W_down, dtype=np.float64)
    U_r = np.atleast_2d(np.asarray(U_readout, dtype=np.float64))
    c0 = np.asarray(ball_center, dtype=np.float64).ravel()
    r0 = float(ball_radius)

    k_tot, D = Wg.shape
    num_classes = U_r.shape[0]
    _require(
        gamma.shape == (D,) and Wu.shape == (k_tot, D) and Wd.shape == (D, k_tot)
        and U_r.shape == (num_classes, D) and c0.shape == (D,) and r0 >= 0.0,
        "Invalid shapes or negative radius in certify_localized_ball_swiglu_micronet",
    )
    b_base = np.zeros(num_classes, dtype=np.float64) if bias_readout is None else np.asarray(bias_readout, dtype=np.float64).ravel()
    _require(b_base.shape == (num_classes,), "bias_readout length mismatch")

    k_keep = min(max(1, int(keep_neurons)), k_tot)
    r = min(max(1, int(subspace_rank_r)), D - 1 if D > 1 else 1)

    Wg_abs = Wg * gamma[None, :]
    Wu_abs = Wu * gamma[None, :]
    C_down = U_r @ Wd  # (num_classes, k_tot)

    # Normalized ball center `x0 = c0 / rms(c0)` and local normalized radius `rho`
    rms_c0 = math.sqrt(float(rms_eps) + float(np.dot(c0, c0)) / float(D))
    x0 = c0 / rms_c0
    R_sat = math.sqrt(float(D))
    m_clear = max(float(np.linalg.norm(c0)) - r0, math.sqrt(float(D) * float(rms_eps)))
    L_rms_local = R_sat / m_clear
    rho = L_rms_local * r0

    # Rank neurons by local activity at `x0` + global triple norm so active center neurons stay kept
    local_mag = np.abs(_silu_f64(Wg_abs @ x0) * (Wu_abs @ x0)) * np.linalg.norm(C_down, axis=0)
    global_mag = 1e-3 * np.linalg.norm(Wg_abs, axis=1) * np.linalg.norm(Wu_abs, axis=1) * np.linalg.norm(C_down, axis=0)
    order_desc = np.argsort(local_mag + global_mag)[::-1]
    kept_idx = np.sort(order_desc[:k_keep])
    pruned_idx = np.sort(order_desc[k_keep:])

    # Pruned neurons: compute BOTH global (`ENS25` + `CH2`) and localized (`ENS26`) bounds!
    b_fold = np.zeros(num_classes, dtype=np.float64)
    if pruned_idx.size > 0:
        Wg_P = Wg_abs[pruned_idx]
        Wu_P = Wu_abs[pruned_idx]
        Cd_P = C_down[:, pruned_idx]
        op_Cd_P = float(np.linalg.norm(Cd_P, ord=2)) * (1.0 + 1e-12)
        lam_kr = _khatri_rao_lam_upper_bound(Wg_P, Wu_P)
        sqrt_dkr = op_Cd_P * math.sqrt(lam_kr)

        # Global `ENS25` symmetrized `D x D` even-half + `CH1` odd-half comparison bound
        even_class_sq = 0.0
        for cls_i in range(num_classes):
            eb = compute_symmetrized_even_half_bound(Wg_P, Wu_P, Cd_P[cls_i], R_sat)
            even_class_sq += eb["even_half_bound"] ** 2
        eps_prune_global = math.sqrt(even_class_sq) + 0.5 * float(D) * sqrt_dkr

        f_P_x0 = Cd_P @ (_silu_f64(Wg_P @ x0) * (Wu_P @ x0))
        if fold_center_bias:
            b_fold = f_P_x0.copy()
            # `ENS26` (`center_bias_folded_pruning_ball_bound`): `3 R sqrt(lam_d lam_kr) rho`
            eps_prune_local = 3.0 * R_sat * sqrt_dkr * rho
        else:
            # Without center-bias folding, offset `||F_P(x0)||_2` remains even at `rho = 0` (`ENS28`)!
            eps_prune_local = float(np.linalg.norm(f_P_x0)) + 3.0 * R_sat * sqrt_dkr * rho
    else:
        eps_prune_global = 0.0
        eps_prune_local = 0.0

    Wg_K = Wg_abs[kept_idx]
    Wu_K = Wu_abs[kept_idx]
    Cd_K = C_down[:, kept_idx]
    op_Cd_K = float(np.linalg.norm(Cd_K, ord=2)) * (1.0 + 1e-12)

    # Residual skip readout `U_r @ x` can also be routed through `Q` if `U_r` rows are included in anchors!
    anchors_list = []
    if include_anchor_in_subspace:
        anchors_list.append(c0[None, :])
    if include_residual_readout:
        anchors_list.append(U_r)
    if anchors_list:
        Q_basis = _build_anchor_augmented_orthonormal_basis(
            np.vstack(anchors_list),
            np.vstack([Wg_K, Wu_K]),
            r,
        )
    else:
        _u, _s, Vt = np.linalg.svd(np.vstack([Wg_K, Wu_K]), full_matrices=False)
        Q_basis = Vt[:r].copy()

    Wg_Q = Wg_K @ Q_basis.T
    Wu_Q = Wu_K @ Q_basis.T
    Wg_perp = Wg_K - (Wg_Q @ Q_basis)
    Wu_perp = Wu_K - (Wu_Q @ Q_basis)

    # `ENS27` (`anchor_subspace_orth_residual_le_radius`) + `ENS22` (`swiglu_subspace_truncation_sq_bound`)
    # When `c0 in span(Q)`, `||(I - Q^T Q) x_tilde(x)||_2 <= rho` for all `x in closedBall(c0, r0)`!
    c0_orth_res = float(np.linalg.norm(x0 - Q_basis.T @ (Q_basis @ x0)))
    orth_bound = rho + c0_orth_res  # equals `rho` (up to ~1e-15) when `include_anchor_in_subspace=True`!

    g_max_ball = np.abs(Wg_K @ x0) + np.linalg.norm(Wg_K, axis=1) * rho
    uQ_max_ball = np.abs(Wg_Q @ (Q_basis @ x0) * 0.0 + Wu_Q @ (Q_basis @ x0)) + np.linalg.norm(Wu_Q, axis=1) * rho
    svd_row_local = (
        g_max_ball * (np.linalg.norm(Wu_perp, axis=1) * orth_bound)
        + 2.0 * (np.linalg.norm(Wg_perp, axis=1) * orth_bound) * uQ_max_ball
    )
    eps_svd_local = float(op_Cd_K * np.linalg.norm(svd_row_local))

    svd_row_global = float(D) * (
        np.linalg.norm(Wg_K, axis=1) * np.linalg.norm(Wu_perp, axis=1)
        + 2.0 * np.linalg.norm(Wg_perp, axis=1) * np.linalg.norm(Wu_Q, axis=1)
    )
    eps_svd_global = float(op_Cd_K * np.linalg.norm(svd_row_global))

    # Materialize `(r + 1)`-width `Binary32` micro-net with folded center bias `b_eff = b_base + b_fold`
    ratio = float(D) / float(r + 1)
    eps_comp = ratio * float(rms_eps)
    gain_comp = math.sqrt(ratio)
    Wg_micro = np.hstack([Wg_Q, np.zeros((k_keep, 1), dtype=np.float64)]).astype(np.float32)
    Wu_micro = np.hstack([Wu_Q, np.zeros((k_keep, 1), dtype=np.float64)]).astype(np.float32)

    max_act_local = max(
        1e-3,
        float(np.max((np.abs(Wg_Q @ (Q_basis @ x0)) + np.linalg.norm(Wg_Q, axis=1) * rho) * uQ_max_ball) + 1e-6),
    )
    b_total = b_base + b_fold
    head_mat = materialize_optimal_b32_classifier(Cd_K, b_total, box_bound_B=max_act_local)
    clf_b32 = head_mat["classifier"]

    norm_x_tilde_ball = min(R_sat, float(np.linalg.norm(x0)) + rho)
    dq_gu = float(
        max(
            np.max(np.abs(Wg_micro.astype(np.float64)[:, :r] - Wg_Q)),
            np.max(np.abs(Wu_micro.astype(np.float64)[:, :r] - Wu_Q)),
        )
    )
    eps_b32_hidden = float(
        op_Cd_K
        * (norm_x_tilde_ball ** 2)
        * math.sqrt(float(r + 1))
        * dq_gu
        * float(np.linalg.norm(np.linalg.norm(Wg_Q, axis=1) + 2.0 * np.linalg.norm(Wu_Q, axis=1)))
        + 16.0 * U_FP32 * op_Cd_K * max_act_local * math.sqrt(float(k_keep))
    )
    eps_b32_local = float(head_mat["error_envelope_fp32"] + eps_b32_hidden)
    eps_total_local = float(eps_prune_local + eps_svd_local + eps_b32_local)
    eps_total_global = float(eps_prune_global + eps_svd_global + eps_b32_local)

    micronet = StandaloneBinary32SubcircuitMicroNet(
        Q_basis=Q_basis,
        ambient_dim_D=D,
        subspace_rank_r=r,
        rms_eps_comp_b32=eps_comp,
        rms_gain_comp_b32=gain_comp,
        W_gate_micro_b32=Wg_micro,
        W_up_micro_b32=Wu_micro,
        readout_clf_b32=clf_b32,
    )

    def forward_source(x: np.ndarray) -> np.ndarray:
        xv = np.asarray(x, dtype=np.float64).ravel()
        rms = math.sqrt(float(rms_eps) + float(np.dot(xv, xv)) / float(D))
        xn = (xv / rms) * gamma
        act = _silu_f64(Wg @ xn) * (Wu @ xn)
        out = C_down @ act + b_base
        if include_residual_readout:
            out = out + (U_r @ xv)
        return out

    def forward_micro(x: np.ndarray) -> np.ndarray:
        xv = np.asarray(x, dtype=np.float64).ravel()
        out = micronet.forward_micro_b32(xv)
        if include_residual_readout:
            # Residual skip evaluated strictly through compressed `r`-coordinates `(U_r Q^T) (Q x)`!
            c_sub = (Q_basis @ xv).astype(np.float32)
            U_sub32 = (U_r @ Q_basis.T).astype(np.float32)
            out = out + (U_sub32 @ c_sub).astype(np.float64)
        return out

    # Local source Lipschitz constant `L_src_ball` via `CH3` Khatri-Rao Jacobian (`3 R sqrt(lam_d lam_kr)`)!
    lam_kr_all = _khatri_rao_lam_upper_bound(Wg_abs, Wu_abs)
    op_Cd_all = float(np.linalg.norm(C_down, ord=2)) * (1.0 + 1e-12)
    L_mlp_ball = 3.0 * R_sat * op_Cd_all * math.sqrt(lam_kr_all) * L_rms_local
    if include_residual_readout:
        L_mlp_ball += float(np.linalg.norm(U_r, ord=2))
        # Account for residual skip subspace residual if `U_r` not fully inside `Q_basis`
        U_perp_norm = float(np.linalg.norm(U_r - (U_r @ Q_basis.T) @ Q_basis, ord=2))
        eps_svd_local += U_perp_norm * (float(np.linalg.norm(c0 - Q_basis.T @ (Q_basis @ c0))) + r0)
        eps_total_local = float(eps_prune_local + eps_svd_local + eps_b32_local)

    sc_center = forward_source(c0)
    y_win = int(np.argmax(sc_center))
    rivals = [float(sc_center[c]) for c in range(num_classes) if c != y_win]
    raw_center_margin = float(sc_center[y_win] - max(rivals)) if rivals else float(sc_center[y_win])
    eta_star = raw_center_margin - 2.0 * L_mlp_ball * r0
    is_deciding = bool(eta_star > 0.0 and (2.0 * eps_total_local) < eta_star)

    cert_obj = None
    if is_deciding:
        cert_obj = decide(
            kind="native-class-enclosure",
            theorem="AlgebraicInference.Geometry.LocalizedBallFoldingAndBilinearBounds.center_bias_folded_pruning_ball_bound",
            emitted={
                "local_net_clearance": Fraction(eta_star - 2.0 * eps_total_local),
                "global_vs_local_tightening": Fraction(max(eps_total_global, 1e-12) / max(eps_total_local, 1e-12)),
            },
            claims=(
                ("localized prompt-ball margin clearance positive (deciding)", "local_net_clearance", ">", 0),
                ("localized folding strictly tightens global outer ceiling", "global_vs_local_tightening", ">", 1),
            ),
        )

    return {
        "status": "CERTIFIED_DECIDING_LOCAL_BALL" if is_deciding else "OUTER_UNDECIDED_BALL",
        "is_deciding": is_deciding,
        "micronet": micronet,
        "forward_source": forward_source,
        "forward_micro": forward_micro,
        "kept_idx": kept_idx,
        "pruned_idx": pruned_idx,
        "b_fold": b_fold,
        "winner_class": y_win,
        "raw_center_margin": raw_center_margin,
        "L_src_ball": L_mlp_ball,
        "eta_star": eta_star,
        "rho_normalized": rho,
        "c0_orth_residual": c0_orth_res,
        "eps_prune_local": eps_prune_local,
        "eps_svd_local": eps_svd_local,
        "eps_b32_local": eps_b32_local,
        "eps_total_local": eps_total_local,
        "eps_prune_global_ens25": eps_prune_global,
        "eps_svd_global": eps_svd_global,
        "eps_total_global_outer": eps_total_global,
        "global_over_local_ratio": float(eps_total_global / max(eps_total_local, 1e-15)),
        "certificate": cert_obj,
    }


# =============================================================================
# 2. Whole-Block (`Pre-RMSNorm + GQA + Residual + Pre-RMSNorm + SwiGLU + Residual + Softmax-Quotient`)
#    Standalone `Binary32` Micro-Net Decompiler (`ENS29-ENS32`)
# =============================================================================


def _apply_rope_split_half(vec: np.ndarray, pos: int, rope_theta: float = 10000.0) -> np.ndarray:
    """Apply HuggingFace Llama/SmolLM2/Qwen2 split-half RoPE rotation to `(..., d_h)`."""
    arr = np.asarray(vec, dtype=np.float64)
    d_h = arr.shape[-1]
    _require(d_h % 2 == 0, f"RoPE head_dim must be even, got {d_h}")
    half = d_h // 2
    idx = np.arange(0, half, dtype=np.float64)
    inv_freq = float(rope_theta) ** (-2.0 * idx / float(d_h))
    angles = float(pos) * inv_freq
    c = np.cos(angles)
    s = np.sin(angles)
    x1 = arr[..., :half]
    x2 = arr[..., half:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


def _rmsnorm_vec(x: np.ndarray, gamma: np.ndarray, eps: float) -> np.ndarray:
    xv = np.asarray(x, dtype=np.float64)
    D = xv.shape[-1]
    rms = np.sqrt(float(eps) + np.sum(xv * xv, axis=-1, keepdims=True) / float(D))
    return (xv / rms) * gamma


@dataclass(frozen=True)
class WholeBlockBinary32MicroNet:
    """Standalone two-stage (`GQA Attention + SwiGLU MLP + Softmax-Quotient`) `Binary32` micro-net (`ENS29-ENS32`)."""

    ambient_dim_D: int
    # Stage 1: `(r_attn + 1)`-width `RMSNorm` + kept GQA heads (`ENS29-ENS30`)
    Q_attn: np.ndarray  # (r_attn, D)
    r_attn: int
    attn_eps_comp_b32: float
    attn_gain_comp_b32: float
    kept_heads: tuple[int, ...]
    num_heads_total: int
    num_kv_groups: int
    head_dim: int
    rope_theta: float
    query_pos: int
    # Per kept head projected weights in `(r_attn + 1)` micro coordinates (`float32`, last col == 0)
    W_q_micro_b32: np.ndarray  # (H_keep, d_h, r_attn + 1)
    b_q_kept_b32: np.ndarray  # (H_keep, d_h)
    W_k_micro_b32: np.ndarray  # (H_keep, d_h, r_attn + 1)
    b_k_kept_b32: np.ndarray  # (H_keep, d_h)
    W_v_micro_b32: np.ndarray  # (H_keep, d_h, r_attn + 1)
    b_v_kept_b32: np.ndarray  # (H_keep, d_h)
    W_o_kept_b32: np.ndarray  # (H_keep, D, d_h)
    ctx_keys_rot_b32: np.ndarray  # (H_keep, T_ctx, d_h) cached prefix RoPE keys
    ctx_vals_b32: np.ndarray  # (H_keep, T_ctx, d_h) cached prefix values
    b_attn_fold_b32: np.ndarray  # (D,) folded pruned-head center bias
    # Stage 2: `(r_mlp + 1)`-width `RMSNorm + SwiGLU` + Softmax-quotient `kappa = 1` readout (`ENS31-ENS32`)
    Q_mlp: np.ndarray  # (r_mlp, D)
    r_mlp: int
    mlp_eps_comp_b32: float
    mlp_gain_comp_b32: float
    W_gate_micro_b32: np.ndarray  # (k_keep, r_mlp + 1)
    W_up_micro_b32: np.ndarray  # (k_keep, r_mlp + 1)
    W_down_kept_b32: np.ndarray  # (D, k_keep)
    b_mlp_fold_b32: np.ndarray  # (D,) folded pruned-neuron center bias
    quotient_head_b32: MaterializedBinary32LinearClassifier  # `kappa = 1` Hahn-Jordan over `(W_U - mu)`!

    def forward_stage1_attn_b32(self, h_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate Stage-1 `(r_attn + 1)`-width `RMSNorm` + GQA Attention + Residual in `Binary32`."""
        hv = np.asarray(h_in, dtype=np.float64).ravel()
        c_a = self.Q_attn @ hv
        orth_a = float(np.linalg.norm(hv - self.Q_attn.T @ c_a))
        z_a32 = np.concatenate([c_a, np.array([orth_a], dtype=np.float64)]).astype(np.float32)

        eps32 = np.float32(self.attn_eps_comp_b32)
        gain32 = np.float32(self.attn_gain_comp_b32)
        rms32 = np.float32(math.sqrt(float(eps32 + np.mean(z_a32 * z_a32))))
        zn_a32 = (gain32 * z_a32) / rms32

        attn_write32 = self.b_attn_fold_b32.astype(np.float32).copy()
        scale = np.float32(1.0 / math.sqrt(float(self.head_dim)))
        qk_scores_last: list[np.ndarray] = []

        for idx_k in range(len(self.kept_heads)):
            q_raw = (self.W_q_micro_b32[idx_k] @ zn_a32 + self.b_q_kept_b32[idx_k]).astype(np.float64)
            k_self_raw = (self.W_k_micro_b32[idx_k] @ zn_a32 + self.b_k_kept_b32[idx_k]).astype(np.float64)
            v_self = (self.W_v_micro_b32[idx_k] @ zn_a32 + self.b_v_kept_b32[idx_k]).astype(np.float32)

            q_rot32 = _apply_rope_split_half(q_raw, self.query_pos, self.rope_theta).astype(np.float32)
            k_self_rot32 = _apply_rope_split_half(k_self_raw, self.query_pos, self.rope_theta).astype(np.float32)

            if self.ctx_keys_rot_b32.shape[1] > 0:
                all_k32 = np.vstack([self.ctx_keys_rot_b32[idx_k], k_self_rot32[None, :]])
                all_v32 = np.vstack([self.ctx_vals_b32[idx_k], v_self[None, :]])
            else:
                all_k32 = k_self_rot32[None, :]
                all_v32 = v_self[None, :]

            scores32 = (all_k32 @ q_rot32) * scale
            qk_scores_last.append(scores32.astype(np.float64))
            s_shift = scores32 - np.max(scores32)
            probs32 = np.exp(s_shift) / np.sum(np.exp(s_shift))
            head_ctx32 = probs32 @ all_v32
            attn_write32 = attn_write32 + (self.W_o_kept_b32[idx_k] @ head_ctx32)

        h_mid = (hv.astype(np.float32) + attn_write32).astype(np.float64)
        return h_mid, np.array(qk_scores_last, dtype=np.float64)

    def forward_block_b32(self, h_in: np.ndarray) -> np.ndarray:
        """Evaluate complete two-stage whole-block micro-net -> Softmax-quotient logits in `Binary32`."""
        h_mid, _ = self.forward_stage1_attn_b32(h_in)
        c_m = self.Q_mlp @ h_mid
        orth_m = float(np.linalg.norm(h_mid - self.Q_mlp.T @ c_m))
        z_m32 = np.concatenate([c_m, np.array([orth_m], dtype=np.float64)]).astype(np.float32)

        eps32 = np.float32(self.mlp_eps_comp_b32)
        gain32 = np.float32(self.mlp_gain_comp_b32)
        rms32 = np.float32(math.sqrt(float(eps32 + np.mean(z_m32 * z_m32))))
        zn_m32 = (gain32 * z_m32) / rms32

        g32 = self.W_gate_micro_b32 @ zn_m32
        sig32 = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(g32, np.float32(-60.0), np.float32(60.0))))
        act32 = (g32 * sig32) * (self.W_up_micro_b32 @ zn_m32)
        mlp_write32 = (self.W_down_kept_b32 @ act32) + self.b_mlp_fold_b32.astype(np.float32)
        h_out32 = h_mid.astype(np.float32) + mlp_write32
        return self.quotient_head_b32.evaluate_rounded(h_out32, order="pairwise", fmt="fp32")


def decompile_whole_decoder_block_to_b32_micronet(
    attn_norm_gamma: np.ndarray,
    W_q: np.ndarray,
    W_k: np.ndarray,
    W_v: np.ndarray,
    W_o: np.ndarray,
    mlp_norm_gamma: np.ndarray,
    W_gate: np.ndarray,
    W_up: np.ndarray,
    W_down: np.ndarray,
    W_unembed_candidates: np.ndarray,
    *,
    b_q: np.ndarray | None = None,
    b_k: np.ndarray | None = None,
    b_v: np.ndarray | None = None,
    prefix_context_states: np.ndarray | None = None,
    num_heads: int,
    num_kv_groups: int,
    rms_eps: float = 1e-5,
    rope_theta: float = 10000.0,
    keep_heads: int | None = None,
    r_attn: int = 24,
    keep_mlp_neurons: int = 64,
    r_mlp: int = 24,
    fold_pruned_heads_center: bool = True,
    cover_centers: np.ndarray | None = None,
    cover_radii: np.ndarray | None = None,
) -> dict[str, Any]:
    """Decompile a full `GQA + SwiGLU + Softmax-Quotient` decoder block to a certified `Binary32` micro-net (`ENS29-ENS32`)."""
    g_a = np.asarray(attn_norm_gamma, dtype=np.float64).ravel()
    Wq = np.asarray(W_q, dtype=np.float64)
    Wk = np.asarray(W_k, dtype=np.float64)
    Wv = np.asarray(W_v, dtype=np.float64)
    Wo = np.asarray(W_o, dtype=np.float64)
    g_m = np.asarray(mlp_norm_gamma, dtype=np.float64).ravel()
    Wg = np.asarray(W_gate, dtype=np.float64)
    Wu = np.asarray(W_up, dtype=np.float64)
    Wd = np.asarray(W_down, dtype=np.float64)
    W_U_raw = np.atleast_2d(np.asarray(W_unembed_candidates, dtype=np.float64))

    D = g_a.size
    H = int(num_heads)
    G = int(num_kv_groups)
    _require(H >= 1 and G >= 1 and H % G == 0, f"Invalid GQA heads/groups H={H}, G={G}")
    group_rep = H // G
    d_h = Wq.shape[0] // H
    k_tot = Wg.shape[0]
    num_classes = W_U_raw.shape[0]
    _require(
        Wq.shape == (H * d_h, D) and Wk.shape == (G * d_h, D) and Wv.shape == (G * d_h, D)
        and Wo.shape == (D, H * d_h) and g_m.shape == (D,) and Wg.shape == (k_tot, D)
        and Wu.shape == (k_tot, D) and Wd.shape == (D, k_tot) and W_U_raw.shape == (num_classes, D),
        "Whole-block tensor shape mismatch",
    )

    bq_vec = np.zeros(H * d_h, dtype=np.float64) if b_q is None else np.asarray(b_q, dtype=np.float64).ravel()
    bk_vec = np.zeros(G * d_h, dtype=np.float64) if b_k is None else np.asarray(b_k, dtype=np.float64).ravel()
    bv_vec = np.zeros(G * d_h, dtype=np.float64) if b_v is None else np.asarray(b_v, dtype=np.float64).ravel()

    ctx = np.zeros((0, D), dtype=np.float64) if prefix_context_states is None else np.atleast_2d(np.asarray(prefix_context_states, dtype=np.float64))
    T_ctx = ctx.shape[0]
    query_pos = T_ctx

    # Softmax-quotient common-mode centering (`ENS31`: `whole_block_residual_softmax_quotient_margin_eq`)
    mu_common = np.mean(W_U_raw, axis=0)
    W_U_quot = W_U_raw - mu_common[None, :]

    # Precompute prefix context normalized keys & values
    if T_ctx > 0:
        ctx_norm = _rmsnorm_vec(ctx, g_a, rms_eps)  # (T_ctx, D)
    else:
        ctx_norm = np.zeros((0, D), dtype=np.float64)

    def forward_ambient_attn(h_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hv = np.asarray(h_in, dtype=np.float64).ravel()
        hn = _rmsnorm_vec(hv, g_a, rms_eps)
        attn_out = np.zeros(D, dtype=np.float64)
        qk_all: list[np.ndarray] = []
        scale = 1.0 / math.sqrt(float(d_h))
        for h_i in range(H):
            g_i = h_i // group_rep
            Wq_h = Wq[h_i * d_h : (h_i + 1) * d_h]
            bq_h = bq_vec[h_i * d_h : (h_i + 1) * d_h]
            Wk_g = Wk[g_i * d_h : (g_i + 1) * d_h]
            bk_g = bk_vec[g_i * d_h : (g_i + 1) * d_h]
            Wv_g = Wv[g_i * d_h : (g_i + 1) * d_h]
            bv_g = bv_vec[g_i * d_h : (g_i + 1) * d_h]
            Wo_h = Wo[:, h_i * d_h : (h_i + 1) * d_h]

            q_rot = _apply_rope_split_half(Wq_h @ hn + bq_h, query_pos, rope_theta)
            k_self_rot = _apply_rope_split_half(Wk_g @ hn + bk_g, query_pos, rope_theta)
            v_self = Wv_g @ hn + bv_g

            if T_ctx > 0:
                k_ctx = np.stack(
                    [_apply_rope_split_half(Wk_g @ ctx_norm[t] + bk_g, t, rope_theta) for t in range(T_ctx)],
                    axis=0,
                )
                v_ctx = (ctx_norm @ Wv_g.T) + bv_g[None, :]
                all_k = np.vstack([k_ctx, k_self_rot[None, :]])
                all_v = np.vstack([v_ctx, v_self[None, :]])
            else:
                all_k = k_self_rot[None, :]
                all_v = v_self[None, :]

            scores = (all_k @ q_rot) * scale
            qk_all.append(scores)
            s_shift = scores - np.max(scores)
            probs = np.exp(s_shift) / np.sum(np.exp(s_shift))
            attn_out = attn_out + Wo_h @ (probs @ all_v)
        return hv + attn_out, np.array(qk_all, dtype=np.float64)

    def forward_ambient_mlp(h_mid: np.ndarray) -> np.ndarray:
        hm = np.asarray(h_mid, dtype=np.float64).ravel()
        mn = _rmsnorm_vec(hm, g_m, rms_eps)
        act = _silu_f64(Wg @ mn) * (Wu @ mn)
        return hm + (Wd @ act)

    def forward_ambient_raw_logits(h_in: np.ndarray) -> np.ndarray:
        h_mid, _ = forward_ambient_attn(h_in)
        h_out = forward_ambient_mlp(h_mid)
        return W_U_raw @ h_out

    def forward_ambient_quotient_logits(h_in: np.ndarray) -> np.ndarray:
        h_mid, _ = forward_ambient_attn(h_in)
        h_out = forward_ambient_mlp(h_mid)
        return W_U_quot @ h_out

    # Determine anchor center(s) for Stage 1 & Stage 2 subspaces
    if cover_centers is not None and cover_radii is not None:
        centers = np.atleast_2d(np.asarray(cover_centers, dtype=np.float64))
        radii = np.asarray(cover_radii, dtype=np.float64).ravel()
    else:
        rng = np.random.default_rng(20261203)
        centers = rng.standard_normal((1, D))
        centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * math.sqrt(float(D))
        radii = np.array([1e-4], dtype=np.float64)

    c_ref = centers[0]
    r_max = float(np.max(radii))
    R_sat = math.sqrt(float(D))

    # Stage 1: Rank GQA heads by convex simplex write bound `M_h` (`ENS29`)
    Wq_abs = Wq * g_a[None, :]
    Wk_abs = Wk * g_a[None, :]
    Wv_abs = Wv * g_a[None, :]

    head_M_bounds = np.zeros(H, dtype=np.float64)
    for h_i in range(H):
        g_i = h_i // group_rep
        Wv_g_abs = Wv_abs[g_i * d_h : (g_i + 1) * d_h]
        bv_g = bv_vec[g_i * d_h : (g_i + 1) * d_h]
        Wo_h = Wo[:, h_i * d_h : (h_i + 1) * d_h]
        OV_h = Wo_h @ Wv_g_abs
        m_self = float(np.linalg.norm(OV_h, ord=2)) * R_sat + float(np.linalg.norm(Wo_h @ bv_g))
        if T_ctx > 0:
            v_ctx = (ctx_norm @ Wv[g_i * d_h : (g_i + 1) * d_h].T) + bv_g[None, :]
            m_ctx = float(np.max(np.linalg.norm(v_ctx @ Wo_h.T, axis=1)))
            head_M_bounds[h_i] = max(m_self, m_ctx) * (1.0 + 1e-12)
        else:
            head_M_bounds[h_i] = m_self * (1.0 + 1e-12)

    H_keep = H if keep_heads is None else min(max(1, int(keep_heads)), H)
    head_order = np.argsort(head_M_bounds)[::-1]
    kept_heads_arr = np.sort(head_order[:H_keep])
    pruned_heads_arr = np.sort(head_order[H_keep:])

    # `ENS29` (`gqa_attention_simplex_head_pruning_bound`): global simplex bound `sum_{h in H_p} M_h`
    eps_attn_simplex_ens29 = float(np.sum(head_M_bounds[pruned_heads_arr])) if pruned_heads_arr.size > 0 else 0.0

    # Fold pruned heads' center write at `c_ref` if requested
    b_attn_fold = np.zeros(D, dtype=np.float64)
    if pruned_heads_arr.size > 0 and fold_pruned_heads_center:
        hn_ref = _rmsnorm_vec(c_ref, g_a, rms_eps)
        scale = 1.0 / math.sqrt(float(d_h))
        for h_i in pruned_heads_arr:
            g_i = int(h_i) // group_rep
            Wq_h = Wq[h_i * d_h : (h_i + 1) * d_h]
            bq_h = bq_vec[h_i * d_h : (h_i + 1) * d_h]
            Wk_g = Wk[g_i * d_h : (g_i + 1) * d_h]
            bk_g = bk_vec[g_i * d_h : (g_i + 1) * d_h]
            Wv_g = Wv[g_i * d_h : (g_i + 1) * d_h]
            bv_g = bv_vec[g_i * d_h : (g_i + 1) * d_h]
            Wo_h = Wo[:, h_i * d_h : (h_i + 1) * d_h]
            q_rot = _apply_rope_split_half(Wq_h @ hn_ref + bq_h, query_pos, rope_theta)
            k_self_rot = _apply_rope_split_half(Wk_g @ hn_ref + bk_g, query_pos, rope_theta)
            v_self = Wv_g @ hn_ref + bv_g
            if T_ctx > 0:
                k_ctx = np.stack(
                    [_apply_rope_split_half(Wk_g @ ctx_norm[t] + bk_g, t, rope_theta) for t in range(T_ctx)],
                    axis=0,
                )
                v_ctx = (ctx_norm @ Wv_g.T) + bv_g[None, :]
                all_k = np.vstack([k_ctx, k_self_rot[None, :]])
                all_v = np.vstack([v_ctx, v_self[None, :]])
            else:
                all_k = k_self_rot[None, :]
                all_v = v_self[None, :]
            scores = (all_k @ q_rot) * scale
            s_shift = scores - np.max(scores)
            probs = np.exp(s_shift) / np.sum(np.exp(s_shift))
            b_attn_fold = b_attn_fold + Wo_h @ (probs @ all_v)

    # Build `(r_attn + 1)`-width `RMSNorm` subspace `Q_attn` containing all cover centers (`ENS27` + `ENS30`)
    qkv_kept_rows: list[np.ndarray] = []
    for h_i in kept_heads_arr:
        g_i = int(h_i) // group_rep
        qkv_kept_rows.append(Wq_abs[h_i * d_h : (h_i + 1) * d_h])
        qkv_kept_rows.append(Wk_abs[g_i * d_h : (g_i + 1) * d_h])
        qkv_kept_rows.append(Wv_abs[g_i * d_h : (g_i + 1) * d_h])
    Q_attn = _build_anchor_augmented_orthonormal_basis(centers, np.vstack(qkv_kept_rows), r_attn)
    r_a = Q_attn.shape[0]
    ratio_a = float(D) / float(r_a + 1)

    # Stage 1 analytical bound `eta_attn` on cover balls
    min_clear_a = min(
        max(float(np.linalg.norm(centers[i])) - float(radii[i]), math.sqrt(float(D) * float(rms_eps)))
        for i in range(centers.shape[0])
    )
    L_rms_a = R_sat / min_clear_a
    max_c_a_dist = max(float(np.linalg.norm(centers[i] - c_ref)) for i in range(centers.shape[0]))
    rho_a = L_rms_a * (max_c_a_dist + r_max)
    x_a_ref = c_ref / math.sqrt(float(rms_eps) + float(np.dot(c_ref, c_ref)) / float(D))
    max_c_a_orth = max(
        float(np.linalg.norm(
            (centers[i] / math.sqrt(float(rms_eps) + float(np.dot(centers[i], centers[i])) / float(D)))
            - Q_attn.T @ (Q_attn @ (centers[i] / math.sqrt(float(rms_eps) + float(np.dot(centers[i], centers[i])) / float(D))))
        ))
        for i in range(centers.shape[0])
    )
    orth_a_bound = (L_rms_a * r_max) + max_c_a_orth

    Wq_micro_list, bq_list = [], []
    Wk_micro_list, bk_list = [], []
    Wv_micro_list, bv_list = [], []
    Wo_kept_list = []
    ctx_k_list, ctx_v_list = [], []

    kept_set = {int(x) for x in kept_heads_arr}
    L_attn_heads_total = 0.0
    L_attn_pruned = 0.0
    eta_attn_svd = 0.0
    sum_M_kept_ball = 0.0

    for h_i in range(H):
        g_i = h_i // group_rep
        Wq_h = Wq_abs[h_i * d_h : (h_i + 1) * d_h]
        bq_h = bq_vec[h_i * d_h : (h_i + 1) * d_h]
        Wk_g = Wk_abs[g_i * d_h : (g_i + 1) * d_h]
        bk_g = bk_vec[g_i * d_h : (g_i + 1) * d_h]
        Wv_g = Wv_abs[g_i * d_h : (g_i + 1) * d_h]
        bv_g = bv_vec[g_i * d_h : (g_i + 1) * d_h]
        Wo_h = Wo[:, h_i * d_h : (h_i + 1) * d_h]

        op_Wo_Wv = float(np.linalg.norm(Wo_h @ Wv_g, ord=2))
        op_Wq = float(np.linalg.norm(Wq_h, ord=2))
        op_Wk = float(np.linalg.norm(Wk_g, ord=2))

        v_self_ref = Wo_h @ (Wv_g @ x_a_ref + bv_g)
        m_self_ball = float(np.linalg.norm(v_self_ref)) + op_Wo_Wv * rho_a
        q_norm_ball = float(np.linalg.norm(Wq_h @ x_a_ref + bq_h)) + op_Wq * rho_a
        k_self_ball = float(np.linalg.norm(Wk_g @ x_a_ref + bk_g)) + op_Wk * rho_a

        if T_ctx > 0:
            Wk_raw_g = Wk[g_i * d_h : (g_i + 1) * d_h]
            Wv_raw_g = Wv[g_i * d_h : (g_i + 1) * d_h]
            k_ctx_f64 = np.stack(
                [_apply_rope_split_half(Wk_raw_g @ ctx_norm[t] + bk_g, t, rope_theta) for t in range(T_ctx)],
                axis=0,
            )
            v_ctx_f64 = (ctx_norm @ Wv_raw_g.T) + bv_g[None, :]
            m_ctx_ball = float(np.max(np.linalg.norm(v_ctx_f64 @ Wo_h.T, axis=1)))
            k_ctx_max = float(np.max(np.linalg.norm(k_ctx_f64, axis=1)))
        else:
            k_ctx_f64 = np.zeros((0, d_h), dtype=np.float64)
            v_ctx_f64 = np.zeros((0, d_h), dtype=np.float64)
            m_ctx_ball = 0.0
            k_ctx_max = 0.0

        M_h_ball = max(m_self_ball, m_ctx_ball) * (1.0 + 1e-12)
        k_max_ball = max(k_ctx_max, k_self_ball)
        L_score_h = max(k_ctx_max * op_Wq, k_self_ball * op_Wq + q_norm_ball * op_Wk) / math.sqrt(float(d_h))
        lh = (op_Wo_Wv + M_h_ball * L_score_h) * L_rms_a
        L_attn_heads_total += lh

        if h_i not in kept_set:
            L_attn_pruned += lh
            continue

        sum_M_kept_ball += M_h_ball
        Wq_sub = Wq_h @ Q_attn.T
        Wk_sub = Wk_g @ Q_attn.T
        Wv_sub = Wv_g @ Q_attn.T

        op_Wo_Wv_perp = float(np.linalg.norm(Wo_h @ (Wv_g - Wv_sub @ Q_attn), ord=2))
        op_Wq_perp = float(np.linalg.norm(Wq_h - Wq_sub @ Q_attn, ord=2))
        op_Wk_perp = float(np.linalg.norm(Wk_g - Wk_sub @ Q_attn, ord=2))
        ds_svd = (k_max_ball * op_Wq_perp + q_norm_ball * op_Wk_perp) * orth_a_bound / math.sqrt(float(d_h))
        eta_attn_svd += op_Wo_Wv_perp * orth_a_bound + M_h_ball * ds_svd

        Wq_micro_list.append(np.hstack([Wq_sub, np.zeros((d_h, 1))]).astype(np.float32))
        bq_list.append(bq_h.astype(np.float32))
        Wk_micro_list.append(np.hstack([Wk_sub, np.zeros((d_h, 1))]).astype(np.float32))
        bk_list.append(bk_g.astype(np.float32))
        Wv_micro_list.append(np.hstack([Wv_sub, np.zeros((d_h, 1))]).astype(np.float32))
        bv_list.append(bv_g.astype(np.float32))
        Wo_kept_list.append(Wo_h.astype(np.float32))
        ctx_k_list.append(k_ctx_f64.astype(np.float32))
        ctx_v_list.append(v_ctx_f64.astype(np.float32))

    L_attn = 1.0 + L_attn_heads_total
    if pruned_heads_arr.size > 0:
        if fold_pruned_heads_center:
            eta_attn_prune = min(eps_attn_simplex_ens29, L_attn_pruned * (max_c_a_dist + r_max))
        else:
            eta_attn_prune = eps_attn_simplex_ens29
    else:
        eta_attn_prune = 0.0

    eta_attn_b32 = 32.0 * U_FP32 * (sum_M_kept_ball + float(np.linalg.norm(c_ref)) + 1.0)
    eta_attn = float(eta_attn_prune + eta_attn_svd + eta_attn_b32)

    # Forward centers through ambient Stage 1 (`ENS17` ball-tube propagation `c_mid = G_attn(c_i)`, `r_mid = L_attn * r_i + eta_attn`)
    mid_centers = np.stack([forward_ambient_attn(centers[i])[0] for i in range(centers.shape[0])], axis=0)
    mid_radii = L_attn * radii + eta_attn

    # Stage 2: Distill `Pre-RMSNorm + SwiGLU` around `mid_centers`
    Wg_m_abs = Wg * g_m[None, :]
    Wu_m_abs = Wu * g_m[None, :]
    xm_ref = mid_centers[0] / math.sqrt(float(rms_eps) + float(np.dot(mid_centers[0], mid_centers[0])) / float(D))
    k_keep_m = min(max(1, int(keep_mlp_neurons)), k_tot)

    mlp_score = (
        np.abs(_silu_f64(Wg_m_abs @ xm_ref) * (Wu_m_abs @ xm_ref)) * np.linalg.norm(Wd, axis=0)
        + 1e-3 * np.linalg.norm(Wg_m_abs, axis=1) * np.linalg.norm(Wu_m_abs, axis=1) * np.linalg.norm(Wd, axis=0)
    )
    m_order = np.argsort(mlp_score)[::-1]
    kept_m_idx = np.sort(m_order[:k_keep_m])
    pruned_m_idx = np.sort(m_order[k_keep_m:])

    min_clear_m = min(
        max(float(np.linalg.norm(mid_centers[i])) - float(mid_radii[i]), math.sqrt(float(D) * float(rms_eps)))
        for i in range(mid_centers.shape[0])
    )
    L_rms_m = R_sat / min_clear_m
    rho_m = L_rms_m * float(np.max(mid_radii))

    b_mlp_fold = np.zeros(D, dtype=np.float64)
    if pruned_m_idx.size > 0:
        Wg_mP = Wg_m_abs[pruned_m_idx]
        Wu_mP = Wu_m_abs[pruned_m_idx]
        Wd_P = Wd[:, pruned_m_idx]
        op_Wd_P = float(np.linalg.norm(Wd_P, ord=2)) * (1.0 + 1e-12)
        lam_kr_mP = _khatri_rao_lam_upper_bound(Wg_mP, Wu_mP)
        f_mP_ref = Wd_P @ (_silu_f64(Wg_mP @ xm_ref) * (Wu_mP @ xm_ref))
        b_mlp_fold = f_mP_ref.copy()
        if mid_centers.shape[0] == 1:
            eta_mlp_prune = 3.0 * R_sat * op_Wd_P * math.sqrt(lam_kr_mP) * rho_m
        else:
            max_inter_center = max(
                float(np.linalg.norm(
                    (mid_centers[i] / math.sqrt(float(rms_eps) + float(np.dot(mid_centers[i], mid_centers[i])) / float(D))) - xm_ref
                ))
                for i in range(mid_centers.shape[0])
            )
            eta_mlp_prune = 3.0 * R_sat * op_Wd_P * math.sqrt(lam_kr_mP) * (max_inter_center + rho_m)
    else:
        eta_mlp_prune = 0.0

    Wg_mK = Wg_m_abs[kept_m_idx]
    Wu_mK = Wu_m_abs[kept_m_idx]
    Wd_K = Wd[:, kept_m_idx]
    op_Wd_K = float(np.linalg.norm(Wd_K, ord=2)) * (1.0 + 1e-12)

    Q_mlp = _build_anchor_augmented_orthonormal_basis(mid_centers, np.vstack([Wg_mK, Wu_mK]), r_mlp)
    r_m = Q_mlp.shape[0]
    ratio_m = float(D) / float(r_m + 1)
    Wg_mQ = Wg_mK @ Q_mlp.T
    Wu_mQ = Wu_mK @ Q_mlp.T
    Wg_m_perp = Wg_mK - Wg_mQ @ Q_mlp
    Wu_m_perp = Wu_mK - Wu_mQ @ Q_mlp

    max_cm_orth = max(
        float(np.linalg.norm(
            (mid_centers[i] / math.sqrt(float(rms_eps) + float(np.dot(mid_centers[i], mid_centers[i])) / float(D)))
            - Q_mlp.T @ (Q_mlp @ (mid_centers[i] / math.sqrt(float(rms_eps) + float(np.dot(mid_centers[i], mid_centers[i])) / float(D))))
        ))
        for i in range(mid_centers.shape[0])
    )
    max_inter_m = max(
        float(np.linalg.norm(
            (mid_centers[i] / math.sqrt(float(rms_eps) + float(np.dot(mid_centers[i], mid_centers[i])) / float(D))) - xm_ref
        ))
        for i in range(mid_centers.shape[0])
    )
    rad_xm_ball = max_inter_m + rho_m
    orth_m_bound = rho_m + max_cm_orth
    gm_max_ball = np.abs(Wg_mK @ xm_ref) + np.linalg.norm(Wg_mK, axis=1) * rad_xm_ball
    umQ_max_ball = np.abs(Wu_mQ @ (Q_mlp @ xm_ref)) + np.linalg.norm(Wu_mQ, axis=1) * rad_xm_ball
    svd_m_vec = (
        gm_max_ball * (np.linalg.norm(Wu_m_perp, axis=1) * orth_m_bound)
        + 2.0 * (np.linalg.norm(Wg_m_perp, axis=1) * orth_m_bound) * umQ_max_ball
    )
    eta_mlp_svd = float(op_Wd_K * np.linalg.norm(svd_m_vec))

    Wg_mlp_micro = np.hstack([Wg_mQ, np.zeros((k_keep_m, 1))]).astype(np.float32)
    Wu_mlp_micro = np.hstack([Wu_mQ, np.zeros((k_keep_m, 1))]).astype(np.float32)
    act_m_norm_ball = float(np.linalg.norm(gm_max_ball * umQ_max_ball)) + 1e-3
    eta_mlp_b32 = float(32.0 * U_FP32 * (op_Wd_K * act_m_norm_ball + float(np.linalg.norm(mid_centers[0])) + 1.0))
    eta_mlp = float(eta_mlp_prune + eta_mlp_svd + eta_mlp_b32)

    lam_kr_m_all = _khatri_rao_lam_upper_bound(Wg_m_abs, Wu_m_abs)
    L_mlp = 1.0 + 3.0 * R_sat * float(np.linalg.norm(Wd, ord=2)) * math.sqrt(lam_kr_m_all) * L_rms_m

    # Stage 3: Hahn-Jordan `kappa = 1` `Binary32` Softmax-Quotient Unembedding (`ENS31` + `ENS7`)
    out_centers = np.stack([forward_ambient_mlp(mid_centers[i]) for i in range(mid_centers.shape[0])], axis=0)
    max_h_out_coord = max(1.0, float(np.max(np.abs(out_centers)) + L_mlp * float(np.max(mid_radii)) + eta_mlp + 1.0))
    head_mat = materialize_optimal_b32_classifier(
        W_U_quot,
        np.zeros(num_classes, dtype=np.float64),
        box_bound_B=max_h_out_coord,
    )
    Delta_head = float(head_mat["error_envelope_fp32"])
    L_U = float(np.max(np.linalg.norm(W_U_quot, axis=1))) * (1.0 + 1e-12)

    wb_micronet = WholeBlockBinary32MicroNet(
        ambient_dim_D=D,
        Q_attn=Q_attn,
        r_attn=r_a,
        attn_eps_comp_b32=ratio_a * float(rms_eps),
        attn_gain_comp_b32=math.sqrt(ratio_a),
        kept_heads=tuple(int(h) for h in kept_heads_arr),
        num_heads_total=H,
        num_kv_groups=G,
        head_dim=d_h,
        rope_theta=float(rope_theta),
        query_pos=query_pos,
        W_q_micro_b32=np.stack(Wq_micro_list, axis=0),
        b_q_kept_b32=np.stack(bq_list, axis=0),
        W_k_micro_b32=np.stack(Wk_micro_list, axis=0),
        b_k_kept_b32=np.stack(bk_list, axis=0),
        W_v_micro_b32=np.stack(Wv_micro_list, axis=0),
        b_v_kept_b32=np.stack(bv_list, axis=0),
        W_o_kept_b32=np.stack(Wo_kept_list, axis=0),
        ctx_keys_rot_b32=np.stack(ctx_k_list, axis=0),
        ctx_vals_b32=np.stack(ctx_v_list, axis=0),
        b_attn_fold_b32=b_attn_fold.astype(np.float32),
        Q_mlp=Q_mlp,
        r_mlp=r_m,
        mlp_eps_comp_b32=ratio_m * float(rms_eps),
        mlp_gain_comp_b32=math.sqrt(ratio_m),
        W_gate_micro_b32=Wg_mlp_micro,
        W_up_micro_b32=Wu_mlp_micro,
        W_down_kept_b32=Wd_K.astype(np.float32),
        b_mlp_fold_b32=b_mlp_fold.astype(np.float32),
        quotient_head_b32=head_mat["classifier"],
    )

    # `ENS32`: Two-stage whole-block budget `L_U * (L_mlp * eta_attn + eta_mlp) + Delta_head < eta_star / 2`
    total_logit_drift_bound = L_U * (L_mlp * eta_attn + eta_mlp) + Delta_head
    L_block_logit = L_U * (L_mlp * L_attn)

    slacks: list[float] = []
    src_labels: list[int] = []
    micro_labels: list[int] = []
    for i in range(centers.shape[0]):
        sc_src = forward_ambient_quotient_logits(centers[i])
        sc_mic = wb_micronet.forward_block_b32(centers[i])
        yi = int(np.argmax(sc_src))
        src_labels.append(yi)
        micro_labels.append(int(np.argmax(sc_mic)))
        rivals = [float(sc_src[c]) for c in range(num_classes) if c != yi]
        margin_i = float(sc_src[yi] - max(rivals)) if rivals else float(sc_src[yi])
        slacks.append(margin_i - 2.0 * L_block_logit * float(radii[i]))

    eta_star = min(slacks)
    cover_certified = bool(eta_star > 0.0 and (2.0 * total_logit_drift_bound) < eta_star)

    # Cold-read Cech nerve homology (`ENS32b`: `whole_block_decompiled_micronet_betti_eq`)
    proj_dim = min(2, r_a)
    c_proj = centers @ Q_attn[:proj_dim].T
    lo_boxes = c_proj - radii[:, None] / math.sqrt(float(proj_dim))
    hi_boxes = c_proj + radii[:, None] / math.sqrt(float(proj_dim))
    betti_src: dict[int, tuple[int, ...]] = {}
    betti_micro: dict[int, tuple[int, ...]] = {}
    for y_cls in sorted(set(src_labels) | set(micro_labels)):
        idx_s = [i for i, y in enumerate(src_labels) if y == y_cls]
        idx_m = [i for i, y in enumerate(micro_labels) if y == y_cls]
        if idx_s:
            ns = cech_nerve_from_boxes(lo_boxes[idx_s], hi_boxes[idx_s], max_degree=2)
            betti_src[y_cls] = tuple(certify_cech_nerve_homology(ns, max_degree=2).betti_numbers)
        if idx_m:
            nm = cech_nerve_from_boxes(lo_boxes[idx_m], hi_boxes[idx_m], max_degree=2)
            betti_micro[y_cls] = tuple(certify_cech_nerve_homology(nm, max_degree=2).betti_numbers)
    betti_identical = (betti_src == betti_micro) and (src_labels == micro_labels)

    cert_obj = None
    ds_row = None
    if cover_certified and betti_identical:
        cert_obj = decide(
            kind="native-class-enclosure",
            theorem="AlgebraicInference.Compilers.WholeBlockGQASwiGLUMicroNet.whole_block_decompiled_micronet_isCertifiedCover",
            emitted={
                "whole_block_clearance": Fraction(eta_star - 2.0 * total_logit_drift_bound),
                "betti_mismatch": Fraction(0),
            },
            claims=(
                ("two-stage whole-block margin clearance positive", "whole_block_clearance", ">", 0),
                ("whole-block Cech nerve Betti mismatch zero", "betti_mismatch", "==", 0),
            ),
        )
        c_ref_ds = DS.ref_verdict(
            "c-whole-block-micronet",
            cert_obj,
            establishes="sufficient",
            role="whole-block-decompilation",
        )
        ds_row = DS.entry(
            name="decompiled-whole-block-gqa-swiglu-b32-micronet",
            kind="whole-block-micronet-decompilation",
            grain="functional",
            partition="two-stage-gqa-swiglu-softmax-quotient",
            subject={
                "ambient_dim": D,
                "r_attn_plus_1": r_a + 1,
                "r_mlp_plus_1": r_m + 1,
                "kept_heads": len(kept_heads_arr),
                "kept_mlp_neurons": k_keep_m,
            },
            source={"domain": "certified-ball-cover", "semantics": "IEEE-754 binary32"},
            admission={
                "grade": "sufficient",
                "statement": "Two-stage GQA + SwiGLU + Softmax-quotient Binary32 micro-net cover (whole_block_decompiled_micronet_isCertifiedCover) & direct projected Cech Betti match.",
                "certificates": ["c-whole-block-micronet"],
                "refusal_meaning": "Combined L_U*(L_mlp*eta_attn + eta_mlp) + Delta_head exceeded eta_star / 2.",
            },
            observable_state=[
                {
                    "consumer_class": "argmax-winner",
                    "consumer_kind": "choice",
                    "required_state": "two-stage-compressed-rmsnorm-gqa-swiglu",
                    "grade": "sufficient",
                    "certificates": ["c-whole-block-micronet"],
                }
            ],
            update_law={
                "kind": "static",
                "statement": "Stage-1 (r_attn+1) GQA + Residual -> Stage-2 (r_mlp+1) SwiGLU + Residual -> kappa=1 Softmax-quotient head.",
            },
            future_contract={
                "statement": "Preserves strict Softmax winner and simplicial Cech Betti numbers across cover.",
                "scope": "whole-decoder-block",
            },
            certificates=[c_ref_ds],
            arithmetic={"semantics": "binary32-rne"},
            nonclaims=[
                "Certificate is local to the declared prompt cover balls; outside the cover unlocalized pruning bounds revert to outer saturation."
            ],
            provenance={
                "producer": "whole_block_decompiler",
                "owner": "algebraic_inference.compilers.whole_block_decompiler",
                "date": "2026-12-03",
            },
        )
        ds_val = DS.validate(ds_row)
        _require(ds_val.holds, f"Whole-block datasheet validation failed: {ds_val.notes}")

    return {
        "status": "CERTIFIED_WHOLE_BLOCK_B32_MICRONET" if (cover_certified and betti_identical) else "DECOMPILED_WHOLE_BLOCK_MICRONET",
        "cover_certified": cover_certified,
        "betti_identical": betti_identical,
        "micronet": wb_micronet,
        "forward_ambient_attn": forward_ambient_attn,
        "forward_ambient_mlp": forward_ambient_mlp,
        "forward_ambient_raw_logits": forward_ambient_raw_logits,
        "forward_ambient_quotient_logits": forward_ambient_quotient_logits,
        "head_M_bounds": head_M_bounds,
        "eps_attn_simplex_ens29": eps_attn_simplex_ens29,
        "eta_attn": eta_attn,
        "eta_mlp": eta_mlp,
        "Delta_head": Delta_head,
        "L_attn": L_attn,
        "L_mlp": L_mlp,
        "L_U": L_U,
        "total_logit_drift_bound": total_logit_drift_bound,
        "eta_star": eta_star,
        "betti_source": betti_src,
        "betti_micronet": betti_micro,
        "certificate": cert_obj,
        "datasheet": ds_row,
    }


def decompile_hf_safetensors_whole_block(
    model_dir: str | Path,
    *,
    layer_idx: int = 0,
    candidate_token_ids: Sequence[int] = (10, 20, 30, 40),
    prefix_context_states: np.ndarray | None = None,
    keep_heads: int | None = None,
    r_attn: int = 24,
    keep_mlp_neurons: int = 64,
    r_mlp: int = 24,
    cover_centers: np.ndarray | None = None,
    cover_radii: np.ndarray | None = None,
) -> dict[str, Any]:
    """Read a real Llama/SmolLM2/Qwen2.5 `.safetensors` decoder block (including optional QKV biases) and decompile it."""
    root = Path(model_dir)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    num_heads = int(cfg["num_attention_heads"])
    num_kv_groups = int(cfg.get("num_key_value_heads", num_heads))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-5))
    rope_theta = float(cfg.get("rope_theta", 10000.0))

    reader = PureSafetensorsReader(root)
    pfx = f"model.layers.{int(layer_idx)}"
    g_a = reader.get_tensor(f"{pfx}.input_layernorm.weight")
    Wq = reader.get_tensor(f"{pfx}.self_attn.q_proj.weight")
    Wk = reader.get_tensor(f"{pfx}.self_attn.k_proj.weight")
    Wv = reader.get_tensor(f"{pfx}.self_attn.v_proj.weight")
    Wo = reader.get_tensor(f"{pfx}.self_attn.o_proj.weight")

    bq = reader.get_tensor(f"{pfx}.self_attn.q_proj.bias") if f"{pfx}.self_attn.q_proj.bias" in reader.shard_map else None
    bk = reader.get_tensor(f"{pfx}.self_attn.k_proj.bias") if f"{pfx}.self_attn.k_proj.bias" in reader.shard_map else None
    bv = reader.get_tensor(f"{pfx}.self_attn.v_proj.bias") if f"{pfx}.self_attn.v_proj.bias" in reader.shard_map else None

    g_m = reader.get_tensor(f"{pfx}.post_attention_layernorm.weight")
    Wg = reader.get_tensor(f"{pfx}.mlp.gate_proj.weight")
    Wu = reader.get_tensor(f"{pfx}.mlp.up_proj.weight")
    Wd = reader.get_tensor(f"{pfx}.mlp.down_proj.weight")

    head_name = "lm_head.weight" if "lm_head.weight" in reader.shard_map else "model.embed_tokens.weight"
    W_U_cand = reader.get_rows(head_name, [int(t) for t in candidate_token_ids])

    return decompile_whole_decoder_block_to_b32_micronet(
        g_a,
        Wq,
        Wk,
        Wv,
        Wo,
        g_m,
        Wg,
        Wu,
        Wd,
        W_U_cand,
        b_q=bq,
        b_k=bk,
        b_v=bv,
        prefix_context_states=prefix_context_states,
        num_heads=num_heads,
        num_kv_groups=num_kv_groups,
        rms_eps=rms_eps,
        rope_theta=rope_theta,
        keep_heads=keep_heads,
        r_attn=r_attn,
        keep_mlp_neurons=keep_mlp_neurons,
        r_mlp=r_mlp,
        cover_centers=cover_centers,
        cover_radii=cover_radii,
    )


# =============================================================================
# 3. Clean-Room Datasheet Edit & Dual Micro-Executable / Host Slot-Graft Engine (`ENS33-ENS36`)
# =============================================================================


def compile_tropical_relu_polytope_cone_gate(
    halfspace_normals: np.ndarray,
    halfspace_thresholds: np.ndarray,
) -> CompiledZeroSlabReLUNet:
    """Compile `Q_trop(z) = reluMax2(min_{j in S_con}(a_j . z - theta_j), 0)` into a zero-skip pure-`ReLU` MLP (`ENS36`).

    Guarantees exact `0.0` output whenever ANY half-space `a_j . z <= theta_j` fails (`ENS36a`)
    and `>= tau` whenever ALL half-spaces satisfy `a_j . z >= theta_j + tau` (`ENS36b`).
    """
    A = np.atleast_2d(np.asarray(halfspace_normals, dtype=np.float64))
    th = np.asarray(halfspace_thresholds, dtype=np.float64).ravel()
    m_con, d_in = A.shape
    _require(m_con >= 1 and th.shape == (m_con,), "Invalid polytope half-space shapes")

    layers: list[tuple[np.ndarray, np.ndarray]] = []
    # Layer 0: compute `u_j = a_j . z - theta_j` via 2-ReLU `reluId` pairs `[max(u_j, 0), max(-u_j, 0)]`
    W0_rows: list[np.ndarray] = []
    b0_vals: list[float] = []
    for j in range(m_con):
        W0_rows.append(A[j])
        b0_vals.append(-float(th[j]))
        W0_rows.append(-A[j])
        b0_vals.append(float(th[j]))
    layers.append((np.stack(W0_rows, axis=0), np.array(b0_vals, dtype=np.float64)))

    # Current signals are represented as affine combinations `(C_mat, c_bias)` of previous ReLU activations:
    # initially `s_j = h_0[2j] - h_0[2j + 1]`
    cur_C = np.zeros((m_con, 2 * m_con), dtype=np.float64)
    for j in range(m_con):
        cur_C[j, 2 * j] = 1.0
        cur_C[j, 2 * j + 1] = -1.0

    # Balanced binary tree of `reluMin2(a, b) = reluId(a) - max(a - b, 0)` (`3` ReLUs per binary meet)
    while cur_C.shape[0] > 1:
        n_sig, prev_w = cur_C.shape
        W_next_rows: list[np.ndarray] = []
        C_next_list: list[np.ndarray] = []
        idx = 0
        out_col = 0
        temp_specs: list[tuple[str, int]] = []
        while idx < n_sig:
            if idx + 1 < n_sig:
                ca = cur_C[idx]
                cb = cur_C[idx + 1]
                # `max(a, 0)`, `max(-a, 0)`, `max(a - b, 0)`
                W_next_rows.extend([ca, -ca, ca - cb])
                temp_specs.append(("min2", out_col))
                out_col += 3
                idx += 2
            else:
                ca = cur_C[idx]
                W_next_rows.extend([ca, -ca])
                temp_specs.append(("id", out_col))
                out_col += 2
                idx += 1
        W_next = np.stack(W_next_rows, axis=0)
        layers.append((W_next, np.zeros(W_next.shape[0], dtype=np.float64)))
        for kind, col0 in temp_specs:
            row = np.zeros(out_col, dtype=np.float64)
            if kind == "min2":
                row[col0] = 1.0
                row[col0 + 1] = -1.0
                row[col0 + 2] = -1.0
            else:
                row[col0] = 1.0
                row[col0 + 1] = -1.0
            C_next_list.append(row)
        cur_C = np.stack(C_next_list, axis=0)

    # Final `reluMax2(min_val, 0) = max(min_val, 0)`: one final ReLU unit `max(cur_C[0] . h, 0)`!
    W_last = cur_C[0:1].copy()
    layers.append((W_last, np.zeros(1, dtype=np.float64)))
    w_out = np.array([1.0], dtype=np.float64)
    leaf_err = float(U_FP32 * (d_in + 2) * (np.max(np.sum(np.abs(A), axis=1)) + np.max(np.abs(th)) + 1.0))

    return CompiledZeroSlabReLUNet(
        hidden_layers=tuple(layers),
        w_out=w_out,
        b_out=0.0,
        tree_depth=len(layers),
        leaf_quant_linf_bound_b32=leaf_err,
    )


def cleanroom_edit_and_dual_graft(
    rms_gamma: np.ndarray,
    W_gate: np.ndarray,
    W_up: np.ndarray,
    W_down: np.ndarray,
    U_quotient: np.ndarray,
    Q_basis: np.ndarray,
    kept_idx: np.ndarray,
    pruned_idx: np.ndarray,
    alpha_edit_subspace: np.ndarray,
    lam_edit: np.ndarray,
    d_patch_hidden: np.ndarray,
    *,
    rms_eps: float = 1e-5,
    b_fold_logits: np.ndarray | None = None,
    protected_centers: np.ndarray | None = None,
    protected_radii: np.ndarray | None = None,
    active_center: np.ndarray | None = None,
    active_radius: float = 0.0,
    target_new_class: int = 0,
    corrupt_complement_coord: float = 0.0,
) -> dict[str, Any]:
    """Execute a clean-room `2 r_ed` antipodal `SwiGLU` datasheet edit on BOTH the `(r + 1)`-wide
    standalone `Binary32` micro-net AND the `D x k` host layer via zero-ghost `Prune-and-Graft` (`ENS33-ENS35`).
    """
    gamma = np.asarray(rms_gamma, dtype=np.float64).ravel()
    Wg = np.asarray(W_gate, dtype=np.float64)
    Wu = np.asarray(W_up, dtype=np.float64)
    Wd = np.asarray(W_down, dtype=np.float64)
    U_q = np.atleast_2d(np.asarray(U_quotient, dtype=np.float64))
    Q = np.atleast_2d(np.asarray(Q_basis, dtype=np.float64))
    alpha = np.atleast_2d(np.asarray(alpha_edit_subspace, dtype=np.float64))
    lam = np.asarray(lam_edit, dtype=np.float64).ravel()
    d_hid = np.asarray(d_patch_hidden, dtype=np.float64).ravel()

    k_tot, D = Wg.shape
    r = Q.shape[0]
    r_ed = alpha.shape[0]
    num_classes = U_q.shape[0]
    _require(
        alpha.shape == (r_ed, r) and lam.shape == (r_ed,) and d_hid.shape == (D,),
        "Clean-room edit parameter shape mismatch",
    )
    _require(
        pruned_idx.size >= 2 * r_ed,
        f"Host layer needs at least {2 * r_ed} vacated pruned slots for zero-ghost Prune-and-Graft, got {pruned_idx.size}",
    )
    _require(np.all(np.abs(gamma) > 1e-12), "rms_gamma must be non-zero for exact inverse gain pre-scaling")

    Wg_abs = Wg * gamma[None, :]
    Wu_abs = Wu * gamma[None, :]
    C_down = U_q @ Wd
    d_logits = U_q @ d_hid
    b_fold = np.zeros(num_classes, dtype=np.float64) if b_fold_logits is None else np.asarray(b_fold_logits, dtype=np.float64).ravel()

    # 1. Standalone `(r + 1)`-width Micro-Net Edit (`w_comp = Fin.snoc(alpha_j, corrupt_complement_coord)`)
    Wg_K_Q = Wg_abs[kept_idx] @ Q.T
    Wu_K_Q = Wu_abs[kept_idx] @ Q.T
    Cd_K = C_down[:, kept_idx]

    comp_col = np.full((r_ed, 1), float(corrupt_complement_coord), dtype=np.float64)
    w_edit_pos = np.hstack([alpha, comp_col])  # (r_ed, r + 1)
    u_edit_pos = lam[:, None] * w_edit_pos
    w_edit_neg = -w_edit_pos
    u_edit_neg = -u_edit_pos

    Wg_micro_patched_f64 = np.vstack([
        np.hstack([Wg_K_Q, np.zeros((kept_idx.size, 1))]),
        w_edit_pos,
        w_edit_neg,
    ])
    Wu_micro_patched_f64 = np.vstack([
        np.hstack([Wu_K_Q, np.zeros((kept_idx.size, 1))]),
        u_edit_pos,
        u_edit_neg,
    ])
    Cd_micro_patched_f64 = np.hstack([
        Cd_K,
        np.repeat(d_logits[:, None], 2 * r_ed, axis=1),
    ])

    ratio = float(D) / float(r + 1)
    eps_comp = ratio * float(rms_eps)
    gain_comp = math.sqrt(ratio)

    head_mat = materialize_optimal_b32_classifier(
        Cd_micro_patched_f64,
        b_fold,
        box_bound_B=max(1.0, float(D) * 4.0),
    )
    edited_micronet = StandaloneBinary32SubcircuitMicroNet(
        Q_basis=Q,
        ambient_dim_D=D,
        subspace_rank_r=r,
        rms_eps_comp_b32=eps_comp,
        rms_gain_comp_b32=gain_comp,
        W_gate_micro_b32=Wg_micro_patched_f64.astype(np.float32),
        W_up_micro_b32=Wu_micro_patched_f64.astype(np.float32),
        readout_clf_b32=head_mat["classifier"],
    )

    # 2. Ambient `D x k` Host Zero-Ghost Slot-Graft (`ConstructiveRDTPruneAndGraftBridge` + `ENS33`)
    # Vacate all `pruned_idx` slots; install `+` into `slots_pos = pruned_idx[:r_ed]` and `-` into `slots_neg = pruned_idx[r_ed:2*r_ed]`!
    slots_pos = pruned_idx[:r_ed]
    slots_neg = pruned_idx[r_ed : 2 * r_ed]
    slots_zero = pruned_idx[2 * r_ed :]

    w_amb = alpha @ Q  # (r_ed, D): exact lifted ambient directions `sum_s alpha_{j,s} q_s`!
    w_raw = w_amb / gamma[None, :]  # pre-divide by `gamma` so `gamma * w_raw == w_amb`!

    Wg_host_grafted = Wg.copy()
    Wu_host_grafted = Wu.copy()
    Wd_host_grafted = Wd.copy()

    # Zero remaining pruned slots (`ZeroInterferenceSwiGLUMerging`)
    if slots_zero.size > 0:
        Wg_host_grafted[slots_zero] = 0.0
        Wu_host_grafted[slots_zero] = 0.0
        Wd_host_grafted[:, slots_zero] = 0.0

    for j in range(r_ed):
        sp = int(slots_pos[j])
        sn = int(slots_neg[j])
        Wg_host_grafted[sp] = w_raw[j]
        Wu_host_grafted[sp] = lam[j] * w_raw[j]
        Wd_host_grafted[:, sp] = d_hid
        Wg_host_grafted[sn] = -w_raw[j]
        Wu_host_grafted[sn] = -(lam[j] * w_raw[j])
        Wd_host_grafted[:, sn] = d_hid

    def forward_base_source(x: np.ndarray) -> np.ndarray:
        xv = np.asarray(x, dtype=np.float64).ravel()
        xn = _rmsnorm_vec(xv, gamma, rms_eps)
        return U_q @ (Wd @ (_silu_f64(Wg @ xn) * (Wu @ xn)))

    def forward_host_grafted_f64(x: np.ndarray) -> np.ndarray:
        xv = np.asarray(x, dtype=np.float64).ravel()
        xn = _rmsnorm_vec(xv, gamma, rms_eps)
        act = _silu_f64(Wg_host_grafted @ xn) * (Wu_host_grafted @ xn)
        return U_q @ (Wd_host_grafted @ act) + b_fold

    def eval_edit_delta_micro_f64(x: np.ndarray) -> np.ndarray:
        z = edited_micronet.compress_input(x)
        r1 = float(r + 1)
        rms_c = math.sqrt(eps_comp + float(np.dot(z, z)) / r1)
        zn = (gain_comp * z) / rms_c
        gp = w_edit_pos @ zn
        up = u_edit_pos @ zn
        gn = w_edit_neg @ zn
        un = u_edit_neg @ zn
        scalar_sum = float(np.sum(_silu_f64(gp) * up + _silu_f64(gn) * un))
        return scalar_sum * d_logits

    def eval_edit_delta_host_f64(x: np.ndarray) -> np.ndarray:
        xv = np.asarray(x, dtype=np.float64).ravel()
        rms_a = math.sqrt(float(rms_eps) + float(np.dot(xv, xv)) / float(D))
        proj = (w_amb @ xv) / rms_a
        q_val = float(np.sum(lam * (proj ** 2)))
        return q_val * d_logits

    def eval_Q_exact(x: np.ndarray) -> float:
        xv = np.asarray(x, dtype=np.float64).ravel()
        rms_a = math.sqrt(float(rms_eps) + float(np.dot(xv, xv)) / float(D))
        proj = (w_amb @ xv) / rms_a
        return float(np.sum(lam * (proj ** 2)))

    out: dict[str, Any] = {
        "edited_micronet": edited_micronet,
        "Wg_host_grafted": Wg_host_grafted,
        "Wu_host_grafted": Wu_host_grafted,
        "Wd_host_grafted": Wd_host_grafted,
        "host_shape_unchanged": (
            Wg_host_grafted.shape == Wg.shape
            and Wu_host_grafted.shape == Wu.shape
            and Wd_host_grafted.shape == Wd.shape
        ),
        "forward_base_source": forward_base_source,
        "forward_host_grafted_f64": forward_host_grafted_f64,
        "eval_edit_delta_micro_f64": eval_edit_delta_micro_f64,
        "eval_edit_delta_host_f64": eval_edit_delta_host_f64,
        "eval_Q_exact": eval_Q_exact,
        "d_patch_logits": d_logits,
    }

    # Optional `ENS34` Protected-Cover & `ENS35` Active-Cone Certification
    if protected_centers is not None and protected_radii is not None:
        p_centers = np.atleast_2d(np.asarray(protected_centers, dtype=np.float64))
        p_radii = np.asarray(protected_radii, dtype=np.float64).ravel()
        prot_ok = True
        max_prot_Q = 0.0
        for i in range(p_centers.shape[0]):
            base_y = int(np.argmax(forward_base_source(p_centers[i])))
            mic_y = int(np.argmax(edited_micronet.forward_micro_b32(p_centers[i])))
            host_y = int(np.argmax(forward_host_grafted_f64(p_centers[i])))
            max_prot_Q = max(max_prot_Q, abs(eval_Q_exact(p_centers[i])))
            if mic_y != base_y or host_y != base_y:
                prot_ok = False
        out["protected_winners_preserved"] = prot_ok
        out["max_protected_center_Q"] = max_prot_Q

    if active_center is not None:
        c_act = np.asarray(active_center, dtype=np.float64).ravel()
        r_act = float(active_radius)
        y_new = int(target_new_class)

        # Lower bound `tau` on `Q(x)` across `closedBall(c_act, r_act)` (`ENS35`):
        max_norm_act = float(np.linalg.norm(c_act)) + r_act
        max_rms_act = math.sqrt(float(rms_eps) + (max_norm_act ** 2) / float(D))
        tau_terms = []
        for j in range(r_ed):
            if lam[j] > 0.0:
                margin_j = max(0.0, abs(float(np.dot(w_amb[j], c_act))) - float(np.linalg.norm(w_amb[j])) * r_act)
                tau_terms.append(float(lam[j]) * ((margin_j / max_rms_act) ** 2))
        tau_lb = float(sum(tau_terms))

        contrasts = [float(d_logits[y_new] - d_logits[y]) for y in range(num_classes) if y != y_new]
        alpha_contrast = min(contrasts) if contrasts else 0.0

        sc_base_act = forward_base_source(c_act)
        lam_kr_all = _khatri_rao_lam_upper_bound(Wg_abs, Wu_abs)
        m_clear_act = max(float(np.linalg.norm(c_act)) - r_act, math.sqrt(float(D) * float(rms_eps)))
        L_base_act = (
            3.0 * math.sqrt(float(D)) * float(np.linalg.norm(C_down, ord=2))
            * math.sqrt(lam_kr_all) * (math.sqrt(float(D)) / m_clear_act)
        )
        B_def = max(
            float(sc_base_act[y] - sc_base_act[y_new]) + 2.0 * L_base_act * r_act
            for y in range(num_classes)
            if y != y_new
        )
        # Empirical / bound discrepancy between ideal `s_base + Q * d_patch` and deployed micro/host at `c_act`
        ideal_act = sc_base_act + eval_Q_exact(c_act) * d_logits
        eps_deploy = max(
            float(np.max(np.abs(edited_micronet.forward_micro_b32(c_act) - ideal_act))),
            float(np.max(np.abs(forward_host_grafted_f64(c_act) - ideal_act))),
        ) + 2.0 * L_base_act * r_act

        flip_certified = bool(
            tau_lb > 0.0
            and alpha_contrast > 0.0
            and (B_def + 2.0 * eps_deploy) < (tau_lb * alpha_contrast)
        )
        mic_win_act = int(np.argmax(edited_micronet.forward_micro_b32(c_act)))
        host_win_act = int(np.argmax(forward_host_grafted_f64(c_act)))
        out["active_tau_lb"] = tau_lb
        out["active_alpha_contrast"] = alpha_contrast
        out["active_B_def"] = B_def
        out["active_eps_deploy"] = eps_deploy
        out["active_flip_certified_ens35"] = flip_certified
        out["active_micro_flipped_to_target"] = (mic_win_act == y_new)
        out["active_host_flipped_to_target"] = (host_win_act == y_new)

    return out
