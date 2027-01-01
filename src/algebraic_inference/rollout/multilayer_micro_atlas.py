"""Multi-Layer (`K`-Block `GQA + SwiGLU`) Proof-Carrying `Binary32` Micro-Atlas Decompiler,
1st-Order Jacobian Folding (`O(rho^2)`), Directional Affine-Tube Propagator, Speculative
`OUT_OF_ATLAS` Runtime Guard, `BF16` Dual-Target Slot-Graft & Isometric Transplant Engine
(`algebraic_inference.rollout.multilayer_micro_atlas`).

Pure Python stdlib + `fractions.Fraction` + `numpy` (DLL-free, zero PyTorch/safetensors C-extension
or organism imports, `-B -O`-safe with zero bare `assert`s).

Operationalizes Round 4 (`ENS37-ENS48`):
  1. `AtlasTheory.SwiGLU.FirstOrderJacobianFoldingAndSchurBounds` (`ENS37-ENS40`):
     - Exact `silu'` (`1`-Lipschitz, quadratic Taylor remainder `<= (1/2) dg^2`), 1st-order affine
       Jacobian folding `(b_fold, J_fold)` collapsing pruned `SwiGLU` drift from `O(rho)` to `O(rho^2)`,
       and `O(D^3)` Schur PSD Hadamard-diagonal majorization (`lam_kr <= ||Wg||_op^2 max_i ||wu_i||_2^2`).
  2. `AtlasTheory.Numerics.DirectionalAffineTubeMultiBlockComposition` (`ENS41-ENS44`):
     - Propagates exact analytical block Jacobians `M_{k+1} = J_k @ M_k` across `K`-block (`L0..L_{K-1}`)
       `GQA + RoPE + SwiGLU` stacks and certifies end-to-end `Binary32` strict winners & Cech Betti
       invariants via adjoint pullback `||(w_{y*} - w_y) @ M_K||_2 * r_in` instead of `prod_k L_k`.
  3. `AtlasTheory.Crystallization.MultiChartMicroAtlasAndSpeculativeGuard` (`ENS45-ENS48`):
     - Multi-chart `Binary32` micro-atlas over antipodal/disjoint prompt clusters (`ENS46`) with
       `(r + 1)` complement-norm `OUT_OF_ATLAS` fast rejection + 100%-exact speculative host fallback
       (`ENS45`), true 16-bit `BF16` `.safetensors` dual-target slot-graft certification (`ENS47`),
       and isometric cross-checkpoint subcircuit transplant (`ENS48`).
"""
from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .. import _datasheet_shim as DS
from verification_kernel.certificates.core import decide
from .._rdt_helpers import (
    cech_nerve_from_boxes,
    certify_cech_nerve_homology,
)
from ..compilers.exact_rdt_compiler import (
    U_FP32,
    MaterializedBinary32LinearClassifier,
    materialize_optimal_b32_classifier,
)
from ..compilers.real_subcircuit_micronet import (
    PureSafetensorsReader,
    StandaloneBinary32SubcircuitMicroNet,
    _silu_f64,
    write_safetensors_file,
)
from ..compilers.whole_block_decompiler import (
    _apply_rope_split_half,
    _build_anchor_augmented_orthonormal_basis,
    _khatri_rao_lam_upper_bound,
    _rmsnorm_vec,
    cleanroom_edit_and_dual_graft,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"[multilayer_micro_atlas] {message}")


def _silu_deriv_f64(z: np.ndarray) -> np.ndarray:
    """Exact `siluDerivReal(z) = (1 + exp(-z) + z * exp(-z)) / (1 + exp(-z))^2` (`ENS37`)."""
    zc = np.clip(np.asarray(z, dtype=np.float64), -60.0, 60.0)
    ez = np.exp(-zc)
    den = 1.0 + ez
    return (1.0 + ez + zc * ez) / (den * den)


# =============================================================================
# 1. Schur Hadamard-Diagonal Bound & 1st-Order Jacobian-Folded `O(rho^2)` Certifier (`ENS37-ENS40`)
# =============================================================================


def compute_schur_hadamard_diag_bound(Wg: np.ndarray, Wu: np.ndarray) -> dict[str, float]:
    """Compute the `O(n^3)` Schur PSD Hadamard-diagonal upper bound on `lambda_max((Wg Wg^T) o (Wu Wu^T))` (`ENS39`)."""
    Wg_f = np.asarray(Wg, dtype=np.float64)
    Wu_f = np.asarray(Wu, dtype=np.float64)
    p, n = Wg_f.shape
    _require(Wu_f.shape == (p, n), "Wg and Wu shapes must match in compute_schur_hadamard_diag_bound")
    if p == 0:
        return {"lam_g_max_u": 0.0, "lam_u_max_g": 0.0, "schur_bound": 0.0}
    lam_g = max(0.0, float(np.linalg.eigvalsh(Wg_f.T @ Wg_f)[-1])) * (1.0 + 1e-12)
    lam_u = max(0.0, float(np.linalg.eigvalsh(Wu_f.T @ Wu_f)[-1])) * (1.0 + 1e-12)
    max_u_sq = float(np.max(np.sum(Wu_f * Wu_f, axis=1))) * (1.0 + 1e-12)
    max_g_sq = float(np.max(np.sum(Wg_f * Wg_f, axis=1))) * (1.0 + 1e-12)
    b1 = lam_g * max_u_sq
    b2 = lam_u * max_g_sq
    return {
        "lam_g_max_u": b1,
        "lam_u_max_g": b2,
        "schur_bound": min(b1, b2),
    }


def certify_first_order_jacobian_folded_swiglu_micronet(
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
    fold_first_order_jacobian: bool = True,
) -> dict[str, Any]:
    """Compile a `(r + 1)`-width `Binary32` `SwiGLU` micro-net with BOTH `b_fold = F_P(x0)` AND
    1st-order Jacobian `J_fold = DF_P(x0)` (`ENS38`), shrinking pruning drift to `O(rho^2)`.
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
        "Shape/radius mismatch in certify_first_order_jacobian_folded_swiglu_micronet",
    )
    b_base = np.zeros(num_classes, dtype=np.float64) if bias_readout is None else np.asarray(bias_readout, dtype=np.float64).ravel()

    k_keep = min(max(1, int(keep_neurons)), k_tot)
    r = min(max(num_classes + 2, int(subspace_rank_r)), D - 1 if D > 1 else 1)

    Wg_abs = Wg * gamma[None, :]
    Wu_abs = Wu * gamma[None, :]
    C_down = U_r @ Wd

    rms_c0 = math.sqrt(float(rms_eps) + float(np.dot(c0, c0)) / float(D))
    x0 = c0 / rms_c0
    R_sat = math.sqrt(float(D))
    m_clear = max(float(np.linalg.norm(c0)) - r0, math.sqrt(float(D) * float(rms_eps)))
    L_rms_local = R_sat / m_clear
    rho = L_rms_local * r0

    local_mag = np.abs(_silu_f64(Wg_abs @ x0) * (Wu_abs @ x0)) * np.linalg.norm(C_down, axis=0)
    global_mag = 1e-3 * np.linalg.norm(Wg_abs, axis=1) * np.linalg.norm(Wu_abs, axis=1) * np.linalg.norm(C_down, axis=0)
    order_desc = np.argsort(local_mag + global_mag)[::-1]
    kept_idx = np.sort(order_desc[:k_keep])
    pruned_idx = np.sort(order_desc[k_keep:])

    b_fold = np.zeros(num_classes, dtype=np.float64)
    DF_P_x0 = np.zeros((num_classes, D), dtype=np.float64)
    eps_prune_zero_order = 0.0
    eps_prune_first_order = 0.0

    if pruned_idx.size > 0:
        Wg_P = Wg_abs[pruned_idx]
        Wu_P = Wu_abs[pruned_idx]
        Cd_P = C_down[:, pruned_idx]
        op_Cd_P = float(np.linalg.norm(Cd_P, ord=2)) * (1.0 + 1e-12)
        lam_kr_P = _khatri_rao_lam_upper_bound(Wg_P, Wu_P)

        g0_P = Wg_P @ x0
        u0_P = Wu_P @ x0
        s0_P = _silu_f64(g0_P)
        ds0_P = _silu_deriv_f64(g0_P)

        b_fold = Cd_P @ (s0_P * u0_P)
        eps_prune_zero_order = 3.0 * R_sat * op_Cd_P * math.sqrt(lam_kr_P) * rho

        if fold_first_order_jacobian:
            # Exact directional Jacobian `DF_P(x0)` (`num_classes x D`)
            DF_P_x0 = Cd_P @ ((ds0_P * u0_P)[:, None] * Wg_P + s0_P[:, None] * Wu_P)
            # `ENS38`: `sqrt(lam_d) * || (1/2) |u0_i| ||Wg_i||^2 rho^2 + 2 ||Wg_i|| ||Wu_i|| rho^2 ||_2`
            gnorm_P = np.linalg.norm(Wg_P, axis=1)
            unorm_P = np.linalg.norm(Wu_P, axis=1)
            quad_row = (0.5 * np.abs(u0_P) * (gnorm_P ** 2) + 2.0 * gnorm_P * unorm_P) * (rho ** 2)
            eps_prune_first_order = float(op_Cd_P * np.linalg.norm(quad_row))
        else:
            eps_prune_first_order = eps_prune_zero_order

    Wg_K = Wg_abs[kept_idx]
    Wu_K = Wu_abs[kept_idx]
    Cd_K = C_down[:, kept_idx]
    op_Cd_K = float(np.linalg.norm(Cd_K, ord=2)) * (1.0 + 1e-12)

    # Include `c0` AND the `num_classes` rows of `DF_P_x0` inside `Q_basis` so `DF_P_x0` has ZERO orthogonal leak!
    anchors = np.vstack([c0[None, :], DF_P_x0]) if fold_first_order_jacobian else c0[None, :]
    Q_basis = _build_anchor_augmented_orthonormal_basis(anchors, np.vstack([Wg_K, Wu_K]), r)
    r_act = Q_basis.shape[0]

    J_fold_Q = DF_P_x0 @ Q_basis.T  # (num_classes, r_act)
    df_perp_norm = float(np.linalg.norm(DF_P_x0 - J_fold_Q @ Q_basis, ord=2))
    eps_prune_active = eps_prune_first_order + df_perp_norm * rho

    Wg_Q = Wg_K @ Q_basis.T
    Wu_Q = Wu_K @ Q_basis.T
    Wg_perp = Wg_K - Wg_Q @ Q_basis
    Wu_perp = Wu_K - Wu_Q @ Q_basis

    c0_orth = float(np.linalg.norm(x0 - Q_basis.T @ (Q_basis @ x0)))
    orth_bound = rho + c0_orth
    g_max_ball = np.abs(Wg_K @ x0) + np.linalg.norm(Wg_K, axis=1) * rho
    uQ_max_ball = np.abs(Wu_Q @ (Q_basis @ x0)) + np.linalg.norm(Wu_Q, axis=1) * rho
    svd_row = (
        g_max_ball * (np.linalg.norm(Wu_perp, axis=1) * orth_bound)
        + 2.0 * (np.linalg.norm(Wg_perp, axis=1) * orth_bound) * uQ_max_ball
    )
    eps_svd_local = float(op_Cd_K * np.linalg.norm(svd_row))

    ratio = float(D) / float(r_act + 1)
    eps_comp = ratio * float(rms_eps)
    gain_comp = math.sqrt(ratio)
    Wg_micro = np.hstack([Wg_Q, np.zeros((k_keep, 1))]).astype(np.float32)
    Wu_micro = np.hstack([Wu_Q, np.zeros((k_keep, 1))]).astype(np.float32)

    # Fold `b_eff = b_base + b_fold - J_fold_Q @ (Q_basis @ x0)` and append `r_act` linear features `zn[:r_act]`
    # directly into the `kappa = 1` Hahn-Jordan `Binary32` readout tree!
    q_x0 = Q_basis @ x0
    b_eff = b_base + b_fold - (J_fold_Q @ q_x0 if fold_first_order_jacobian else 0.0)
    W_read_combined = np.hstack([Cd_K, J_fold_Q]) if fold_first_order_jacobian else Cd_K

    max_act_local = max(
        float(R_sat),
        float(np.max((np.abs(Wg_Q @ q_x0) + np.linalg.norm(Wg_Q, axis=1) * rho) * uQ_max_ball) + 1.0),
    )
    head_mat = materialize_optimal_b32_classifier(W_read_combined, b_eff, box_bound_B=max_act_local)
    clf_b32 = head_mat["classifier"]
    eps_b32_local = float(
        head_mat["error_envelope_fp32"]
        + 24.0 * U_FP32 * (op_Cd_K * max_act_local * math.sqrt(float(k_keep)) + float(np.linalg.norm(J_fold_Q, ord=2)) * R_sat)
    )
    eps_total_local = float(eps_prune_active + eps_svd_local + eps_b32_local)

    def forward_source(x: np.ndarray) -> np.ndarray:
        xv = np.asarray(x, dtype=np.float64).ravel()
        xn = _rmsnorm_vec(xv, gamma, rms_eps)
        return C_down @ (_silu_f64(Wg @ xn) * (Wu @ xn)) + b_base

    def forward_micro_b32(x: np.ndarray) -> np.ndarray:
        xv = np.asarray(x, dtype=np.float64).ravel()
        c_sub = Q_basis @ xv
        orth_n = float(np.linalg.norm(xv - Q_basis.T @ c_sub))
        z32 = np.concatenate([c_sub, np.array([orth_n])]).astype(np.float32)
        rms32 = np.float32(math.sqrt(float(np.float32(eps_comp) + np.mean(z32 * z32))))
        zn32 = (np.float32(gain_comp) * z32) / rms32
        g32 = Wg_micro @ zn32
        sig32 = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(g32, np.float32(-60.0), np.float32(60.0))))
        act32 = (g32 * sig32) * (Wu_micro @ zn32)
        feat32 = np.concatenate([act32, zn32[:r_act]]) if fold_first_order_jacobian else act32
        return clf_b32.evaluate_rounded(feat32, order="pairwise", fmt="fp32")

    return {
        "Q_basis": Q_basis,
        "forward_source": forward_source,
        "forward_micro_b32": forward_micro_b32,
        "rho_normalized": rho,
        "df_perp_norm": df_perp_norm,
        "eps_prune_zero_order_ens26": eps_prune_zero_order,
        "eps_prune_first_order_ens38": eps_prune_active,
        "first_over_zero_order_improvement": float(eps_prune_zero_order / max(eps_prune_active, 1e-18)),
        "eps_svd_local": eps_svd_local,
        "eps_b32_local": eps_b32_local,
        "eps_total_local": eps_total_local,
    }


# =============================================================================
# 2. Exact Analytical Block Jacobians & Multi-Block Directional Affine-Tube Decompiler (`ENS41-ENS44`)
# =============================================================================


def _rmsnorm_value_and_jacobian(x: np.ndarray, gamma: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact value `y = (x / rms(x)) * gamma` and `D x D` analytical Jacobian `dy/dx`."""
    xv = np.asarray(x, dtype=np.float64).ravel()
    gm = np.asarray(gamma, dtype=np.float64).ravel()
    D = xv.size
    s2 = float(eps) + float(np.dot(xv, xv)) / float(D)
    s = math.sqrt(s2)
    y = (xv / s) * gm
    # `d/dx (x_i / s) = delta_{ij} / s - x_i x_j / (D * s^3)`
    J_unw = (np.eye(D, dtype=np.float64) / s) - np.outer(xv, xv) / (float(D) * s2 * s)
    return y, gm[:, None] * J_unw


def _rope_matrix(d_h: int, pos: int, rope_theta: float = 10000.0) -> np.ndarray:
    """Explicit `d_h x d_h` orthogonal split-half RoPE matrix at `pos`."""
    half = d_h // 2
    idx = np.arange(0, half, dtype=np.float64)
    inv_freq = float(rope_theta) ** (-2.0 * idx / float(d_h))
    ang = float(pos) * inv_freq
    c = np.diag(np.cos(ang))
    s = np.diag(np.sin(ang))
    return np.block([[c, -s], [s, c]])


def compute_decoder_block_forward_and_jacobian(
    block_weights: dict[str, Any],
    h_in: np.ndarray,
    *,
    prefix_context_states: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Exact ambient decoder block output `G(h_in)` AND exact `D x D` Fréchet Jacobian `DG(h_in)`."""
    hv = np.asarray(h_in, dtype=np.float64).ravel()
    g_a = block_weights["g_a"]
    Wq = block_weights["Wq"]
    Wk = block_weights["Wk"]
    Wv = block_weights["Wv"]
    Wo = block_weights["Wo"]
    bq = block_weights["bq"]
    bk = block_weights["bk"]
    bv = block_weights["bv"]
    g_m = block_weights["g_m"]
    Wg = block_weights["Wg"]
    Wu = block_weights["Wu"]
    Wd = block_weights["Wd"]
    H = int(block_weights["H"])
    G = int(block_weights["G"])
    rms_eps = float(block_weights["rms_eps"])
    rope_theta = float(block_weights["rope_theta"])

    D = hv.size
    group_rep = H // G
    d_h = Wq.shape[0] // H
    ctx = np.zeros((0, D), dtype=np.float64) if prefix_context_states is None else np.atleast_2d(np.asarray(prefix_context_states, dtype=np.float64))
    T_ctx = ctx.shape[0]
    q_pos = T_ctx
    R_qpos = _rope_matrix(d_h, q_pos, rope_theta)
    scale = 1.0 / math.sqrt(float(d_h))

    ctx_norm = _rmsnorm_vec(ctx, g_a, rms_eps) if T_ctx > 0 else np.zeros((0, D), dtype=np.float64)

    hn, J_rn_a = _rmsnorm_value_and_jacobian(hv, g_a, rms_eps)
    attn_out = np.zeros(D, dtype=np.float64)
    J_attn_wrt_hn = np.zeros((D, D), dtype=np.float64)

    for h_i in range(H):
        g_i = h_i // group_rep
        Wq_h = Wq[h_i * d_h : (h_i + 1) * d_h]
        bq_h = bq[h_i * d_h : (h_i + 1) * d_h]
        Wk_g = Wk[g_i * d_h : (g_i + 1) * d_h]
        bk_g = bk[g_i * d_h : (g_i + 1) * d_h]
        Wv_g = Wv[g_i * d_h : (g_i + 1) * d_h]
        bv_g = bv[g_i * d_h : (g_i + 1) * d_h]
        Wo_h = Wo[:, h_i * d_h : (h_i + 1) * d_h]

        q_rot = R_qpos @ (Wq_h @ hn + bq_h)
        Dq = R_qpos @ Wq_h  # (d_h, D)
        k_self = R_qpos @ (Wk_g @ hn + bk_g)
        Dk_self = R_qpos @ Wk_g  # (d_h, D)
        v_self = Wv_g @ hn + bv_g

        if T_ctx > 0:
            k_ctx = np.stack([_apply_rope_split_half(Wk_g @ ctx_norm[t] + bk_g, t, rope_theta) for t in range(T_ctx)], axis=0)
            v_ctx = (ctx_norm @ Wv_g.T) + bv_g[None, :]
            all_k = np.vstack([k_ctx, k_self[None, :]])
            all_v = np.vstack([v_ctx, v_self[None, :]])
            # `d scores / d hn` (`(T_ctx + 1) x D`): prefix `t < T_ctx` depends ONLY on `q_rot`!
            D_scores = np.vstack([
                scale * (k_ctx @ Dq),
                scale * (k_self[None, :] @ Dq + q_rot[None, :] @ Dk_self),
            ])
        else:
            all_k = k_self[None, :]
            all_v = v_self[None, :]
            D_scores = scale * (k_self[None, :] @ Dq + q_rot[None, :] @ Dk_self)

        scores = (all_k @ q_rot) * scale
        s_shift = scores - np.max(scores)
        probs = np.exp(s_shift) / np.sum(np.exp(s_shift))
        # Softmax Jacobian `(diag(p) - p p^T) @ D_scores`
        D_probs = (np.diag(probs) - np.outer(probs, probs)) @ D_scores  # (T_all, D)
        head_vec = probs @ all_v
        # `d (probs @ all_v) / d hn = all_v^T @ D_probs + probs[-1] * Wv_g`
        D_head_vec = (all_v.T @ D_probs) + float(probs[-1]) * Wv_g
        attn_out = attn_out + (Wo_h @ head_vec)
        J_attn_wrt_hn = J_attn_wrt_hn + (Wo_h @ D_head_vec)

    J_stage1 = np.eye(D, dtype=np.float64) + (J_attn_wrt_hn @ J_rn_a)
    h_mid = hv + attn_out

    mn, J_rn_m = _rmsnorm_value_and_jacobian(h_mid, g_m, rms_eps)
    g_pre = Wg @ mn
    u_pre = Wu @ mn
    s_pre = _silu_f64(g_pre)
    ds_pre = _silu_deriv_f64(g_pre)
    mlp_out = Wd @ (s_pre * u_pre)
    J_mlp_wrt_mn = Wd @ ((ds_pre * u_pre)[:, None] * Wg + s_pre[:, None] * Wu)
    J_stage2 = np.eye(D, dtype=np.float64) + (J_mlp_wrt_mn @ J_rn_m)

    h_out = h_mid + mlp_out
    J_block = J_stage2 @ J_stage1
    return h_out, J_block, {"h_mid": h_mid, "J_stage1": J_stage1, "J_stage2": J_stage2}


@dataclass(frozen=True)
class CompiledBlockMicroStage:
    """Single compiled `Binary32` decoder block stage inside a `K`-block micro-stack."""

    Q_attn: np.ndarray
    r_attn: int
    attn_eps_comp_b32: float
    attn_gain_comp_b32: float
    W_q_micro_b32: np.ndarray
    b_q_b32: np.ndarray
    W_k_micro_b32: np.ndarray
    b_k_b32: np.ndarray
    W_v_micro_b32: np.ndarray
    b_v_b32: np.ndarray
    W_o_b32: np.ndarray
    ctx_keys_rot_b32: np.ndarray
    ctx_vals_b32: np.ndarray
    head_dim: int
    rope_theta: float
    query_pos: int

    Q_mlp: np.ndarray
    r_mlp: int
    mlp_eps_comp_b32: float
    mlp_gain_comp_b32: float
    W_gate_micro_b32: np.ndarray
    W_up_micro_b32: np.ndarray
    W_down_kept_b32: np.ndarray
    c_in_center_b32: np.ndarray
    J_blk_corr_b32: np.ndarray
    b_blk_corr_b32: np.ndarray

    def forward_core_f64(self, h_in: np.ndarray) -> np.ndarray:
        hv = np.asarray(h_in, dtype=np.float64).ravel()
        D = hv.size
        ca = self.Q_attn @ hv
        oa = float(np.linalg.norm(hv - self.Q_attn.T @ ca))
        za = np.concatenate([ca, np.array([oa])])
        rmsa = math.sqrt(float(self.attn_eps_comp_b32) + float(np.mean(za * za)))
        zna = (float(self.attn_gain_comp_b32) * za) / rmsa

        attn = np.zeros(D, dtype=np.float64)
        sc = 1.0 / math.sqrt(float(self.head_dim))
        for idx_h in range(self.W_q_micro_b32.shape[0]):
            qr = _apply_rope_split_half(
                self.W_q_micro_b32[idx_h].astype(np.float64) @ zna + self.b_q_b32[idx_h].astype(np.float64),
                self.query_pos,
                self.rope_theta,
            )
            kr_self = _apply_rope_split_half(
                self.W_k_micro_b32[idx_h].astype(np.float64) @ zna + self.b_k_b32[idx_h].astype(np.float64),
                self.query_pos,
                self.rope_theta,
            )
            vr_self = self.W_v_micro_b32[idx_h].astype(np.float64) @ zna + self.b_v_b32[idx_h].astype(np.float64)
            if self.ctx_keys_rot_b32.shape[1] > 0:
                ak = np.vstack([self.ctx_keys_rot_b32[idx_h].astype(np.float64), kr_self[None, :]])
                av = np.vstack([self.ctx_vals_b32[idx_h].astype(np.float64), vr_self[None, :]])
            else:
                ak = kr_self[None, :]
                av = vr_self[None, :]
            s = (ak @ qr) * sc
            s = s - np.max(s)
            p = np.exp(s) / np.sum(np.exp(s))
            attn = attn + (self.W_o_b32[idx_h].astype(np.float64) @ (p @ av))

        h_mid = hv + attn
        cm = self.Q_mlp @ h_mid
        om = float(np.linalg.norm(h_mid - self.Q_mlp.T @ cm))
        zm = np.concatenate([cm, np.array([om])])
        rmsm = math.sqrt(float(self.mlp_eps_comp_b32) + float(np.mean(zm * zm)))
        znm = (float(self.mlp_gain_comp_b32) * zm) / rmsm

        g = self.W_gate_micro_b32.astype(np.float64) @ znm
        act = _silu_f64(g) * (self.W_up_micro_b32.astype(np.float64) @ znm)
        return h_mid + (self.W_down_kept_b32.astype(np.float64) @ act)

    def forward_b32(self, h_in: np.ndarray) -> np.ndarray:
        hv = np.asarray(h_in, dtype=np.float64).ravel()
        ca = self.Q_attn @ hv
        oa = float(np.linalg.norm(hv - self.Q_attn.T @ ca))
        za32 = np.concatenate([ca, np.array([oa])]).astype(np.float32)
        rmsa32 = np.float32(math.sqrt(float(np.float32(self.attn_eps_comp_b32) + np.mean(za32 * za32))))
        zna32 = (np.float32(self.attn_gain_comp_b32) * za32) / rmsa32

        attn32 = np.zeros(hv.size, dtype=np.float32)
        sc = np.float32(1.0 / math.sqrt(float(self.head_dim)))
        for idx_h in range(self.W_q_micro_b32.shape[0]):
            qr = _apply_rope_split_half(
                (self.W_q_micro_b32[idx_h] @ zna32 + self.b_q_b32[idx_h]).astype(np.float64),
                self.query_pos,
                self.rope_theta,
            ).astype(np.float32)
            kr_self = _apply_rope_split_half(
                (self.W_k_micro_b32[idx_h] @ zna32 + self.b_k_b32[idx_h]).astype(np.float64),
                self.query_pos,
                self.rope_theta,
            ).astype(np.float32)
            vr_self = (self.W_v_micro_b32[idx_h] @ zna32 + self.b_v_b32[idx_h]).astype(np.float32)
            if self.ctx_keys_rot_b32.shape[1] > 0:
                ak = np.vstack([self.ctx_keys_rot_b32[idx_h], kr_self[None, :]])
                av = np.vstack([self.ctx_vals_b32[idx_h], vr_self[None, :]])
            else:
                ak = kr_self[None, :]
                av = vr_self[None, :]
            s32 = (ak @ qr) * sc
            s32 = s32 - np.max(s32)
            p32 = np.exp(s32) / np.sum(np.exp(s32))
            attn32 = attn32 + (self.W_o_b32[idx_h] @ (p32 @ av))

        h_mid = (hv.astype(np.float32) + attn32).astype(np.float64)

        cm = self.Q_mlp @ h_mid
        om = float(np.linalg.norm(h_mid - self.Q_mlp.T @ cm))
        zm32 = np.concatenate([cm, np.array([om])]).astype(np.float32)
        rmsm32 = np.float32(math.sqrt(float(np.float32(self.mlp_eps_comp_b32) + np.mean(zm32 * zm32))))
        znm32 = (np.float32(self.mlp_gain_comp_b32) * zm32) / rmsm32

        g32 = self.W_gate_micro_b32 @ znm32
        sig32 = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(g32, np.float32(-60.0), np.float32(60.0))))
        act32 = (g32 * sig32) * (self.W_up_micro_b32 @ znm32)
        dh32 = hv.astype(np.float32) - self.c_in_center_b32
        corr32 = self.b_blk_corr_b32 + (self.J_blk_corr_b32 @ dh32)
        mlp32 = (self.W_down_kept_b32 @ act32) + corr32
        return (h_mid.astype(np.float32) + mlp32).astype(np.float64)


def decompile_multiblock_stack_to_b32(
    blocks_weights: Sequence[dict[str, Any]],
    W_unembed_candidates: np.ndarray,
    ball_center: np.ndarray,
    ball_radius: float,
    *,
    prefix_context_per_layer: Sequence[np.ndarray] | None = None,
    r_attn: int = 24,
    keep_mlp_neurons: int = 64,
    r_mlp: int = 24,
) -> dict[str, Any]:
    """Decompile `K` consecutive `GQA + SwiGLU` blocks into a standalone `Binary32` micro-stack
    certified via Directional Matrix-Product Affine Tubes (`ENS41-ENS44`) + 1st-Order Jacobian Folding (`ENS38`).
    """
    K_blocks = len(blocks_weights)
    _require(K_blocks >= 1, "Need at least 1 decoder block")
    W_U_raw = np.atleast_2d(np.asarray(W_unembed_candidates, dtype=np.float64))
    W_U_quot = W_U_raw - np.mean(W_U_raw, axis=0, keepdims=True)
    num_classes, D = W_U_quot.shape
    c0 = np.asarray(ball_center, dtype=np.float64).ravel()
    r0 = float(ball_radius)
    R_sat = math.sqrt(float(D))

    c_cur = c0.copy()
    M_cur = np.eye(D, dtype=np.float64)
    delta_mic = 0.0
    L_scalar_product = 1.0

    compiled_stages: list[CompiledBlockMicroStage] = []
    per_block_stats: list[dict[str, float]] = []

    for blk_idx, bw in enumerate(blocks_weights):
        ctx_l = None if prefix_context_per_layer is None else prefix_context_per_layer[blk_idx]
        c_next, J_blk, aux = compute_decoder_block_forward_and_jacobian(bw, c_cur, prefix_context_states=ctx_l)
        h_mid_center = aux["h_mid"]

        op_M_cur = float(np.linalg.norm(M_cur, ord=2))
        op_J_blk = float(np.linalg.norm(J_blk, ord=2))
        rad_in_dir = op_M_cur * r0 + delta_mic

        g_a = bw["g_a"]
        Wq, Wk, Wv, Wo = bw["Wq"], bw["Wk"], bw["Wv"], bw["Wo"]
        bq, bk, bv = bw["bq"], bw["bk"], bw["bv"]
        g_m = bw["g_m"]
        Wg, Wu, Wd = bw["Wg"], bw["Wu"], bw["Wd"]
        H, G = int(bw["H"]), int(bw["G"])
        rms_eps = float(bw["rms_eps"])
        rope_theta = float(bw["rope_theta"])
        group_rep = H // G
        d_h = Wq.shape[0] // H

        ctx = np.zeros((0, D), dtype=np.float64) if ctx_l is None else np.atleast_2d(np.asarray(ctx_l, dtype=np.float64))
        T_ctx = ctx.shape[0]
        ctx_norm = _rmsnorm_vec(ctx, g_a, rms_eps) if T_ctx > 0 else np.zeros((0, D), dtype=np.float64)

        # Stage 1 (`GQA` micro-compression around `c_cur` with radius `rad_in_dir`)
        Wq_abs, Wk_abs, Wv_abs = Wq * g_a[None, :], Wk * g_a[None, :], Wv * g_a[None, :]
        Q_attn = _build_anchor_augmented_orthonormal_basis(
            c_cur[None, :],
            np.vstack([Wq_abs, Wk_abs, Wv_abs]),
            r_attn,
        )
        ra = Q_attn.shape[0]
        ratio_a = float(D) / float(ra + 1)

        m_clear_a = max(float(np.linalg.norm(c_cur)) - rad_in_dir, math.sqrt(float(D) * rms_eps))
        L_rms_a = R_sat / m_clear_a
        rho_a = L_rms_a * rad_in_dir
        xa_ref = c_cur / math.sqrt(rms_eps + float(np.dot(c_cur, c_cur)) / float(D))

        Wq_m_list, bq_l, Wk_m_list, bk_l, Wv_m_list, bv_l, Wo_l, ck_l, cv_l = [], [], [], [], [], [], [], [], []
        eta_attn_svd = 0.0
        L_attn_scalar = 1.0
        sum_M_ball = 0.0

        for h_i in range(H):
            g_i = h_i // group_rep
            Wqh = Wq_abs[h_i * d_h : (h_i + 1) * d_h]
            bqh = bq[h_i * d_h : (h_i + 1) * d_h]
            Wkg = Wk_abs[g_i * d_h : (g_i + 1) * d_h]
            bkg = bk[g_i * d_h : (g_i + 1) * d_h]
            Wvg = Wv_abs[g_i * d_h : (g_i + 1) * d_h]
            bvg = bv[g_i * d_h : (g_i + 1) * d_h]
            Woh = Wo[:, h_i * d_h : (h_i + 1) * d_h]

            op_ov = float(np.linalg.norm(Woh @ Wvg, ord=2))
            op_q = float(np.linalg.norm(Wqh, ord=2))
            op_k = float(np.linalg.norm(Wkg, ord=2))
            m_self = float(np.linalg.norm(Woh @ (Wvg @ xa_ref + bvg))) + op_ov * rho_a
            qn_b = float(np.linalg.norm(Wqh @ xa_ref + bqh)) + op_q * rho_a
            kn_self = float(np.linalg.norm(Wkg @ xa_ref + bkg)) + op_k * rho_a

            if T_ctx > 0:
                Wkr = Wk[g_i * d_h : (g_i + 1) * d_h]
                Wvr = Wv[g_i * d_h : (g_i + 1) * d_h]
                kc = np.stack([_apply_rope_split_half(Wkr @ ctx_norm[t] + bkg, t, rope_theta) for t in range(T_ctx)], axis=0)
                vc = (ctx_norm @ Wvr.T) + bvg[None, :]
                m_ctx = float(np.max(np.linalg.norm(vc @ Woh.T, axis=1)))
                kc_max = float(np.max(np.linalg.norm(kc, axis=1)))
            else:
                kc = np.zeros((0, d_h), dtype=np.float64)
                vc = np.zeros((0, d_h), dtype=np.float64)
                m_ctx = 0.0
                kc_max = 0.0

            Mh_b = max(m_self, m_ctx)
            sum_M_ball += Mh_b
            km_b = max(kc_max, kn_self)
            L_sc = max(kc_max * op_q, kn_self * op_q + qn_b * op_k) / math.sqrt(float(d_h))
            L_attn_scalar += (op_ov + Mh_b * L_sc) * L_rms_a

            Wqs, Wks, Wvs = Wqh @ Q_attn.T, Wkg @ Q_attn.T, Wvg @ Q_attn.T
            eta_attn_svd += (
                float(np.linalg.norm(Woh @ (Wvg - Wvs @ Q_attn), ord=2)) * rho_a
                + Mh_b * (km_b * float(np.linalg.norm(Wqh - Wqs @ Q_attn, ord=2))
                          + qn_b * float(np.linalg.norm(Wkg - Wks @ Q_attn, ord=2))) * rho_a / math.sqrt(float(d_h))
            )

            Wq_m_list.append(np.hstack([Wqs, np.zeros((d_h, 1))]).astype(np.float32))
            bq_l.append(bqh.astype(np.float32))
            Wk_m_list.append(np.hstack([Wks, np.zeros((d_h, 1))]).astype(np.float32))
            bk_l.append(bkg.astype(np.float32))
            Wv_m_list.append(np.hstack([Wvs, np.zeros((d_h, 1))]).astype(np.float32))
            bv_l.append(bvg.astype(np.float32))
            Wo_l.append(Woh.astype(np.float32))
            ck_l.append(kc.astype(np.float32))
            cv_l.append(vc.astype(np.float32))

        eta_attn = eta_attn_svd + 24.0 * U_FP32 * (sum_M_ball + float(np.linalg.norm(c_cur)) + 1.0)

        # Stage 2 (`SwiGLU` with 1st-Order Jacobian Folding `ENS38` around `h_mid_center`!)
        rad_mid = float(np.linalg.norm(aux["J_stage1"] @ M_cur, ord=2)) * r0 + float(np.linalg.norm(aux["J_stage1"], ord=2)) * delta_mic + eta_attn
        m_clear_m = max(float(np.linalg.norm(h_mid_center)) - rad_mid, math.sqrt(float(D) * rms_eps))
        L_rms_m = R_sat / m_clear_m
        rho_m = L_rms_m * rad_mid
        xm_ref = h_mid_center / math.sqrt(rms_eps + float(np.dot(h_mid_center, h_mid_center)) / float(D))

        Wg_m_abs, Wu_m_abs = Wg * g_m[None, :], Wu * g_m[None, :]
        k_tot = Wg.shape[0]
        k_keep_m = min(max(1, int(keep_mlp_neurons)), k_tot)
        sc_m = (
            np.abs(_silu_f64(Wg_m_abs @ xm_ref) * (Wu_m_abs @ xm_ref)) * np.linalg.norm(Wd, axis=0)
            + 1e-3 * np.linalg.norm(Wg_m_abs, axis=1) * np.linalg.norm(Wu_m_abs, axis=1) * np.linalg.norm(Wd, axis=0)
        )
        ord_m = np.argsort(sc_m)[::-1]
        kept_m = np.sort(ord_m[:k_keep_m])
        pruned_m = np.sort(ord_m[k_keep_m:])

        Wg_mK, Wu_mK, Wd_K = Wg_m_abs[kept_m], Wu_m_abs[kept_m], Wd[:, kept_m]
        op_Wd_K = float(np.linalg.norm(Wd_K, ord=2)) * (1.0 + 1e-12)

        Q_mlp = _build_anchor_augmented_orthonormal_basis(
            h_mid_center[None, :],
            np.vstack([Wg_mK, Wu_mK]),
            r_mlp,
        )
        rm = Q_mlp.shape[0]
        ratio_m = float(D) / float(rm + 1)
        Wg_mQ, Wu_mQ = Wg_mK @ Q_mlp.T, Wu_mK @ Q_mlp.T

        # Build an auxiliary block dict representing the subspace-projected micro-core `G_core`
        # so `compute_decoder_block_forward_and_jacobian` computes `G_core(c_cur)` and `DG_core(c_cur)` EXACTLY!
        P_a = Q_attn.T @ Q_attn
        P_m = Q_mlp.T @ Q_mlp
        core_bw = {
            "g_a": np.ones(D, dtype=np.float64),
            "Wq": Wq_abs @ P_a,
            "Wk": Wk_abs @ P_a,
            "Wv": Wv_abs @ P_a,
            "Wo": Wo,
            "bq": bq,
            "bk": bk,
            "bv": bv,
            "g_m": np.ones(D, dtype=np.float64),
            "Wg": Wg_mK @ P_m,
            "Wu": Wu_mK @ P_m,
            "Wd": Wd_K,
            "H": H,
            "G": G,
            "rms_eps": rms_eps,
            "rope_theta": rope_theta,
        }
        # Note: `ctx` in `G_core` uses exact cached `ctx_norm` keys/vals, so evaluate `G_core` with `ctx` scaled by `g_a`!
        # Even cleaner: compute `J_core` wrt `c_cur` using `core_bw` where prefix `ctx` is overridden by cached `ck_l, cv_l`:
        # Since prefix `ck_l, cv_l` are constant wrt `h_in`, let's pass `ctx_core = ctx * g_a[None, :]`? No, `_rmsnorm_vec` normalizes `ctx`,
        # so let's build the stage with zero correction first, and compute exact `DG_core` via `_compute_core_jacobian`!
        proto_stage = CompiledBlockMicroStage(
            Q_attn=Q_attn,
            r_attn=ra,
            attn_eps_comp_b32=ratio_a * rms_eps,
            attn_gain_comp_b32=math.sqrt(ratio_a),
            W_q_micro_b32=np.stack(Wq_m_list, axis=0),
            b_q_b32=np.stack(bq_l, axis=0),
            W_k_micro_b32=np.stack(Wk_m_list, axis=0),
            b_k_b32=np.stack(bk_l, axis=0),
            W_v_micro_b32=np.stack(Wv_m_list, axis=0),
            b_v_b32=np.stack(bv_l, axis=0),
            W_o_b32=np.stack(Wo_l, axis=0),
            ctx_keys_rot_b32=np.stack(ck_l, axis=0),
            ctx_vals_b32=np.stack(cv_l, axis=0),
            head_dim=d_h,
            rope_theta=rope_theta,
            query_pos=T_ctx,
            Q_mlp=Q_mlp,
            r_mlp=rm,
            mlp_eps_comp_b32=ratio_m * rms_eps,
            mlp_gain_comp_b32=math.sqrt(ratio_m),
            W_gate_micro_b32=np.hstack([Wg_mQ, np.zeros((k_keep_m, 1))]).astype(np.float32),
            W_up_micro_b32=np.hstack([Wu_mQ, np.zeros((k_keep_m, 1))]).astype(np.float32),
            W_down_kept_b32=Wd_K.astype(np.float32),
            c_in_center_b32=c_cur.astype(np.float32),
            J_blk_corr_b32=np.zeros((D, D), dtype=np.float32),
            b_blk_corr_b32=np.zeros(D, dtype=np.float32),
        )
        # Compute `g_core(c_cur)` and analytical `J_core(c_cur)`:
        # Notice at `c_cur` (`c_cur in span(Q_attn)`!), `||c_cur - P_a c_cur|| = 0`, and its gradient is ALSO `0`!
        # Specifically, `d/dh ||(I - P) h||` is `0` on `span(Q)` (smoothly bounded by `1`, and `last_col == 0` in `W_micro`!).
        # Since the `(r+1)`-th column of `W_micro` is `0` and `(r+1)`-width `RMSNorm` equals ambient `1 / rms(h)` IDENTICALLY (`ENS21a`!),
        # `proto_stage.forward_core_f64(h)` is ALGEBRAICALLY IDENTICAL to an ambient block with `(Wq_m[:,:ra]@Q_attn, ...)` and cached `ck_l, cv_l`!
        g_core_center = proto_stage.forward_core_f64(c_cur)
        # Exact analytical Jacobian of `proto_stage.forward_core_f64` at `c_cur` (via `ENS21a` identity!):
        _, J_rn_u = _rmsnorm_value_and_jacobian(c_cur, np.ones(D, dtype=np.float64), rms_eps)
        hn_u = c_cur / math.sqrt(rms_eps + float(np.dot(c_cur, c_cur)) / float(D))
        R_qp = _rope_matrix(d_h, T_ctx, rope_theta)
        sc_f = 1.0 / math.sqrt(float(d_h))
        J_core_attn = np.zeros((D, D), dtype=np.float64)
        attn_core_vec = np.zeros(D, dtype=np.float64)
        for idx_h in range(H):
            Wqh_c = proto_stage.W_q_micro_b32[idx_h, :, :ra].astype(np.float64) @ Q_attn
            bqh_c = proto_stage.b_q_b32[idx_h].astype(np.float64)
            Wkg_c = proto_stage.W_k_micro_b32[idx_h, :, :ra].astype(np.float64) @ Q_attn
            bkg_c = proto_stage.b_k_b32[idx_h].astype(np.float64)
            Wvg_c = proto_stage.W_v_micro_b32[idx_h, :, :ra].astype(np.float64) @ Q_attn
            bvg_c = proto_stage.b_v_b32[idx_h].astype(np.float64)
            Woh_c = proto_stage.W_o_b32[idx_h].astype(np.float64)

            qr_c = R_qp @ (Wqh_c @ hn_u + bqh_c)
            Dq_c = R_qp @ Wqh_c
            ks_c = R_qp @ (Wkg_c @ hn_u + bkg_c)
            Dk_c = R_qp @ Wkg_c
            vs_c = Wvg_c @ hn_u + bvg_c
            if T_ctx > 0:
                kc_c = proto_stage.ctx_keys_rot_b32[idx_h].astype(np.float64)
                vc_c = proto_stage.ctx_vals_b32[idx_h].astype(np.float64)
                ak_c = np.vstack([kc_c, ks_c[None, :]])
                av_c = np.vstack([vc_c, vs_c[None, :]])
                Ds_c = np.vstack([sc_f * (kc_c @ Dq_c), sc_f * (ks_c[None, :] @ Dq_c + qr_c[None, :] @ Dk_c)])
            else:
                ak_c = ks_c[None, :]
                av_c = vs_c[None, :]
                Ds_c = sc_f * (ks_c[None, :] @ Dq_c + qr_c[None, :] @ Dk_c)
            s_c = (ak_c @ qr_c) * sc_f
            s_c = s_c - np.max(s_c)
            p_c = np.exp(s_c) / np.sum(np.exp(s_c))
            Dp_c = (np.diag(p_c) - np.outer(p_c, p_c)) @ Ds_c
            hv_c = p_c @ av_c
            Dhv_c = (av_c.T @ Dp_c) + float(p_c[-1]) * Wvg_c
            attn_core_vec = attn_core_vec + (Woh_c @ hv_c)
            J_core_attn = J_core_attn + (Woh_c @ Dhv_c)

        J_core_s1 = np.eye(D, dtype=np.float64) + (J_core_attn @ J_rn_u)
        hm_core = c_cur + attn_core_vec
        mn_core, J_rn_mu = _rmsnorm_value_and_jacobian(hm_core, np.ones(D, dtype=np.float64), rms_eps)
        Wg_c = proto_stage.W_gate_micro_b32[:, :rm].astype(np.float64) @ Q_mlp
        Wu_c = proto_stage.W_up_micro_b32[:, :rm].astype(np.float64) @ Q_mlp
        Wd_c = proto_stage.W_down_kept_b32.astype(np.float64)
        gp_c = Wg_c @ mn_core
        up_c = Wu_c @ mn_core
        sp_c, dsp_c = _silu_f64(gp_c), _silu_deriv_f64(gp_c)
        J_core_mlp = Wd_c @ ((dsp_c * up_c)[:, None] * Wg_c + sp_c[:, None] * Wu_c)
        J_core_blk = (np.eye(D, dtype=np.float64) + J_core_mlp @ J_rn_mu) @ J_core_s1

        b_blk_corr = c_next - g_core_center
        J_blk_corr = J_blk - J_core_blk
        b_blk_corr_b32 = b_blk_corr.astype(np.float32)
        J_blk_corr_b32 = J_blk_corr.astype(np.float32)

        # Second-order block curvature `H_blk` (`ENS38` quadratic Hessian bound on `G_blk` & `G_core`)
        schur_all = compute_schur_hadamard_diag_bound(Wg_m_abs, Wu_m_abs)["schur_bound"]
        L_mlp_scalar = 1.0 + 3.0 * R_sat * float(np.linalg.norm(Wd, ord=2)) * math.sqrt(schur_all) * L_rms_m
        L_blk_scalar = L_mlp_scalar * L_attn_scalar
        L_scalar_product *= L_blk_scalar

        H_blk = float(np.linalg.norm(Wd, ord=2)) * math.sqrt(schur_all) * (L_rms_m ** 2) * 5.0 + (L_attn_scalar * L_rms_a)
        # Because `b_blk_corr` matches 0-th order and `J_blk_corr` matches 1st-order `DG_blk(c_cur)` identically,
        # stage discrepancy `eta_blk` is PURELY quadratic `O(rad_in_dir^2)` + `Binary32` rounding (`ENS38`)!
        dq_J_op = float(np.linalg.norm(J_blk_corr_b32.astype(np.float64) - J_blk_corr, ord=2))
        dq_b = float(np.linalg.norm(b_blk_corr_b32.astype(np.float64) - b_blk_corr))
        eta_blk_b32 = dq_b + dq_J_op * rad_in_dir + 32.0 * U_FP32 * (float(np.linalg.norm(c_next)) + sum_M_ball + 1.0)
        eta_blk = H_blk * (rad_in_dir ** 2) + eta_blk_b32

        # `ENS41` directional residual recurrence:
        delta_next = op_J_blk * delta_mic + 0.5 * H_blk * (rad_in_dir ** 2) + eta_blk

        compiled_stages.append(
            CompiledBlockMicroStage(
                Q_attn=Q_attn,
                r_attn=ra,
                attn_eps_comp_b32=ratio_a * rms_eps,
                attn_gain_comp_b32=math.sqrt(ratio_a),
                W_q_micro_b32=proto_stage.W_q_micro_b32,
                b_q_b32=proto_stage.b_q_b32,
                W_k_micro_b32=proto_stage.W_k_micro_b32,
                b_k_b32=proto_stage.b_k_b32,
                W_v_micro_b32=proto_stage.W_v_micro_b32,
                b_v_b32=proto_stage.b_v_b32,
                W_o_b32=proto_stage.W_o_b32,
                ctx_keys_rot_b32=proto_stage.ctx_keys_rot_b32,
                ctx_vals_b32=proto_stage.ctx_vals_b32,
                head_dim=d_h,
                rope_theta=rope_theta,
                query_pos=T_ctx,
                Q_mlp=Q_mlp,
                r_mlp=rm,
                mlp_eps_comp_b32=ratio_m * rms_eps,
                mlp_gain_comp_b32=math.sqrt(ratio_m),
                W_gate_micro_b32=proto_stage.W_gate_micro_b32,
                W_up_micro_b32=proto_stage.W_up_micro_b32,
                W_down_kept_b32=proto_stage.W_down_kept_b32,
                c_in_center_b32=c_cur.astype(np.float32),
                J_blk_corr_b32=J_blk_corr_b32,
                b_blk_corr_b32=b_blk_corr_b32,
            )
        )
        per_block_stats.append({
            "block": blk_idx,
            "op_J_blk": op_J_blk,
            "L_blk_scalar": L_blk_scalar,
            "eta_blk": eta_blk,
            "delta_after_blk": delta_next,
        })

        c_cur = c_next
        M_cur = J_blk @ M_cur
        delta_mic = delta_next

    c_out = c_cur
    M_K = M_cur
    op_M_K = float(np.linalg.norm(M_K, ord=2))

    # Materialize final `kappa = 1` Hahn-Jordan `Binary32` Softmax-Quotient head (`ENS43`)
    max_coord = max(1.0, float(np.max(np.abs(c_out)) + op_M_K * r0 + delta_mic + 1.0))
    head_mat = materialize_optimal_b32_classifier(
        W_U_quot,
        np.zeros(num_classes, dtype=np.float64),
        box_bound_B=max_coord,
    )
    clf_head = head_mat["classifier"]
    Delta_head = float(head_mat["error_envelope_fp32"])

    def forward_ambient_stack(x: np.ndarray) -> np.ndarray:
        h = np.asarray(x, dtype=np.float64).ravel()
        for idx_b, bw in enumerate(blocks_weights):
            ctx_l = None if prefix_context_per_layer is None else prefix_context_per_layer[idx_b]
            h, _, _ = compute_decoder_block_forward_and_jacobian(bw, h, prefix_context_states=ctx_l)
        return W_U_quot @ h

    def forward_micro_stack_b32(x: np.ndarray) -> np.ndarray:
        h = np.asarray(x, dtype=np.float64).ravel()
        for stg in compiled_stages:
            h = stg.forward_b32(h)
        return clf_head.evaluate_rounded(h.astype(np.float32), order="pairwise", fmt="fp32")

    # `ENS43`: Directional adjoint-pullback margin verification vs naive scalar `L_scalar_product`!
    sc_center = W_U_quot @ c_out
    y_win = int(np.argmax(sc_center))
    dir_clearances: list[float] = []
    scalar_clearances: list[float] = []
    L_U = float(np.max(np.linalg.norm(W_U_quot, axis=1)))

    for y in range(num_classes):
        if y == y_win:
            continue
        u_pair = W_U_quot[y_win] - W_U_quot[y]
        center_gap = float(np.dot(u_pair, c_out))
        B_pull_y = float(np.linalg.norm(u_pair @ M_K)) * (1.0 + 1e-12)
        req_dir = B_pull_y * r0 + float(np.linalg.norm(u_pair)) * delta_mic + 2.0 * Delta_head
        dir_clearances.append(center_gap - req_dir)
        # Scalar baseline subtracts `2 * L_U * L_scalar_product * r0`!
        scalar_clearances.append(center_gap - 2.0 * L_U * L_scalar_product * r0 - 2.0 * L_U * delta_mic)

    min_dir_clearance = min(dir_clearances)
    min_scalar_clearance = min(scalar_clearances)
    is_deciding_directional = bool(min_dir_clearance > 0.0)
    is_deciding_scalar = bool(min_scalar_clearance > 0.0)

    cert_obj = None
    if is_deciding_directional:
        cert_obj = decide(
            kind="native-class-enclosure",
            theorem="AlgebraicInference.Geometry.DirectionalAffineTubeMultiBlockComposition.directional_pullback_margin_ball_strictWinner",
            emitted={
                "directional_margin_clearance": Fraction(min_dir_clearance),
                "scalar_over_directional_gain": Fraction(max(L_scalar_product, 1e-12) / max(op_M_K, 1e-12)),
            },
            claims=(
                ("multi-block directional pullback margin clearance positive", "directional_margin_clearance", ">", 0),
                ("composed operator norm strictly smaller than scalar Lipschitz product", "scalar_over_directional_gain", ">", 1),
            ),
        )

    return {
        "status": "CERTIFIED_MULTIBLOCK_DIRECTIONAL_B32" if is_deciding_directional else "UNDECIDED_MULTIBLOCK",
        "num_blocks_K": K_blocks,
        "is_deciding_directional": is_deciding_directional,
        "is_deciding_scalar_naive": is_deciding_scalar,
        "min_directional_clearance": min_dir_clearance,
        "min_scalar_clearance": min_scalar_clearance,
        "op_M_K_composed": op_M_K,
        "L_scalar_product": L_scalar_product,
        "directional_gain_ratio": float(L_scalar_product / max(op_M_K, 1e-15)),
        "delta_mic_final": delta_mic,
        "Delta_head": Delta_head,
        "winner_class": y_win,
        "forward_ambient_stack": forward_ambient_stack,
        "forward_micro_stack_b32": forward_micro_stack_b32,
        "per_block_stats": per_block_stats,
        "certificate": cert_obj,
    }


def load_hf_safetensors_block_weights(model_dir: str | Path, layer_indices: Sequence[int]) -> list[dict[str, Any]]:
    """Read `K` decoder blocks read-only via `PureSafetensorsReader`."""
    root = Path(model_dir)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    H = int(cfg["num_attention_heads"])
    G = int(cfg.get("num_key_value_heads", H))
    D = int(cfg["hidden_size"])
    d_h = D // H
    rms_eps = float(cfg.get("rms_norm_eps", 1e-5))
    rope_theta = float(cfg.get("rope_theta", 10000.0))

    reader = PureSafetensorsReader(root)
    blocks: list[dict[str, Any]] = []
    for l_idx in layer_indices:
        pfx = f"model.layers.{int(l_idx)}"
        bq = reader.get_tensor(f"{pfx}.self_attn.q_proj.bias") if f"{pfx}.self_attn.q_proj.bias" in reader.shard_map else np.zeros(H * d_h)
        bk = reader.get_tensor(f"{pfx}.self_attn.k_proj.bias") if f"{pfx}.self_attn.k_proj.bias" in reader.shard_map else np.zeros(G * d_h)
        bv = reader.get_tensor(f"{pfx}.self_attn.v_proj.bias") if f"{pfx}.self_attn.v_proj.bias" in reader.shard_map else np.zeros(G * d_h)
        blocks.append({
            "g_a": reader.get_tensor(f"{pfx}.input_layernorm.weight"),
            "Wq": reader.get_tensor(f"{pfx}.self_attn.q_proj.weight"),
            "Wk": reader.get_tensor(f"{pfx}.self_attn.k_proj.weight"),
            "Wv": reader.get_tensor(f"{pfx}.self_attn.v_proj.weight"),
            "Wo": reader.get_tensor(f"{pfx}.self_attn.o_proj.weight"),
            "bq": bq,
            "bk": bk,
            "bv": bv,
            "g_m": reader.get_tensor(f"{pfx}.post_attention_layernorm.weight"),
            "Wg": reader.get_tensor(f"{pfx}.mlp.gate_proj.weight"),
            "Wu": reader.get_tensor(f"{pfx}.mlp.up_proj.weight"),
            "Wd": reader.get_tensor(f"{pfx}.mlp.down_proj.weight"),
            "H": H,
            "G": G,
            "rms_eps": rms_eps,
            "rope_theta": rope_theta,
        })
    return blocks


# =============================================================================
# 3. Speculative Multi-Chart `Binary32` Micro-Atlas & `OUT_OF_ATLAS` Runtime Guard (`ENS45-ENS46`)
# =============================================================================


@dataclass(frozen=True)
class CertifiedMicroChart:
    """Single certified chart `(c_m, r_m, Q_m, forward_micro_b32)` inside a speculative micro-atlas."""

    chart_id: int
    center: np.ndarray
    radius: float
    Q_basis: np.ndarray  # contains `center` in `span(Q_basis)` (`ENS27` / `ENS45a`)!
    forward_micro_b32: Callable[[np.ndarray], np.ndarray]


class SpeculativeMultiChartMicroAtlas:
    """Multi-chart `Binary32` CPU reflex with runtime `(r + 1)` complement-norm screen & host fallback (`ENS45-ENS46`)."""

    def __init__(self, charts: Sequence[CertifiedMicroChart], host_forward: Callable[[np.ndarray], np.ndarray]):
        _require(len(charts) >= 1, "SpeculativeMultiChartMicroAtlas requires >= 1 chart")
        self.charts = tuple(charts)
        self.host_forward = host_forward

    def query(self, x: np.ndarray, *, allow_host_fallback: bool = True) -> dict[str, Any]:
        xv = np.asarray(x, dtype=np.float64).ravel()
        rejected_by_complement = 0
        for ch in self.charts:
            # Stage-1 fast screen (`ENS45a`: `complement_norm_exceeds_implies_outside_ball`):
            c_proj = ch.Q_basis @ xv
            orth_norm = float(np.linalg.norm(xv - ch.Q_basis.T @ c_proj))
            if orth_norm > ch.radius + 1e-13:
                rejected_by_complement += 1
                continue
            # Stage-2 exact Euclidean ball test `x in closedBall(c_m, r_m)`:
            if float(np.linalg.norm(xv - ch.center)) <= ch.radius + 1e-15:
                logits_b32 = ch.forward_micro_b32(xv)
                return {
                    "mode": "FAST_ATLAS_HIT",
                    "chart_id": ch.chart_id,
                    "decision": int(np.argmax(logits_b32)),
                    "logits": logits_b32,
                    "rejected_by_complement": rejected_by_complement,
                }

        if allow_host_fallback:
            logits_host = self.host_forward(xv)
            return {
                "mode": "OUT_OF_ATLAS_HOST_FALLBACK",
                "chart_id": None,
                "decision": int(np.argmax(logits_host)),
                "logits": logits_host,
                "rejected_by_complement": rejected_by_complement,
            }

        # Unsafe unguarded nearest-chart adversary (for planted fail control!)
        dists = [float(np.linalg.norm(xv - ch.center)) for ch in self.charts]
        best = self.charts[int(np.argmin(dists))]
        logits_forced = best.forward_micro_b32(xv)
        return {
            "mode": "FORCED_UNGUARDED_ATLAS",
            "chart_id": best.chart_id,
            "decision": int(np.argmax(logits_forced)),
            "logits": logits_forced,
            "rejected_by_complement": rejected_by_complement,
        }


# =============================================================================
# 4. Dual-Target `BF16` `.safetensors` Slot-Graft & Isometric Subcircuit Transplant (`ENS47-ENS48`)
# =============================================================================


def dual_deploy_bf16_safetensors_and_b32_micronet(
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
    protected_centers: np.ndarray,
    protected_radii: np.ndarray,
    active_center: np.ndarray,
    active_radius: float,
    target_new_class: int,
) -> dict[str, Any]:
    """Emit BOTH a standalone `Binary32` micro-executable AND a true 16-bit `BF16` `.safetensors`
    slot-grafted host layer on disk, verifying `0.0` cross-slot ghost leakage and joint `ENS47` flip/preservation.
    """
    ed = cleanroom_edit_and_dual_graft(
        rms_gamma,
        W_gate,
        W_up,
        W_down,
        U_quotient,
        Q_basis,
        kept_idx,
        pruned_idx,
        alpha_edit_subspace,
        lam_edit,
        d_patch_hidden,
        rms_eps=rms_eps,
        b_fold_logits=b_fold_logits,
        protected_centers=protected_centers,
        protected_radii=protected_radii,
        active_center=active_center,
        active_radius=active_radius,
        target_new_class=target_new_class,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        shard_path = Path(tmpdir) / "grafted_host_bf16.safetensors"
        write_safetensors_file(
            shard_path,
            {
                "mlp.gate_proj.weight": (ed["Wg_host_grafted"], "BF16"),
                "mlp.up_proj.weight": (ed["Wu_host_grafted"], "BF16"),
                "mlp.down_proj.weight": (ed["Wd_host_grafted"], "BF16"),
            },
        )
        reader = PureSafetensorsReader(shard_path)
        Wg_bf16 = reader.get_tensor("mlp.gate_proj.weight")
        Wu_bf16 = reader.get_tensor("mlp.up_proj.weight")
        Wd_bf16 = reader.get_tensor("mlp.down_proj.weight")

    r_ed = np.atleast_2d(alpha_edit_subspace).shape[0]
    slots_zero = pruned_idx[2 * r_ed :]
    # Verify `q(0) = 0` exact zero survival on vacated slots in serialized `BF16` (`WV8_13`)!
    zero_slot_max = 0.0
    if slots_zero.size > 0:
        zero_slot_max = float(
            max(
                np.max(np.abs(Wg_bf16[slots_zero])),
                np.max(np.abs(Wu_bf16[slots_zero])),
                np.max(np.abs(Wd_bf16[:, slots_zero])),
            )
        )

    b_fold = np.zeros(U_quotient.shape[0], dtype=np.float64) if b_fold_logits is None else np.asarray(b_fold_logits, dtype=np.float64).ravel()

    def forward_bf16_host(x: np.ndarray) -> np.ndarray:
        xn = _rmsnorm_vec(np.asarray(x, dtype=np.float64).ravel(), rms_gamma, rms_eps)
        return U_quotient @ (Wd_bf16 @ (_silu_f64(Wg_bf16 @ xn) * (Wu_bf16 @ xn))) + b_fold

    c_act = np.asarray(active_center, dtype=np.float64).ravel()
    sc_base = ed["forward_base_source"](c_act)
    ideal_act = sc_base + ed["eval_Q_exact"](c_act) * ed["d_patch_logits"]

    eps_b32 = float(np.max(np.abs(ed["edited_micronet"].forward_micro_b32(c_act) - ideal_act))) + 1e-3
    eps_bf16 = float(np.max(np.abs(forward_bf16_host(c_act) - ideal_act))) + 1e-3
    joint_certified = bool(
        ed["active_tau_lb"] > 0.0
        and ed["active_alpha_contrast"] > 0.0
        and (ed["active_B_def"] + 2.0 * max(eps_b32, eps_bf16)) < (ed["active_tau_lb"] * ed["active_alpha_contrast"])
    )

    prot_ok_both = True
    for p_c in np.atleast_2d(protected_centers):
        y_base = int(np.argmax(ed["forward_base_source"](p_c)))
        y_32 = int(np.argmax(ed["edited_micronet"].forward_micro_b32(p_c)))
        y_16 = int(np.argmax(forward_bf16_host(p_c)))
        if y_32 != y_base or y_16 != y_base:
            prot_ok_both = False

    y_act_32 = int(np.argmax(ed["edited_micronet"].forward_micro_b32(c_act)))
    y_act_16 = int(np.argmax(forward_bf16_host(c_act)))

    return {
        "zero_slot_bf16_max_leak": zero_slot_max,
        "eps_b32_center": eps_b32,
        "eps_bf16_center": eps_bf16,
        "joint_certified_ens47": joint_certified,
        "protected_preserved_both": prot_ok_both,
        "active_flipped_b32": (y_act_32 == int(target_new_class)),
        "active_flipped_bf16": (y_act_16 == int(target_new_class)),
        "forward_bf16_host": forward_bf16_host,
        "edited_micronet": ed["edited_micronet"],
    }


def transplant_subcircuit_isometric(
    Q_donor: np.ndarray,
    U_iso: np.ndarray,
    alpha_donor: np.ndarray,
    lam_donor: np.ndarray,
    d_patch_logits: np.ndarray,
    *,
    rms_eps: float = 1e-5,
) -> dict[str, Any]:
    """Transplant Donor A's canonical `(r + 1)` antipodal `SwiGLU` subcircuit into Host B via
    linear isometry `U_iso : R^{D_B x D_A}` (`U_iso^T U_iso = I_{D_A}`) (`ENS48`).
    """
    Qd = np.atleast_2d(np.asarray(Q_donor, dtype=np.float64))
    U = np.asarray(U_iso, dtype=np.float64)
    alpha = np.atleast_2d(np.asarray(alpha_donor, dtype=np.float64))
    lam = np.asarray(lam_donor, dtype=np.float64).ravel()
    d_log = np.asarray(d_patch_logits, dtype=np.float64).ravel()

    r, D_A = Qd.shape
    D_B, D_A2 = U.shape
    _require(D_A == D_A2 and D_B >= D_A, "Isometry shape mismatch in transplant_subcircuit_isometric")
    iso_err = float(np.max(np.abs(U.T @ U - np.eye(D_A))))
    _require(iso_err < 1e-10, f"U_iso is not an isometry: max |U^T U - I| = {iso_err}")

    Q_host = Qd @ U.T  # `q_B[j] = U @ q_A[j]` (`r x D_B`)!
    w_A = alpha @ Qd
    w_B = alpha @ Q_host

    def compressed_vec_A(x_A: np.ndarray) -> np.ndarray:
        xv = np.asarray(x_A, dtype=np.float64).ravel()
        c = Qd @ xv
        return np.concatenate([c, np.array([float(np.linalg.norm(xv - Qd.T @ c))])])

    def compressed_vec_B(x_B: np.ndarray) -> np.ndarray:
        xv = np.asarray(x_B, dtype=np.float64).ravel()
        c = Q_host @ xv
        return np.concatenate([c, np.array([float(np.linalg.norm(xv - Q_host.T @ c))])])

    def eval_donor_write(x_A: np.ndarray) -> np.ndarray:
        xv = np.asarray(x_A, dtype=np.float64).ravel()
        rms = math.sqrt(float(rms_eps) + float(np.dot(xv, xv)) / float(D_A))
        g = (w_A @ xv) / rms
        q_val = float(np.sum(_silu_f64(g) * (lam * g) + _silu_f64(-g) * (-(lam * g))))
        return q_val * d_log

    def eval_host_transplanted_write(x_B: np.ndarray, *, scale_D_match: bool = True) -> np.ndarray:
        xv = np.asarray(x_B, dtype=np.float64).ravel()
        denom_D = float(D_A) if scale_D_match else float(D_B)
        rms = math.sqrt(float(rms_eps) + float(np.dot(xv, xv)) / denom_D)
        g = (w_B @ xv) / rms
        q_val = float(np.sum(_silu_f64(g) * (lam * g) + _silu_f64(-g) * (-(lam * g))))
        return q_val * d_log

    return {
        "Q_host": Q_host,
        "compressed_vec_A": compressed_vec_A,
        "compressed_vec_B": compressed_vec_B,
        "eval_donor_write": eval_donor_write,
        "eval_host_transplanted_write": eval_host_transplanted_write,
    }
