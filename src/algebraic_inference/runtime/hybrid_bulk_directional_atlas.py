"""Hybrid Active-Slot + Folded-Bulk MLP Compression, Pairwise Directional Certification,
Dunkl-Williams Growing-Norm Depth Damping & SmoothQuant INT8 Specialist-Slot Engine.

Pure stdlib + NumPy, DLL-free, `-O`-safe, zero organism imports. Executable counterpart to:
  - `kernel/lean/AtlasTheory/RDT/HybridBulkFoldingAndDirectionalCertification.lean`
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def _gelu_new(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def smoothquant_int8_matmul_factors(
    X_calib: np.ndarray,
    W: np.ndarray,
    alpha: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute SmoothQuant diagonal gauge `g` (`QuantizedTopKSmoothQuantMinimax`) and symmetric INT8 weight factors.

    Returns `(g, W_q_dequant, scale_per_col, rel_err_calib)` so `X @ W == (X / g) @ (g[:, None] * W)`.
    """
    X = np.asarray(X_calib, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    x_max = np.maximum(np.max(np.abs(X), axis=0), 1e-6)
    w_max = np.maximum(np.max(np.abs(W), axis=1), 1e-6)
    g = (x_max ** alpha) / (w_max ** (1.0 - alpha))
    g = np.clip(g, 1e-3, 1e3)
    W_s = g[:, None] * W
    # Per-output-channel symmetric INT8 quantization (`[-127, 127]`)
    s_col = np.maximum(np.max(np.abs(W_s), axis=0), 1e-12) / 127.0
    W_int8 = np.clip(np.round(W_s / s_col[None, :]), -127, 127)
    W_s_deq = W_int8 * s_col[None, :]
    # Fold `g` back into float64 equivalent for exact comparison (`X @ (W_s_deq / g[:, None])`)
    W_eff = W_s_deq / g[:, None]
    y_true = X @ W
    y_q = X @ W_eff
    rel_err = float(np.linalg.norm(y_q - y_true) / max(float(np.linalg.norm(y_true)), 1e-12))
    return g, W_eff, s_col, rel_err


def fit_nonlinear_residual_hybrid_mlp(
    Z_calib: np.ndarray,
    fcW: np.ndarray,
    fcb: np.ndarray,
    pjW: np.ndarray,
    pjb: np.ndarray,
    k_slots: int,
    rank_bulk: int,
    ridge_scale: float = 0.5,
    quantize_slots_int8: bool = False,
) -> dict[str, Any]:
    """Partition an MLP's `M` neurons into `S_act` (`k_slots` nonlinear specialists ranked by pure
    nonlinear residual output energy `E[eta_j^2] * ||pjW_j||^2`, law `G1b`) + `S_bulk` (`M - k_slots`
    neurons folded into ONE rank-`rank_bulk` affine trunk, `0` GELUs!).
    """
    Z = np.asarray(Z_calib, dtype=np.float64)  # [N, D]
    fcW = np.asarray(fcW, dtype=np.float64)    # [D, M]
    fcb = np.asarray(fcb, dtype=np.float64)    # [M]
    pjW = np.asarray(pjW, dtype=np.float64)    # [M, D]
    pjb = np.asarray(pjb, dtype=np.float64)    # [D]
    N, D = Z.shape
    M = fcW.shape[1]

    pre = Z @ fcW + fcb[None, :]
    act = _gelu_new(pre)  # [N, M]

    # Exact linear fit of every neuron's activation onto `Z` to isolate PURE nonlinear residual `eta_j`!
    zm = np.mean(Z, axis=0)
    Z0 = Z - zm[None, :]
    am = np.mean(act, axis=0)
    A0 = act - am[None, :]
    lam = ridge_scale * float(np.mean(np.sum(Z0 * Z0, axis=0))) + 1e-6
    # Ridge projection operator `P_ridge = Z0 (Z0^T Z0 + lam I)^-1 Z0^T` computed cleanly via `(D x D)` solve
    R_mat = np.linalg.solve(Z0.T @ Z0 + lam * np.eye(D), Z0.T)  # [D, N]
    W_act_lin = R_mat @ A0  # [D, M]
    eta = A0 - (Z0 @ W_act_lin)  # [N, M] pure nonlinear residual of every neuron!

    # Rank neurons by pure nonlinear output energy `mean(eta_j^2) * ||pjW_j||^2` (`G1b`)!
    pj_sq = np.sum(pjW * pjW, axis=1)  # [M]
    nl_energy = np.mean(eta * eta, axis=0) * pj_sq
    total_nl_energy = float(np.sum(nl_energy))

    k_keep = max(0, min(int(k_slots), M))
    order = np.argsort(nl_energy)[::-1]
    s_act = np.sort(order[:k_keep])
    s_bulk = np.sort(order[k_keep:])

    kept_nl_frac = float(np.sum(nl_energy[s_act]) / max(total_nl_energy, 1e-18)) if k_keep > 0 else 0.0

    # Fold the ENTIRE bulk `S_bulk` (`M - k_keep` neurons + output bias `pjb`) into ONE rank-`rank_bulk` affine trunk!
    if len(s_bulk) > 0:
        Y_bulk = act[:, s_bulk] @ pjW[s_bulk, :] + pjb[None, :]
    else:
        Y_bulk = np.broadcast_to(pjb[None, :], (N, D)).copy()
    ym_bulk = np.mean(Y_bulk, axis=0)
    W_bulk = R_mat @ (Y_bulk - ym_bulk[None, :])  # [D, D]
    r_b = max(0, min(int(rank_bulk), D))
    if r_b > 0:
        U, S, Vt = np.linalg.svd(W_bulk, full_matrices=False)
        US_bulk = U[:, :r_b] * S[None, :r_b]
        Vt_bulk = Vt[:r_b, :]
    else:
        US_bulk = np.zeros((D, 0), dtype=np.float64)
        Vt_bulk = np.zeros((0, D), dtype=np.float64)

    fcW_act = fcW[:, s_act].copy()
    fcb_act = fcb[s_act].copy()
    pjW_act = pjW[s_act, :].copy()
    slot_q_err_fc = 0.0
    slot_q_err_pj = 0.0
    if quantize_slots_int8 and k_keep > 0:
        _, fcW_act, _, slot_q_err_fc = smoothquant_int8_matmul_factors(Z, fcW_act, alpha=0.5)
        act_q = _gelu_new(Z @ fcW_act + fcb_act[None, :])
        _, pjW_act, _, slot_q_err_pj = smoothquant_int8_matmul_factors(act_q, pjW_act, alpha=0.5)

    return {
        "D": D,
        "M": M,
        "k_slots": k_keep,
        "rank_bulk": r_b,
        "s_act": s_act,
        "s_bulk": s_bulk,
        "kept_nl_energy_fraction": kept_nl_frac,
        "zm": zm,
        "ym_bulk": ym_bulk,
        "US_bulk": US_bulk,
        "Vt_bulk": Vt_bulk,
        "fcW_act": fcW_act,
        "fcb_act": fcb_act,
        "pjW_act": pjW_act,
        "quantize_slots_int8": quantize_slots_int8,
        "slot_q_err_fc": slot_q_err_fc,
        "slot_q_err_pj": slot_q_err_pj,
    }


def eval_hybrid_mlp(layer_hyb: dict[str, Any], Z: np.ndarray) -> np.ndarray:
    """Evaluate the `S_act ⊔ S_bulk` hybrid MLP on normalized inputs `Z [n, D]`."""
    Z = np.asarray(Z, dtype=np.float64)
    out = np.broadcast_to(layer_hyb["ym_bulk"][None, :], Z.shape).copy()
    if layer_hyb["rank_bulk"] > 0:
        out += ((Z - layer_hyb["zm"][None, :]) @ layer_hyb["US_bulk"]) @ layer_hyb["Vt_bulk"]
    if layer_hyb["k_slots"] > 0:
        act_s = _gelu_new(Z @ layer_hyb["fcW_act"] + layer_hyb["fcb_act"][None, :])
        out += act_s @ layer_hyb["pjW_act"]
    return out


def audit_directional_vs_symmetric_guard(
    score_comp: np.ndarray,
    score_host: np.ndarray,
    d_pair_bound: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit `G2`: compare symmetric `2 * d_sym < m_comp` against pairwise directional `d_pair < m_comp(v)`."""
    sc = np.asarray(score_comp, dtype=np.float64)
    sh = np.asarray(score_host, dtype=np.float64)
    top2 = np.argpartition(sc, -2)[-2:]
    top2 = top2[np.argsort(sc[top2])[::-1]]
    w_c, r_c = int(top2[0]), int(top2[1])
    w_h = int(np.argmax(sh))
    m_comp = float(sc[w_c] - sc[r_c])

    # Symmetric centered L_inf guard
    diff = sc - sh
    diff_c = diff - float(np.mean(diff))
    d_sym = float(np.max(np.abs(diff_c)))
    sym_cert = (2.0 * d_sym) < m_comp

    # Exact pairwise directional margin drift `|(sc[w]-sc[v]) - (sh[w]-sh[v])|` vs `sc[w]-sc[v]`
    m_all = float(sc[w_c]) - sc
    m_host_all = float(sh[w_c]) - sh
    actual_pair_drift = np.abs(m_all - m_host_all)
    if d_pair_bound is None:
        d_pair = actual_pair_drift
    else:
        d_pair = np.asarray(d_pair_bound, dtype=np.float64)

    mask = np.ones(len(sc), dtype=bool)
    mask[w_c] = False
    dir_slack = m_all[mask] - d_pair[mask]
    dir_cert = bool(np.all(dir_slack > 0.0))
    bound_valid = bool(np.all(actual_pair_drift[mask] <= d_pair[mask] + 1e-12))

    return {
        "comp_winner": w_c,
        "host_winner": w_h,
        "exact_match": w_c == w_h,
        "m_comp": m_comp,
        "d_sym": d_sym,
        "symmetric_certified": sym_cert,
        "directional_certified": dir_cert,
        "directional_beats_symmetric": dir_cert and (not sym_cert),
        "min_directional_slack": float(np.min(dir_slack)),
        "guard_violation": dir_cert and bound_valid and (w_c != w_h),
    }


def audit_dunkl_williams_depth_damping(
    L_lip: float,
    sigmas: Sequence[float],
) -> dict[str, Any]:
    """Audit `G3`: Dunkl-Williams growing-norm depth damping `prod(1 + L / sigma_j) < (1 + L / sigma_0)^k`."""
    s_arr = [float(x) for x in sigmas]
    if not s_arr:
        raise ValueError("sigmas must be non-empty")
    s0 = s_arr[0]
    damped_prod = 1.0
    for s in s_arr:
        damped_prod *= (1.0 + float(L_lip) / s)
    undamped_prod = (1.0 + float(L_lip) / s0) ** len(s_arr)
    return {
        "n_layers": len(s_arr),
        "s_base": s0,
        "s_final": s_arr[-1],
        "damped_product": damped_prod,
        "undamped_product": undamped_prod,
        "damping_reduction_factor": undamped_prod / max(damped_prod, 1e-18),
        "strictly_damped": damped_prod < undamped_prod,
    }


def compute_hybrid_bit_compression(
    p_raw_mlp: int,
    n_layers: int,
    d_model: int,
    k_slots: int,
    rank_bulk: int,
    bits_slot: int = 8,
    bits_bulk: int = 16,
    readout_charts: int = 0,
    bits_readout: int = 16,
) -> dict[str, Any]:
    """Compute exact bit/byte compression of `S_act ⊔ S_bulk` hybrid MLPs + readout charts vs FP32 raw MLPs."""
    raw_bits = 32 * int(p_raw_mlp)
    p_slots = n_layers * (2 * d_model * k_slots + k_slots)
    p_bulk = n_layers * (2 * d_model + 2 * d_model * rank_bulk)
    p_read = readout_charts * (d_model + 2)
    hyb_bits = bits_slot * p_slots + bits_bulk * p_bulk + bits_readout * p_read
    return {
        "raw_fp32_MB": round(raw_bits / (8.0 * 1024 * 1024), 2),
        "hybrid_MB": round(hyb_bits / (8.0 * 1024 * 1024), 2),
        "param_compression_ratio": round(p_raw_mlp / max(p_slots + p_bulk + p_read, 1), 2),
        "byte_compression_ratio": round(raw_bits / max(hyb_bits, 1), 2),
        "p_slots": p_slots,
        "p_bulk": p_bulk,
        "p_read": p_read,
    }
