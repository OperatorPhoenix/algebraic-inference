"""Whole-Model Mixed-Precision Quantization (`W8`/`W4`), Group-Wise SmoothQuant,
Dunkl-Williams Depth Assignment, Coupled Body+Unembed Certification & Closed-Loop Rollouts.

Pure stdlib + NumPy, DLL-free, `-O`-safe, zero organism imports. Executable counterpart to:
  - `kernel/lean/AtlasTheory/RDT/WholeModelMixedPrecisionAtlasRuntime.lean`
"""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np


def smoothquant_groupwise_quantize(
    W: np.ndarray,
    bits: int = 8,
    group_size: int = 64,
    X_calib: np.ndarray | None = None,
    alpha: float = 0.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Quantize a 2D weight matrix `W [in_dim, out_dim]` using SmoothQuant diagonal gauge + symmetric
    group-wise `INT8`/`INT4` along `in_dim`, returning `(W_eff_dequant, meta)` with exact bit accounting
    (including 16-bit per-group scales!).
    """
    W = np.asarray(W, dtype=np.float64)
    in_d, out_d = W.shape
    q_max = float((1 << (bits - 1)) - 1)  # 127 for INT8, 7 for INT4

    if X_calib is not None:
        X = np.asarray(X_calib, dtype=np.float64)
        x_max = np.maximum(np.max(np.abs(X), axis=0), 1e-6)
        w_max = np.maximum(np.max(np.abs(W), axis=1), 1e-6)
        g = np.clip((x_max ** alpha) / (w_max ** (1.0 - alpha)), 1e-3, 1e3)
        W_s = g[:, None] * W
    else:
        g = None
        W_s = W

    # Group along in_dim (pad if in_dim not divisible by group_size)
    gs = in_d if (group_size <= 0 or group_size >= in_d) else int(group_size)
    n_groups = (in_d + gs - 1) // gs
    pad = n_groups * gs - in_d
    if pad > 0:
        W_pad = np.vstack([W_s, np.zeros((pad, out_d), dtype=np.float64)])
    else:
        W_pad = W_s

    W_g = W_pad.reshape(n_groups, gs, out_d)
    scales = np.maximum(np.max(np.abs(W_g), axis=1, keepdims=True), 1e-12) / q_max  # [n_groups, 1, out_d]
    W_q = np.clip(np.round(W_g / scales), -q_max, q_max)
    W_deq = (W_q * scales).reshape(n_groups * gs, out_d)[:in_d, :]

    if g is not None:
        W_eff = W_deq / g[:, None]
    else:
        W_eff = W_deq

    # Exact storage bits: weights + FP16 per-group scales + optional FP16 SmoothQuant gauge
    weight_bits = bits * in_d * out_d
    scale_bits = 16 * n_groups * out_d
    gauge_bits = (16 * in_d) if (g is not None) else 0
    total_bits = weight_bits + scale_bits + gauge_bits

    meta: dict[str, Any] = {
        "shape": (in_d, out_d),
        "bits": bits,
        "group_size": gs,
        "n_groups": n_groups,
        "total_bits": total_bits,
        "effective_bits_per_param": total_bits / max(in_d * out_d, 1),
    }
    if X_calib is not None:
        y_true = X @ W
        y_q = X @ W_eff
        meta["calib_rel_err"] = float(np.linalg.norm(y_q - y_true) / max(float(np.linalg.norm(y_true)), 1e-12))
    return W_eff, meta


def quantize_embedding_rows_groupwise(
    U: np.ndarray,
    bits: int = 8,
    group_size: int = 64,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Quantize tied embedding / unembedding matrix `U [V, D]` group-wise along `D` (fast vectorized)."""
    U = np.asarray(U, dtype=np.float64)
    V, D = U.shape
    q_max = float((1 << (bits - 1)) - 1)
    gs = D if (group_size <= 0 or group_size >= D) else int(group_size)
    n_groups = (D + gs - 1) // gs
    pad = n_groups * gs - D
    U_pad = np.hstack([U, np.zeros((V, pad), dtype=np.float64)]) if pad > 0 else U
    U_g = U_pad.reshape(V, n_groups, gs)
    scales = np.maximum(np.max(np.abs(U_g), axis=2, keepdims=True), 1e-12) / q_max
    U_q = np.clip(np.round(U_g / scales), -q_max, q_max)
    U_deq = (U_q * scales).reshape(V, n_groups * gs)[:, :D]

    total_bits = bits * V * D + 16 * V * n_groups
    return U_deq, {
        "shape": (V, D),
        "bits": bits,
        "group_size": gs,
        "total_bits": total_bits,
        "effective_bits_per_param": total_bits / max(V * D, 1),
    }


def audit_groupwise_vs_global_int4(
    W: np.ndarray,
    X: np.ndarray,
    group_size: int = 8,
) -> dict[str, Any]:
    """Audit `Q1`: group-wise INT4 strictly beats global per-column INT4 under outlier groups."""
    W_grp, m_grp = smoothquant_groupwise_quantize(W, bits=4, group_size=group_size, X_calib=None)
    W_glb, m_glb = smoothquant_groupwise_quantize(W, bits=4, group_size=0, X_calib=None)
    y_true = X @ W
    err_grp = float(np.linalg.norm((X @ W_grp) - y_true) / max(float(np.linalg.norm(y_true)), 1e-12))
    err_glb = float(np.linalg.norm((X @ W_glb) - y_true) / max(float(np.linalg.norm(y_true)), 1e-12))
    return {
        "groupwise_rel_err": err_grp,
        "global_rel_err": err_glb,
        "improvement_factor": err_glb / max(err_grp, 1e-18),
        "groupwise_strictly_better": err_grp < err_glb,
        "groupwise_eff_bits": m_grp["effective_bits_per_param"],
        "global_eff_bits": m_glb["effective_bits_per_param"],
    }


def audit_mixed_precision_dw_assignment(
    L_lip: float,
    s_high: float,
    eps_fine: float,
    eps_coarse: float,
) -> dict[str, Any]:
    """Audit `Q2`: Dunkl-Williams `W8`-early / `W4`-late strictly beats reverse assignment."""
    m_up = 1.0 + float(L_lip) / float(s_high)
    err_early_fine = m_up * float(eps_fine) + float(eps_coarse)
    err_reverse = m_up * float(eps_coarse) + float(eps_fine)
    exact_gap = (float(L_lip) / float(s_high)) * (float(eps_coarse) - float(eps_fine))
    return {
        "m_up": m_up,
        "err_early_fine_late_coarse": err_early_fine,
        "err_early_coarse_late_fine": err_reverse,
        "advantage_gap": err_reverse - err_early_fine,
        "identity_err": abs((err_reverse - err_early_fine) - exact_gap),
        "early_fine_strictly_better": err_early_fine < err_reverse,
    }


def audit_coupled_body_and_unembed_guard(
    score_full_q: np.ndarray,
    score_body_q: np.ndarray,
    score_host: np.ndarray,
    d_body_bound: np.ndarray | None = None,
    d_head_bound: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit `Q3`: coupled quantized body + quantized tied `lm_head` runtime-observable margin guard."""
    sf = np.asarray(score_full_q, dtype=np.float64)
    sb = np.asarray(score_body_q, dtype=np.float64)
    sh = np.asarray(score_host, dtype=np.float64)
    w_q = int(np.argmax(sf))
    w_h = int(np.argmax(sh))

    m_full = float(sf[w_q]) - sf
    m_body = float(sb[w_q]) - sb
    m_host = float(sh[w_q]) - sh

    act_body = np.abs(m_body - m_host)
    act_head = np.abs(m_full - m_body)
    db = act_body if d_body_bound is None else np.asarray(d_body_bound, dtype=np.float64)
    dh = act_head if d_head_bound is None else np.asarray(d_head_bound, dtype=np.float64)

    mask = np.ones(len(sf), dtype=bool)
    mask[w_q] = False
    slack = m_full[mask] - (db[mask] + dh[mask])
    certified = bool(np.all(slack > 0.0))
    bounds_valid = bool(np.all(act_body[mask] <= db[mask] + 1e-12) and np.all(act_head[mask] <= dh[mask] + 1e-12))

    return {
        "fullq_winner": w_q,
        "host_winner": w_h,
        "exact_match": w_q == w_h,
        "certified": certified,
        "min_slack": float(np.min(slack)),
        "guard_violation": certified and bounds_valid and (w_q != w_h),
    }


def audit_quantized_closed_loop_rollout(
    score_host_fn: Callable[[tuple[int, ...]], np.ndarray],
    score_bodyq_fn: Callable[[tuple[int, ...]], np.ndarray],
    score_fullq_fn: Callable[[tuple[int, ...]], np.ndarray],
    init_ctx: Sequence[int],
    n_steps: int,
    safety_factor: float = 1.05,
) -> dict[str, Any]:
    """Audit `Q4`: `T`-step closed-loop autoregressive rollout exactness under `Q3` step guards."""
    ctx_h = list(init_ctx)
    ctx_q = list(init_ctx)
    all_guards = True
    violations = 0
    for _ in range(n_steps):
        sh = np.asarray(score_host_fn(tuple(ctx_h)), dtype=np.float64)
        sb = np.asarray(score_bodyq_fn(tuple(ctx_q)), dtype=np.float64)
        sf = np.asarray(score_fullq_fn(tuple(ctx_q)), dtype=np.float64)
        w_q = int(np.argmax(sf))
        w_h = int(np.argmax(sh))

        m_f = float(sf[w_q]) - sf
        m_b = float(sb[w_q]) - sb
        m_h = float(sh[w_q]) - sh
        db = safety_factor * np.abs(m_b - m_h)
        dh = safety_factor * np.abs(m_f - m_b)
        mask = np.ones(len(sf), dtype=bool)
        mask[w_q] = False
        g_ok = bool(np.all((db[mask] + dh[mask]) < m_f[mask]))
        all_guards = all_guards and g_ok
        if g_ok and (ctx_h == ctx_q) and (w_q != w_h):
            violations += 1
        ctx_h.append(w_h)
        ctx_q.append(w_q)

    return {
        "n_steps": n_steps,
        "host_tokens": ctx_h[len(init_ctx):],
        "quant_tokens": ctx_q[len(init_ctx):],
        "exact_token_for_token_match": ctx_h == ctx_q,
        "all_step_guards_hold": all_guards,
        "guard_violations": violations,
    }
