"""Translation-Gauge Centered (`GB1b`), Channel-RMS Equilibrated (`BISCALE`),
Asymmetric Group-Wise & Zero-Parameter Walsh-Hadamard Quantization Engine.

Pure stdlib + NumPy, DLL-free, `-O`-safe, zero organism imports, zero calibration data required.
Executable counterpart to:
  - `kernel/lean/AtlasTheory/RDT/GaugeCenteredEquilibratedQuantizationAtlas.lean`
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def walsh_hadamard_matrix(k_pow: int = 6) -> np.ndarray:
    """Return exact normalized `2^k_pow x 2^k_pow` orthogonal Walsh-Hadamard matrix (`H^T H = I`, `H^2 = I`)."""
    H = np.array([[1.0]], dtype=np.float64)
    for _ in range(int(k_pow)):
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(float(H.shape[0]))


_HADAMARD_CACHE: dict[int, np.ndarray] = {}


def _get_hadamard(dim: int) -> np.ndarray:
    if dim not in _HADAMARD_CACHE:
        k = int(round(math.log2(dim)))
        if (1 << k) != dim:
            raise ValueError(f"Hadamard dimension must be a power of 2, got {dim}")
        _HADAMARD_CACHE[dim] = walsh_hadamard_matrix(k)
    return _HADAMARD_CACHE[dim]


def biscale_asymmetric_groupwise_quantize(
    M: np.ndarray,
    bits: int = 8,
    group_size: int = 64,
    axis: int = 1,
    use_hadamard: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Quantize a 2D weight matrix `M` with ZERO calibration data using:
      1. Channel-RMS equilibration along the grouping axis (`BISCALE`, law `S3`),
      2. Optional zero-parameter orthogonal Walsh-Hadamard rotation (`H_g`, law `S4`),
      3. Asymmetric `[lo, hi]` per-group quantization (`0 .. 2^bits - 1`, law `S2`),
    returning `(M_dequant, meta)` with exact bit accounting (including FP16 group `lo`/`scale` & channel RMS).
    """
    M = np.asarray(M, dtype=np.float64)
    if axis == 1:
        ch_rms = np.maximum(np.sqrt(np.mean(M * M, axis=0, keepdims=True)), 1e-8)
        Mn = (M / ch_rms).T  # [cols, rows] -> group along axis 0
        n_ch_scales = M.shape[1]
    elif axis == 0:
        ch_rms = np.maximum(np.sqrt(np.mean(M * M, axis=1, keepdims=True)), 1e-8)
        Mn = M / ch_rms      # [rows, cols] -> group along axis 0
        n_ch_scales = M.shape[0]
    else:
        raise ValueError(f"axis must be 0 or 1, got {axis}")

    r, c = Mn.shape
    gs = r if (group_size <= 0 or group_size >= r) else int(group_size)
    ng = (r + gs - 1) // gs
    pad = ng * gs - r
    Mp = np.vstack([Mn, np.zeros((pad, c), dtype=np.float64)]) if pad > 0 else Mn
    Mg = Mp.reshape(ng, gs, c)

    if use_hadamard:
        H = _get_hadamard(gs)
        Mg = np.einsum("ij,njk->nik", H, Mg)

    lo = np.min(Mg, axis=1, keepdims=True)
    hi = np.max(Mg, axis=1, keepdims=True)
    qmax = float((1 << bits) - 1)
    qsc = np.maximum(hi - lo, 1e-12) / qmax
    Mq = np.clip(np.round((Mg - lo) / qsc), 0.0, qmax)
    Md = Mq * qsc + lo

    if use_hadamard:
        H = _get_hadamard(gs)
        Md = np.einsum("ij,njk->nik", H, Md)

    Md = Md.reshape(ng * gs, c)[:r, :]
    M_eff = (Md.T * ch_rms) if axis == 1 else (Md * ch_rms)

    # Exact storage bits: weights + FP16 (lo, scale) per group + FP16 channel RMS scales
    weight_bits = bits * M.size
    group_header_bits = 32 * ng * c  # two FP16 scalars (lo, scale) per group
    ch_scale_bits = 16 * n_ch_scales
    total_bits = weight_bits + group_header_bits + ch_scale_bits

    rel_err = float(np.linalg.norm(M_eff - M) / max(float(np.linalg.norm(M)), 1e-12))
    return M_eff, {
        "shape": M.shape,
        "bits": bits,
        "group_size": gs,
        "axis": axis,
        "use_hadamard": use_hadamard,
        "total_bits": int(total_bits),
        "effective_bits_per_param": total_bits / max(M.size, 1),
        "weight_rel_err": rel_err,
    }


def gauge_centered_embedding_quantize(
    U: np.ndarray,
    bits: int = 8,
    group_size: int = 64,
    use_hadamard: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply `GB1b` translation-gauge row-mean centering (`U = mu + U_c`, preserving exact logit margins!)
    before `BISCALE` asymmetric group-wise quantization of `[V, D]` tied embeddings.
    """
    U = np.asarray(U, dtype=np.float64)
    mu = np.mean(U, axis=0, keepdims=True)  # [1, D] — 16 * D bits total!
    U_c = U - mu
    Uc_q, meta = biscale_asymmetric_groupwise_quantize(
        U_c, bits=bits, group_size=group_size, axis=1, use_hadamard=use_hadamard
    )
    U_eff = mu + Uc_q
    meta["total_bits"] += 16 * U.shape[1]
    meta["effective_bits_per_param"] = meta["total_bits"] / max(U.size, 1)
    meta["gauge_mean_norm"] = float(np.linalg.norm(mu))
    meta["raw_weight_rel_err"] = float(np.linalg.norm(U_eff - U) / max(float(np.linalg.norm(U)), 1e-12))
    return U_eff, meta


def audit_gauge_centering_cone_contraction(
    U: np.ndarray,
    x: np.ndarray,
) -> dict[str, Any]:
    """Audit `S1`: `GB1b` translation-gauge centering leaves exact margins invariant and shrinks shifted-cone range."""
    U = np.asarray(U, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    mu = np.mean(U, axis=0, keepdims=True)
    U_c = U - mu
    logits_raw = U @ x
    logits_c = U_c @ x
    w = int(np.argmax(logits_raw))
    m_raw = float(logits_raw[w]) - logits_raw
    m_c = float(logits_c[w]) - logits_c
    margin_err = float(np.max(np.abs(m_raw - m_c)))
    raw_max_abs = float(np.max(np.abs(U)))
    cen_max_abs = float(np.max(np.abs(U_c)))
    return {
        "margin_invariance_err": margin_err,
        "raw_max_abs": raw_max_abs,
        "centered_max_abs": cen_max_abs,
        "range_contraction_factor": raw_max_abs / max(cen_max_abs, 1e-18),
        "strictly_contracted": cen_max_abs < raw_max_abs,
    }


def audit_asymmetric_vs_symmetric_cone(
    lo: float,
    hi: float,
    Q: float,
    x: np.ndarray,
) -> dict[str, Any]:
    """Audit `S2`: asymmetric grid half-step strictly more than halves symmetric error on `[lo, hi]` (`0 < lo < hi`)."""
    l1_x = float(np.sum(np.abs(x)))
    asym_err = ((hi - lo) / (2.0 * Q)) * l1_x
    sym_err = (hi / Q) * l1_x
    return {
        "asym_err_bound": asym_err,
        "sym_err_bound": sym_err,
        "reduction_factor": sym_err / max(asym_err, 1e-18),
        "strictly_lt_half_symmetric": asym_err < 0.5 * sym_err,
    }


def audit_biscale_outlier_separation(
    M: np.ndarray,
    X: np.ndarray,
    bits: int = 8,
    group_size: int = 16,
) -> dict[str, Any]:
    """Audit `S3`: channel-RMS equilibration beats un-equilibrated group quantization under outlier channels."""
    M_bi, _ = biscale_asymmetric_groupwise_quantize(M, bits=bits, group_size=group_size, axis=1, use_hadamard=False)
    # Un-equilibrated asymmetric group-wise baseline along axis 1
    r, c = M.shape
    ng = (c + group_size - 1) // group_size
    Mg = M.reshape(r, ng, group_size)
    lo, hi = Mg.min(axis=2, keepdims=True), Mg.max(axis=2, keepdims=True)
    qmax = float((1 << bits) - 1)
    qsc = np.maximum(hi - lo, 1e-12) / qmax
    M_raw = (np.clip(np.round((Mg - lo) / qsc), 0.0, qmax) * qsc + lo).reshape(r, c)
    y = X @ M
    # Measure non-outlier column group fidelity (where an outlier column crushes small sibling columns!)
    err_bi = float(np.linalg.norm((X @ M_bi)[:, 1:] - y[:, 1:]) / max(float(np.linalg.norm(y[:, 1:])), 1e-12))
    err_raw = float(np.linalg.norm((X @ M_raw)[:, 1:] - y[:, 1:]) / max(float(np.linalg.norm(y[:, 1:])), 1e-12))
    return {
        "biscale_rel_err": err_bi,
        "raw_rel_err": err_raw,
        "improvement_factor": err_raw / max(err_bi, 1e-18),
        "biscale_strictly_better": err_bi < err_raw,
    }


def audit_hadamard_orthogonality_and_spike_contraction(k_pow: int = 6) -> dict[str, Any]:
    """Audit `S4`: `H_{2^k}` satisfies `H^T H = I`, preserves dot products, and shrinks 1-sparse spike by `sqrt(2^k)`."""
    H = walsh_hadamard_matrix(k_pow)
    d = H.shape[0]
    orth_err = float(np.max(np.abs(H.T @ H - np.eye(d))))
    inv_err = float(np.max(np.abs(H @ H - np.eye(d))))
    rng = np.random.default_rng(13)
    w = rng.normal(size=d)
    x = rng.normal(size=d)
    dot_err = abs(float(np.dot(H @ w, H @ x)) - float(np.dot(w, x)))
    spike = np.zeros(d, dtype=np.float64)
    spike[0] = 10.0
    rot_max = float(np.max(np.abs(H @ spike)))
    expected = 10.0 / math.sqrt(float(d))
    return {
        "dim": d,
        "orthogonality_err": orth_err,
        "involution_err": inv_err,
        "dot_invariance_err": dot_err,
        "spike_linf_before": 10.0,
        "spike_linf_after": rot_max,
        "contraction_factor": 10.0 / max(rot_max, 1e-18),
        "matches_sqrt_d": abs(rot_max - expected) < 1e-12,
    }
