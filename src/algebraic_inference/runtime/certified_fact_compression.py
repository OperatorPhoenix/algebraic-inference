"""Certified Low-Rank + Sparse-Exception Fact-Table Compression & Active-Neuron Truncation Engine.

Pure stdlib + NumPy, DLL-free, `-O`-safe, zero organism imports. Executable counterpart to:
  - `kernel/lean/AtlasTheory/RDT/CertifiedLowRankSparseFactCompression.lean`
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def compress_fact_table_low_rank_plus_sparse(
    exact_scores: np.ndarray,
    rank: int,
) -> dict[str, Any]:
    """Compress an `[N, C]` fact score table via centered rank-`r` SVD + certified sparse exception ledger (`FC1`).

    Every fact `i` whose low-rank residual satisfies `2 * max_c |res_c| < margin_i` is certified
    FREE (zero exception stored); only breached facts enter the exact sparse exception ledger `E`.
    """
    S = np.asarray(exact_scores, dtype=np.float64)
    N, C = S.shape
    mu = np.mean(S, axis=0)
    Sc = S - mu
    U, sv, Vt = np.linalg.svd(Sc, full_matrices=False)
    r_use = max(0, min(int(rank), len(sv)))
    S_low = np.broadcast_to(mu, S.shape).copy() if r_use == 0 else (mu + (U[:, :r_use] * sv[:r_use]) @ Vt[:r_use, :])

    winners_exact = np.argmax(S, axis=1)
    exceptions: dict[int, np.ndarray] = {}
    certified_free = 0
    guard_violations = 0
    low_only_hits = 0

    for i in range(N):
        row = S[i]
        top2 = np.argpartition(row, -2)[-2:]
        top2 = top2[np.argsort(row[top2])[::-1]]
        w, runner = int(top2[0]), int(top2[1])
        margin = float(row[w] - row[runner])
        res = row - S_low[i]
        # Strip DC gauge from residual before evaluating `delta`
        res_c = res - float(np.mean(res))
        delta = float(np.max(np.abs(res_c)))
        guard_ok = (2.0 * delta) < margin
        low_ok = int(np.argmax(S_low[i])) == w
        low_only_hits += int(low_ok)
        if guard_ok:
            certified_free += 1
            if not low_ok:
                guard_violations += 1
        else:
            exceptions[i] = res.copy()

    # Reconstruct lossless scores: `S_low[i]` for certified-free facts, `S_low[i] + exceptions[i]` for `i in E`
    S_rec = S_low.copy()
    for i, exc in exceptions.items():
        S_rec[i] = S_low[i] + exc

    reconstructed_exact_hits = int(np.sum(np.argmax(S_rec, axis=1) == winners_exact))
    raw_floats = N * C
    comp_floats = C + r_use * C + N * r_use + len(exceptions) * C

    return {
        "n_facts": N,
        "n_classes": C,
        "rank": r_use,
        "low_only_hits": low_only_hits,
        "certified_free_count": certified_free,
        "exception_ledger_size": len(exceptions),
        "exception_indices": sorted(exceptions.keys()),
        "guard_violations": guard_violations,
        "reconstructed_hits": reconstructed_exact_hits,
        "lossless_100pct": reconstructed_exact_hits == N,
        "compression_ratio": raw_floats / max(comp_floats, 1),
    }


def audit_active_neuron_tail_truncation(
    base_scores: np.ndarray,
    neuron_contribs: np.ndarray,
    core_indices: Sequence[int],
) -> dict[str, Any]:
    """Audit signed-tail (`FC3a`) vs. unsigned `ℓ₁`-tail (`FC3b`) active-neuron truncation."""
    base = np.asarray(base_scores, dtype=np.float64)          # [C]
    contribs = np.asarray(neuron_contribs, dtype=np.float64)  # [C, M]
    C, M = contribs.shape
    core_set = set(int(j) for j in core_indices)
    tail_idx = [j for j in range(M) if j not in core_set]
    core_list = sorted(core_set)

    full_scores = base + np.sum(contribs, axis=1)
    core_scores = base + (np.sum(contribs[:, core_list], axis=1) if core_list else np.zeros(C))

    top2 = np.argpartition(full_scores, -2)[-2:]
    top2 = top2[np.argsort(full_scores[top2])[::-1]]
    w, runner = int(top2[0]), int(top2[1])
    margin = float(full_scores[w] - full_scores[runner])

    tail_signed = np.sum(contribs[:, tail_idx], axis=1) if tail_idx else np.zeros(C)
    d_signed = float(np.max(np.abs(tail_signed)))
    l1_tail_bound = float(np.sum(np.max(np.abs(contribs[:, tail_idx]), axis=0))) if tail_idx else 0.0

    signed_guard_holds = (2.0 * d_signed) < margin
    l1_guard_holds = (2.0 * l1_tail_bound) < margin
    preserved = int(np.argmax(core_scores)) == w

    return {
        "n_neurons": M,
        "n_core": len(core_list),
        "n_dropped": len(tail_idx),
        "margin": margin,
        "signed_tail_max_abs": d_signed,
        "l1_tail_bound": l1_tail_bound,
        "signed_guard_holds": signed_guard_holds,
        "l1_guard_holds": l1_guard_holds,
        "decision_preserved": preserved,
        "guard_violation": (signed_guard_holds or l1_guard_holds) and (not preserved),
    }


def audit_multi_relation_operator_packing(
    L1: np.ndarray,
    L2: np.ndarray,
    x1: np.ndarray,
    x2: np.ndarray,
    readout_U: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit linear packing `L_packed = L1 + L2` for zero-drift (`FC4a`) and bounded-leakage (`FC4b`)."""
    A1 = np.asarray(L1, dtype=np.float64)
    A2 = np.asarray(L2, dtype=np.float64)
    v1 = np.asarray(x1, dtype=np.float64)
    v2 = np.asarray(x2, dtype=np.float64)
    Lp = A1 + A2

    y1_alone = A1 @ v1
    y1_pack = Lp @ v1
    y2_alone = A2 @ v2
    y2_pack = Lp @ v2
    drift_1 = float(np.linalg.norm(y1_pack - y1_alone))
    drift_2 = float(np.linalg.norm(y2_pack - y2_alone))

    out: dict[str, Any] = {
        "drift_rel1_l2": drift_1,
        "drift_rel2_l2": drift_2,
        "exact_disjoint_zero_drift": drift_1 < 1e-12 and drift_2 < 1e-12,
    }
    if readout_U is not None:
        U = np.asarray(readout_U, dtype=np.float64)
        s1_a = U @ y1_alone
        s1_p = U @ y1_pack
        top2 = np.argpartition(s1_a, -2)[-2:]
        top2 = top2[np.argsort(s1_a[top2])[::-1]]
        w, runner = int(top2[0]), int(top2[1])
        m1 = float(s1_a[w] - s1_a[runner])
        d_leak = float(np.max(np.abs(s1_p - s1_a)))
        guard = (2.0 * d_leak) < m1
        preserved = int(np.argmax(s1_p)) == w
        out.update({
            "rel1_margin": m1,
            "rel1_leak_linf": d_leak,
            "packing_guard_holds": guard,
            "rel1_preserved": preserved,
            "guard_violation": guard and (not preserved),
        })
    return out
