"""Subspace-Split Normalized-Read Gluing, Linearized MLP Folding & Spectral Community Overlap Engine.

Pure stdlib + NumPy, DLL-free, `-O`-safe, zero organism imports. Executable counterpart to:
  - `kernel/lean/AtlasTheory/RDT/SubspaceSplitNormalizedGluingAndLinearizedMLPCompression.lean`
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def audit_subspace_split_ln_two_tier_vocab(
    A: np.ndarray,
    b: np.ndarray,
    x0: np.ndarray,
    xg: np.ndarray,
    winner_id: int,
    eps: float = 1e-5,
) -> dict[str, Any]:
    """Certify `IsStrictWinner(winner_id)` across an entire vocab `V` via `R3_1` subspace-split + two-tier screen.

    `A` [V, D]: centered folded readout rows `P_f(gamma * U_v)`; `b` [V]: bias `beta @ U_v`.
    """
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    x0_c = np.asarray(x0, dtype=np.float64)
    x0_c = x0_c - float(np.mean(x0_c))
    xg_c = np.asarray(xg, dtype=np.float64)
    xg_c = xg_c - float(np.mean(xg_c))

    V, D = A.shape
    w = int(winner_id)
    std0 = math.sqrt(float(np.mean(x0_c * x0_c)) + eps)
    stdg = math.sqrt(float(np.mean(xg_c * xg_c)) + eps)
    rho = std0 / stdg
    dx_c = xg_c - x0_c
    dx_norm = float(np.linalg.norm(dx_c))

    logits0 = (A @ x0_c) / std0 + b
    logitsg = (A @ xg_c) / stdg + b
    margins0 = float(logits0[w]) - logits0
    dA = A[w][None, :] - A
    dA_norms = np.linalg.norm(dA, axis=1)
    db = float(b[w]) - b

    # Runner-up orthogonality measurement
    m_mask = margins0.copy()
    m_mask[w] = np.inf
    runner = int(np.argmin(m_mask))
    dA_run = dA[runner]
    dpar_run = abs(float(np.dot(dx_c, dA_run))) / max(float(np.linalg.norm(dA_run)), 1e-12)
    dperp_run = math.sqrt(max(dx_norm * dx_norm - dpar_run * dpar_run, 0.0))

    # Tier 1 coarse Cauchy screen
    coarse = rho * margins0 - abs(1.0 - rho) * np.abs(db) - (dA_norms * dx_norm) / stdg
    coarse[w] = np.inf
    tier1_elim = int(np.sum(coarse > 0.0)) - 1
    frontier = np.where(coarse <= 0.0)[0]

    # Tier 2 exact subspace-split radial identity on frontier
    frontier_exact = (
        rho * margins0[frontier] + (1.0 - rho) * db[frontier] + (dA[frontier] @ dx_c) / stdg
    )
    min_cert = float(np.min(frontier_exact)) if len(frontier) else float(np.min(coarse))
    # Verify exact identity residual against direct `logitsg[w] - logitsg[frontier]`
    direct_frontier = float(logitsg[w]) - logitsg[frontier]
    identity_err = float(np.max(np.abs(frontier_exact - direct_frontier))) if len(frontier) else 0.0

    return {
        "vocab_size": V,
        "dx_norm": dx_norm,
        "runner_dx_par": dpar_run,
        "runner_dx_perp": dperp_run,
        "orthogonality_fraction": dperp_run / max(dx_norm, 1e-12),
        "rho_std0_over_stdg": rho,
        "tier1_eliminated": tier1_elim,
        "tier2_frontier_size": int(len(frontier)),
        "min_certified_margin_all_V": min_cert,
        "certified_strict_winner_all_V": min_cert > 0.0,
        "actual_top1_matches": int(np.argmax(logitsg)) == w,
        "identity_max_err": identity_err,
    }


def audit_linearized_mlp_folding_with_exceptions(
    exact_scores: np.ndarray,
    linearized_scores: np.ndarray,
) -> dict[str, Any]:
    """Audit 1st-order linearized MLP folding (`R3_2`) + sparse exception ledger exactness."""
    S_ex = np.asarray(exact_scores, dtype=np.float64)
    S_lin = np.asarray(linearized_scores, dtype=np.float64)
    N, C = S_ex.shape
    winners = np.argmax(S_ex, axis=1)

    cert_free = 0
    exceptions: list[int] = []
    violations = 0
    lin_hits = 0
    S_rec = S_lin.copy()

    for i in range(N):
        row = S_ex[i]
        top2 = np.argpartition(row, -2)[-2:]
        top2 = top2[np.argsort(row[top2])[::-1]]
        w, runner = int(top2[0]), int(top2[1])
        m = float(row[w] - row[runner])
        res = row - S_lin[i]
        res_c = res - float(np.mean(res))
        d_tot = float(np.max(np.abs(res_c)))
        g_ok = (2.0 * d_tot) < m
        l_ok = int(np.argmax(S_lin[i])) == w
        lin_hits += int(l_ok)
        if g_ok:
            cert_free += 1
            if not l_ok:
                violations += 1
        else:
            exceptions.append(i)
            S_rec[i] = S_ex[i]

    rec_hits = int(np.sum(np.argmax(S_rec, axis=1) == winners))
    return {
        "n_facts": N,
        "linearized_only_hits": lin_hits,
        "certified_free": cert_free,
        "exception_count": len(exceptions),
        "guard_violations": violations,
        "reconstructed_lossless_100pct": rec_hits == N,
    }


def audit_context_free_mlp0_fold(
    scores_full: np.ndarray,
    scores_static: np.ndarray,
) -> dict[str, Any]:
    """Audit static context-free `MLP_0` embedding folding guard `2 * delta_attn < m` (`R3_3`)."""
    sf = np.asarray(scores_full, dtype=np.float64)
    ss = np.asarray(scores_static, dtype=np.float64)
    top2 = np.argpartition(sf, -2)[-2:]
    top2 = top2[np.argsort(sf[top2])[::-1]]
    w, runner = int(top2[0]), int(top2[1])
    m = float(sf[w] - sf[runner])
    diff_c = (ss - sf) - float(np.mean(ss - sf))
    d_attn = float(np.max(np.abs(diff_c)))
    guard = (2.0 * d_attn) < m
    preserved = int(np.argmax(ss)) == w
    return {
        "margin": m,
        "delta_attn": d_attn,
        "guard_holds": guard,
        "decision_preserved": preserved,
        "guard_violation": guard and (not preserved),
    }


def audit_spectral_community_overlap_bound(
    u: np.ndarray,
    v: np.ndarray,
    comm1: Sequence[int],
    comm2: Sequence[int],
) -> dict[str, Any]:
    """Audit `R3_4`: disjoint spectral communities `C1 ∩ C2 = ∅` bound motif cosine `≤ √ε₁ + √ε₂`."""
    u = np.maximum(np.asarray(u, dtype=np.float64), 0.0)
    v = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    v = v / max(float(np.linalg.norm(v)), 1e-12)
    n = len(u)
    c1 = set(int(i) for i in comm1)
    c2 = set(int(i) for i in comm2)
    disjoint = len(c1 & c2) == 0

    eps1 = float(sum(u[i] ** 2 for i in range(n) if i not in c1))
    eps2 = float(sum(v[i] ** 2 for i in range(n) if i not in c2))
    actual_cos = float(np.dot(u, v))
    upper_bound = math.sqrt(max(eps1, 0.0)) + math.sqrt(max(eps2, 0.0))

    return {
        "communities_disjoint": disjoint,
        "eps1_out_mass": eps1,
        "eps2_out_mass": eps2,
        "actual_cosine": actual_cos,
        "certified_upper_bound": upper_bound,
        "bound_holds": disjoint and (actual_cos <= upper_bound + 1e-12),
    }
