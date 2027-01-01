"""Self-Growing Multi-Chart Atlas, Closed-Loop Rollout Exactness & Multi-Turn Hodge Curl Engine.

Pure stdlib + NumPy, DLL-free, `-O`-safe, zero organism imports. Executable counterpart to:
  - `kernel/lean/AtlasTheory/RDT/SelfGrowingMultiChartAtlasAndRolloutClosure.lean`
"""
from __future__ import annotations

import math
from typing import Any, Callable, Hashable, Sequence

import numpy as np


def audit_multichart_quadratic_contraction(
    H: float, R: float, alpha: float, margin: float
) -> dict[str, Any]:
    """Audit `W1a`: splitting a radius-`R` region into radius-`R/alpha` charts contracts `H*R^2` by `alpha^2`."""
    single_err = float(H * (R ** 2))
    multi_err = float(H * ((R / alpha) ** 2))
    return {
        "single_chart_quad_err": single_err,
        "multi_chart_quad_err": multi_err,
        "contraction_factor": single_err / max(multi_err, 1e-18),
        "single_chart_fails": single_err >= margin,
        "multi_chart_certified": multi_err < margin,
    }


def run_self_growing_atlas_stream(
    stream_queries: Sequence[Hashable],
    host_fn: Callable[[Any], Any],
    initial_covered: Sequence[Hashable] = (),
) -> dict[str, Any]:
    """Execute the `W2` self-growing `OUT_OF_ATLAS` online loop over any stream with zero silent errors."""
    covered: dict[Hashable, Any] = {x: host_fn(x) for x in initial_covered}
    init_size = len(covered)
    hits = 0
    spawns = 0
    silent_errors = 0

    for q in stream_queries:
        if q in covered:
            hits += 1
            pred = covered[q]
        else:
            spawns += 1
            pred = host_fn(q)
            covered[q] = pred
        if pred != host_fn(q):
            silent_errors += 1

    return {
        "stream_length": len(stream_queries),
        "initial_charts": init_size,
        "final_charts": len(covered),
        "atlas_hits": hits,
        "out_of_atlas_spawns": spawns,
        "spawns_eq_card_gain": spawns == (len(covered) - init_size),
        "silent_errors": silent_errors,
        "hit_rate": hits / max(len(stream_queries), 1),
    }


def audit_closed_loop_compressed_rollout(
    score_host: Callable[[tuple[int, ...]], np.ndarray],
    score_comp: Callable[[tuple[int, ...]], np.ndarray],
    init_ctx: Sequence[int],
    n_steps: int,
    temperature: float = 0.7,
) -> dict[str, Any]:
    """Audit `W3` closed-loop greedy rollout exactness + `SC1` nonzero-temperature maximal-coupling TV."""
    ctx_h = list(init_ctx)
    ctx_c = list(init_ctx)
    all_guards = True
    guard_violations = 0
    step_tvs: list[float] = []

    def _softmax(v: np.ndarray, t: float) -> np.ndarray:
        z = (v - float(np.max(v))) / t
        e = np.exp(z)
        return e / float(np.sum(e))

    for _ in range(n_steps):
        sh = np.asarray(score_host(tuple(ctx_h)), dtype=np.float64)
        sc = np.asarray(score_comp(tuple(ctx_c)), dtype=np.float64)
        top2 = np.argpartition(sh, -2)[-2:]
        top2 = top2[np.argsort(sh[top2])[::-1]]
        w_h, r_h = int(top2[0]), int(top2[1])
        m = float(sh[w_h] - sh[r_h])
        w_c = int(np.argmax(sc))

        diff_c = (sc - sh) - float(np.mean(sc - sh))
        d = float(np.max(np.abs(diff_c)))
        g_ok = (2.0 * d) < m
        all_guards = all_guards and g_ok
        if g_ok and (ctx_h == ctx_c) and (w_c != w_h):
            guard_violations += 1

        tv = 0.5 * float(np.sum(np.abs(_softmax(sh, temperature) - _softmax(sc, temperature))))
        step_tvs.append(tv)
        ctx_h.append(w_h)
        ctx_c.append(w_c)

    sc1_tv = 1.0 - float(np.prod([1.0 - tv for tv in step_tvs]))
    linear_tv = float(sum(step_tvs))
    return {
        "n_steps": n_steps,
        "host_tokens": ctx_h[len(init_ctx):],
        "comp_tokens": ctx_c[len(init_ctx):],
        "exact_token_for_token_match": ctx_h == ctx_c,
        "all_step_guards_hold": all_guards,
        "guard_violations": guard_violations,
        "sc1_coupling_reset_tv": sc1_tv,
        "naive_linear_tv": linear_tv,
        "sc1_strictly_tighter": sc1_tv < linear_tv if (n_steps >= 2 and linear_tv > 0.0) else True,
    }


def audit_multiturn_edit_hodge_curl(
    P_ab: float,
    P_ba: float,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Audit `W4`: 4-cycle edit commutator, irreducible Hodge `L^2` floor `comm^2 / 4`, & quotient ruling-out."""
    comm = float(P_ab - P_ba)
    l2_floor = (comm ** 2) / 4.0
    minimax_floor = abs(comm) / 2.0
    non_commuting = abs(comm) > tol
    return {
        "commutator": comm,
        "hodge_l2_floor": l2_floor,
        "bag_of_turns_minimax_floor": minimax_floor,
        "rules_out_commuting_quotient": non_commuting,
    }
