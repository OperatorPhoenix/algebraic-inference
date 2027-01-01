"""Fused Whole-Model Atlas Runtime: Runtime-Observable Margin Certification,
Multi-Layer Error Propagation, Three-Tier Dispatch & Amortized Compression.

Pure stdlib + NumPy, DLL-free, `-O`-safe, zero organism imports. Executable counterpart to:
  - `kernel/lean/AtlasTheory/RDT/FusedWholeModelAtlasRuntime.lean`
"""
from __future__ import annotations

from fractions import Fraction
import math
from typing import Any, Callable, Sequence

import numpy as np

# IEEE-754 binary64 rounding constants (F5a)
_BINARY64_U: float = float(2.0 ** -53)
_BINARY64_ETA_MIN: float = float(2.0 ** -1074)
_DBL_MAX_FRACTION: Fraction = Fraction(float(np.finfo(np.float64).max))


def _to_exact_fraction(value: Any, name: str) -> Fraction:
    """Convert an exact rational/int/finite-float scalar to exact `Fraction` (exact dyadic/rational conversion)."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, not bool")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return Fraction(fv)


def _fraction_to_float_upper(q: Fraction) -> float:
    """Convert exact `Fraction` `q >= 0` to an upward-safe binary64 float (`float(res) >= q`)."""
    if q == 0:
        return 0.0
    if q < 0:
        raise ValueError(f"Expected nonnegative Fraction; got {q}")
    if q > _DBL_MAX_FRACTION:
        return float("inf")
    f = float(q)
    if not math.isfinite(f):
        return float("inf")
    if Fraction(f) < q:
        f = float(np.nextafter(f, np.inf))
    return f


def _gamma_tilde(k: int) -> float:
    """Upward-safe Higham rounding factor `((k + 2) * u) / (1 - (k + 2) * u)` in binary64."""
    ku = float(k + 2) * _BINARY64_U
    if not math.isfinite(ku) or ku >= 0.5:
        raise ValueError(f"Dimension k={k} exceeds binary64 Higham rounding bound domain")
    return float(np.nextafter((ku / (1.0 - ku)) * (1.0 + 4.0 * _BINARY64_U), np.inf))


def _bump_up_2ulp(x: np.ndarray | float) -> np.ndarray:
    """Outward-round binary64 values upward by 2 ULPs (strictly positive on nonzero underflows)."""
    arr = np.asarray(x, dtype=np.float64)
    return np.nextafter(np.nextafter(arr, np.inf), np.inf)


def _row_l2_norm_upper(V: np.ndarray) -> np.ndarray:
    """Scaling-safe outward-rounded upper bound on Euclidean L2 norm along the last axis.

    Never squares unscaled coordinates: uses `frexp`/`ldexp` scaling so `sum(W * W) in [0.25, D]`
    cannot underflow at `2^-600` or prematurely overflow at `1e200`. Exact `0.0` iff bit-zero.
    """
    arr = np.asarray(V, dtype=np.float64)
    abs_v = np.abs(arr)
    d = abs_v.shape[-1]
    vmax = np.max(abs_v, axis=-1)
    vmax_arr = np.asarray(vmax, dtype=np.float64)
    out = np.zeros_like(vmax_arr, dtype=np.float64)

    nonfinite = ~np.isfinite(vmax_arr)
    if bool(np.any(nonfinite)):
        out = np.where(nonfinite, np.inf, out)

    pos = np.isfinite(vmax_arr) & (vmax_arr > 0.0)
    if bool(np.any(pos)):
        safe_vmax = np.where(pos, vmax_arr, 1.0)
        _, exp = np.frexp(safe_vmax)
        scale_exp = np.where(pos, -exp, 0)
        if abs_v.ndim == 1:
            w = np.ldexp(abs_v, int(scale_exp))
            s_ub = (1.0 + _gamma_tilde(d + 4)) * float(np.sum(w * w))
            n_ub = (1.0 + 4.0 * _BINARY64_U) * math.sqrt(s_ub)
            res = float(np.ldexp(n_ub, int(exp)))
            res_up = float(np.nextafter(np.nextafter(res, np.inf), np.inf))
            return np.asarray(res_up, dtype=np.float64)
        w = np.ldexp(abs_v, scale_exp[..., None])
        s_ub = (1.0 + _gamma_tilde(d + 4)) * np.sum(w * w, axis=-1)
        n_ub = (1.0 + 4.0 * _BINARY64_U) * np.sqrt(s_ub)
        with np.errstate(over="ignore", invalid="ignore"):
            res = np.ldexp(n_ub, exp)
        res_up = _bump_up_2ulp(res)
        out = np.where(pos, res_up, out)
    return out


def _mul_div_nonneg_upper(
    a: np.ndarray | float,
    b: np.ndarray | float,
    denom: np.ndarray | float,
) -> np.ndarray:
    """Scaling-safe outward-rounded upper bound on `(a * b) / denom` for `a, b >= 0`, `denom > 0`.

    Never underflows a strictly positive product to `0.0` (e.g. `2^-600 * 2^-600 / 1.0` -> `>= 2*2^-1074`)
    and never prematurely overflows `(1e200 * 1e200) / 1e200`.
    """
    a_arr, b_arr, d_arr = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(denom, dtype=np.float64),
    )
    out = np.full(a_arr.shape, np.inf, dtype=np.float64)

    valid_d = np.isfinite(d_arr) & (d_arr > 0.0)
    exact_zero = valid_d & np.isfinite(a_arr) & np.isfinite(b_arr) & ((a_arr == 0.0) | (b_arr == 0.0))
    out = np.where(exact_zero, 0.0, out)

    pos = valid_d & np.isfinite(a_arr) & np.isfinite(b_arr) & (a_arr > 0.0) & (b_arr > 0.0)
    if bool(np.any(pos)):
        sa = np.where(pos, a_arr, 1.0)
        sb = np.where(pos, b_arr, 1.0)
        sd = np.where(pos, d_arr, 1.0)
        ma, ea = np.frexp(sa)
        mb, eb = np.frexp(sb)
        md, ed = np.frexp(sd)
        # ma, mb, md in [0.5, 1.0) -> (ma * mb) / md in (0.25, 2.0)
        m = (ma * mb) / md
        m_ub = (1.0 + 8.0 * _BINARY64_U) * m
        exp = ea.astype(np.int64) + eb.astype(np.int64) - ed.astype(np.int64)
        with np.errstate(over="ignore", invalid="ignore"):
            exp_clipped = np.clip(exp, -2000, 2000).astype(np.int32)
            res = np.ldexp(m_ub, exp_clipped)
        res_up = _bump_up_2ulp(res)
        out = np.where(pos, res_up, out)
    return out


def _scaled_abs_dot_div_upper(abs_M: np.ndarray, abs_v: np.ndarray, std_x: float) -> np.ndarray:
    """Scaling-safe outward-rounded upper bound on `(|M| @ |v|) / std_x` for `abs_M (K, D)`, `abs_v (D,)`."""
    k_rows, d = abs_M.shape
    out = np.full((k_rows,), np.inf, dtype=np.float64)
    if (not math.isfinite(std_x)) or std_x <= 0.0 or (not bool(np.all(np.isfinite(abs_v)))):
        return out
    vmax = float(np.max(abs_v))
    if vmax == 0.0:
        return np.where(np.all(np.isfinite(abs_M), axis=1), 0.0, np.inf)

    _, e_v = math.frexp(vmax)
    v_sc = np.ldexp(abs_v, -e_v)
    ms, e_s = math.frexp(std_x)

    mmax = np.max(abs_M, axis=1)
    finite_rows = np.all(np.isfinite(abs_M), axis=1)
    zero_rows = finite_rows & (mmax == 0.0)
    out = np.where(zero_rows, 0.0, out)

    pos_rows = finite_rows & (mmax > 0.0)
    if bool(np.any(pos_rows)):
        safe_mmax = np.where(pos_rows, mmax, 1.0)
        _, e_M = np.frexp(safe_mmax)
        M_sc = np.ldexp(np.where(pos_rows[:, None], abs_M, 0.0), np.where(pos_rows, -e_M, 0)[:, None])
        dot_sc = M_sc @ v_sc
        # Exact coordinate-support overlap: even if every scaled product underflows to 0.0
        # (e.g. [1.0, 2^-600, 0.0] . [0.0, 2^-600, 1.0]), overlapping nonzero coords bound error by (d+2)*ETA_MIN!
        overlap = ((abs_M > 0.0).astype(np.float64) @ (abs_v > 0.0).astype(np.float64)) > 0.0
        dot_pos = pos_rows & overlap
        dot_zero = pos_rows & (~overlap)
        out = np.where(dot_zero, 0.0, out)
        if bool(np.any(dot_pos)):
            q_ub = ((1.0 + _gamma_tilde(d + 4)) * dot_sc + float(d + 2) * _BINARY64_ETA_MIN) / ms
            exp = e_M.astype(np.int64) + int(e_v) - int(e_s)
            with np.errstate(over="ignore", invalid="ignore"):
                exp_clipped = np.clip(exp, -2000, 2000).astype(np.int32)
                res = np.ldexp(q_ub, exp_clipped)
            res_up = _bump_up_2ulp(res)
            out = np.where(dot_pos, res_up, out)
    return out


def _scaled_dot_div_with_err(
    M: np.ndarray,
    v: np.ndarray,
    std_x: float,
    extra_rel: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Scaling-safe `(val, err_ub)` for `(M @ v) / std_x` where `err_ub >= |val - (M_real @ v_real) / std_x|`.

    Row-scales `M` (`e_M`) and `v` (`e_v`) via `frexp`/`ldexp` into `[-1, 1]` before inner product
    so neither `2^-600` underflows nor `1e200` overflows prematurely.
    """
    k_rows, d = M.shape
    val_out = np.full((k_rows,), np.nan, dtype=np.float64)
    err_out = np.full((k_rows,), np.inf, dtype=np.float64)
    if (not math.isfinite(std_x)) or std_x <= 0.0 or (not bool(np.all(np.isfinite(v)))):
        return val_out, err_out

    abs_v = np.abs(v)
    vmax = float(np.max(abs_v))
    finite_rows = np.all(np.isfinite(M), axis=1)
    if vmax == 0.0:
        val_out = np.where(finite_rows, 0.0, np.nan)
        err_out = np.where(finite_rows, 0.0, np.inf)
        return val_out, err_out

    _, e_v = math.frexp(vmax)
    v_sc = np.ldexp(v, -e_v)
    abs_v_sc = np.abs(v_sc)
    ms, e_s = math.frexp(std_x)

    abs_M = np.abs(M)
    mmax = np.max(abs_M, axis=1)
    zero_rows = finite_rows & (mmax == 0.0)
    val_out = np.where(zero_rows, 0.0, val_out)
    err_out = np.where(zero_rows, 0.0, err_out)

    pos_rows = finite_rows & (mmax > 0.0)
    if bool(np.any(pos_rows)):
        safe_mmax = np.where(pos_rows, mmax, 1.0)
        _, e_M = np.frexp(safe_mmax)
        shift_M = np.where(pos_rows, -e_M, 0)[:, None]
        M_sc = np.ldexp(np.where(pos_rows[:, None], M, 0.0), shift_M)
        abs_M_sc = np.abs(M_sc)
        dot_sc = M_sc @ v_sc
        abs_dot_sc = abs_M_sc @ abs_v_sc
        overlap = ((abs_M > 0.0).astype(np.float64) @ (abs_v > 0.0).astype(np.float64)) > 0.0
        exp = e_M.astype(np.int64) + int(e_v) - int(e_s)
        exp_clipped = np.clip(exp, -2000, 2000).astype(np.int32)
        with np.errstate(over="ignore", invalid="ignore"):
            val_raw = np.ldexp(dot_sc / ms, exp_clipped)
            rel_fac = _gamma_tilde(d + 4) + float(extra_rel)
            err_sc = (rel_fac * abs_dot_sc + float(d + 2) * _BINARY64_ETA_MIN) / ms
            err_raw = np.ldexp((1.0 + 8.0 * _BINARY64_U) * err_sc, exp_clipped) + _BINARY64_U * np.abs(val_raw) + 2.0 * _BINARY64_ETA_MIN
        err_up = np.where(overlap, _bump_up_2ulp(err_raw), 0.0)
        val_out = np.where(pos_rows, np.where(overlap, val_raw, 0.0), val_out)
        err_out = np.where(pos_rows, np.where(np.isfinite(val_raw), err_up, np.inf), err_out)
    return val_out, err_out


def propagate_multilayer_error_budget(
    layer_lipschitz: Sequence[float | int | Fraction],
    layer_local_errors: Sequence[float | int | Fraction],
) -> dict[str, Any]:
    """Compute exact compositional `F4`/`F5b` multi-layer symbolic error budget in exact `Fraction`.

    Rejects nonfinite or negative `L_k < 0` / `eps_k < 0` fail-closed (`ValueError`).
    Emits exact rational strings plus upward-safe float previews (never underestimating the exact
    `Fraction` under subnormal underflow) and explicitly tags `"certification_tier": "symbolic_budget_only"`.
    """
    if len(layer_lipschitz) != len(layer_local_errors):
        raise ValueError("layer_lipschitz and layer_local_errors must have equal length")
    budget_q = Fraction(0)
    traj_q: list[Fraction] = [Fraction(0)]
    for idx, (L_k, eps_k) in enumerate(zip(layer_lipschitz, layer_local_errors)):
        l_q = _to_exact_fraction(L_k, f"layer_lipschitz[{idx}]")
        e_q = _to_exact_fraction(eps_k, f"layer_local_errors[{idx}]")
        if l_q < 0:
            raise ValueError(f"layer_lipschitz[{idx}] must be >= 0; got {L_k!r}")
        if e_q < 0:
            raise ValueError(f"layer_local_errors[{idx}] must be >= 0; got {eps_k!r}")
        budget_q = l_q * budget_q + e_q
        traj_q.append(budget_q)
    return {
        "n_layers": len(layer_lipschitz),
        "final_body_error_budget": _fraction_to_float_upper(budget_q),
        "final_body_error_budget_exact": str(budget_q),
        "layer_budgets": [_fraction_to_float_upper(q) for q in traj_q],
        "layer_budgets_exact": [str(q) for q in traj_q],
        "certification_tier": "symbolic_budget_only",
        "unconditional_theorem_certified": False,
    }


def audit_runtime_observable_margin_guard(
    score_comp: np.ndarray,
    body_error_budget: float | int | Fraction,
    l_read: float | int | Fraction = 1.0,
    score_host: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit `F1`: certify host top-1 strictly from compressed margin `m_comp > 2 * l_read * body_error_budget`.

    Rejects nonfinite or negative `body_error_budget`/`l_read` and nonfinite score arrays fail-closed.
    Computes `m_comp`, `delta_bound`, and `actual_uniform_score_err` in exact dyadic `Fraction`
    with zero `1e-12` tolerance slack.
    """
    sc = np.asarray(score_comp, dtype=np.float64)
    if sc.ndim != 1 or sc.shape[0] < 2:
        raise ValueError(f"score_comp must be 1D with length >= 2; got shape {sc.shape}")
    if not bool(np.all(np.isfinite(sc))):
        raise ValueError("score_comp must contain only finite entries")

    budget_q = _to_exact_fraction(body_error_budget, "body_error_budget")
    l_read_q = _to_exact_fraction(l_read, "l_read")
    if budget_q < 0:
        raise ValueError(f"body_error_budget must be >= 0; got {body_error_budget!r}")
    if l_read_q < 0:
        raise ValueError(f"l_read must be >= 0; got {l_read!r}")

    sc_q = [Fraction(float(v)) for v in sc]
    # Exact tie-consistent top-2 selection in Fraction
    order = sorted(range(len(sc_q)), key=lambda i: (sc_q[i], -i), reverse=True)
    w_c, r_c = int(order[0]), int(order[1])
    m_comp_q = sc_q[w_c] - sc_q[r_c]
    delta_q = l_read_q * budget_q
    certified = (2 * delta_q) < m_comp_q

    out: dict[str, Any] = {
        "comp_winner": w_c,
        "comp_runner_up": r_c,
        "m_comp": float(m_comp_q),
        "m_comp_exact": str(m_comp_q),
        "delta_bound": _fraction_to_float_upper(delta_q),
        "delta_bound_exact": str(delta_q),
        "certified_without_host": bool(certified),
        "herr_verified": False,
    }
    if score_host is not None:
        sh = np.asarray(score_host, dtype=np.float64)
        if sh.ndim != 1 or sh.shape != sc.shape:
            raise ValueError(f"score_host must have shape {sc.shape}; got {sh.shape}")
        if not bool(np.all(np.isfinite(sh))):
            raise ValueError("score_host must contain only finite entries")
        sh_q = [Fraction(float(v)) for v in sh]
        w_h = int(max(range(len(sh_q)), key=lambda i: (sh_q[i], -i)))
        diffs_q = [a - b for a, b in zip(sc_q, sh_q)]
        actual_uniform_q = max(abs(d) for d in diffs_q)
        mean_q = sum(diffs_q, Fraction(0)) / Fraction(len(diffs_q))
        actual_centered_q = max(abs(d - mean_q) for d in diffs_q)
        bound_valid = actual_uniform_q <= delta_q
        out["host_winner"] = w_h
        out["actual_uniform_score_err"] = _fraction_to_float_upper(actual_uniform_q)
        out["actual_uniform_score_err_exact"] = str(actual_uniform_q)
        out["actual_centered_score_err"] = _fraction_to_float_upper(actual_centered_q)
        out["actual_centered_score_err_exact"] = str(actual_centered_q)
        out["bound_valid"] = bool(bound_valid)
        out["herr_verified"] = bool(bound_valid)
        out["exact_top1_match"] = bool(w_c == w_h)
        out["guard_violation"] = bool(certified and bound_valid and (w_c != w_h))
    return out


def run_three_tier_fused_stream(
    queries: Sequence[Any],
    tier1_try: Callable[[Any], tuple[bool, Any]],
    tier2_try: Callable[[Any], tuple[bool, Any]],
    host_eval: Callable[[Any], Any],
    on_escalate: Callable[[Any, Any], None] | None = None,
) -> dict[str, Any]:
    """Execute the `F2` three-tier fused runtime dispatch with exact partition & zero-silent-error check."""
    t1_hits = 0
    t2_hits = 0
    t3_esc = 0
    silent_errors = 0
    tier_trace: list[int] = []

    for q in queries:
        ok1, pred1 = tier1_try(q)
        if ok1:
            t1_hits += 1
            pred = pred1
            tier_trace.append(1)
        else:
            ok2, pred2 = tier2_try(q)
            if ok2:
                t2_hits += 1
                pred = pred2
                tier_trace.append(2)
            else:
                t3_esc += 1
                pred = host_eval(q)
                tier_trace.append(3)
                if on_escalate is not None:
                    on_escalate(q, pred)
        if pred != host_eval(q):
            silent_errors += 1

    n = len(queries)
    return {
        "n_queries": n,
        "tier1_readout_chart_hits": t1_hits,
        "tier2_compressed_mlp_hits": t2_hits,
        "tier3_host_escalations": t3_esc,
        "partition_exact": (t1_hits + t2_hits + t3_esc) == n,
        "atlas_coverage_rate": (t1_hits + t2_hits) / max(n, 1),
        "silent_errors": silent_errors,
        "tier_trace": tier_trace,
    }


def audit_compression_crossover_and_asymptote(
    p_raw: float,
    k_charts: int,
    p_chart: float,
    e_exceptions: int,
    p_exc: float,
    n_stream: int,
    s_spawns: int,
    u_cap: int,
    eps: float = 0.1,
) -> dict[str, Any]:
    """Audit `F3`: whole-model parameter compression crossover + amortized online hit-rate asymptote."""
    p_tot = float(k_charts * p_chart + e_exceptions * p_exc)
    ratio = float(p_raw / p_tot) if p_tot > 0.0 else float("inf")
    hit_rate = float(n_stream - s_spawns) / max(n_stream, 1)
    threshold_n = float(u_cap) / float(eps)
    return {
        "p_raw": float(p_raw),
        "p_atlas_total": p_tot,
        "compression_ratio": ratio,
        "strictly_compressed": p_tot < p_raw,
        "stream_length": n_stream,
        "spawns": s_spawns,
        "hit_rate": hit_rate,
        "asymptote_threshold_N": threshold_n,
        "past_asymptote_threshold": float(n_stream) > threshold_n,
        "exceeds_target_hit_rate": hit_rate > (1.0 - eps),
    }


class FusedSubspaceChartRouter:
    """Online `R3_1` subspace-split full-vocabulary readout chart router (pure NumPy, zero silent errors).

    Stores per-chart `(center x_c, std, winner w, margins0, m0_err, hard_rivals)` and certifies exact
    full-vocabulary argmax preservation across ALL `V` tokens via scaling-safe `frexp`/`ldexp`
    outward-rounded IEEE-754 `binary64` error bounds matching `F5a`
    (`rounded_chart_transport_margin_certifies_both_real_and_float_host`).
    """

    def __init__(
        self,
        A: np.ndarray,
        b: np.ndarray,
        eps: float = 1e-5,
        top_k_candidates: int = 8,
    ):
        A_arr = np.asarray(A, dtype=np.float64)
        b_arr = np.asarray(b, dtype=np.float64)
        if A_arr.ndim != 2 or A_arr.shape[0] < 2 or A_arr.shape[1] < 1:
            raise ValueError(f"A must be 2D with shape (V>=2, D>=1); got {A_arr.shape}")
        if b_arr.ndim != 1 or b_arr.shape[0] != A_arr.shape[0]:
            raise ValueError(f"b must be 1D with length V={A_arr.shape[0]}; got {b_arr.shape}")
        if not bool(np.all(np.isfinite(A_arr))):
            raise ValueError("Nonfinite entries in readout matrix A are forbidden")
        if not bool(np.all(np.isfinite(b_arr))):
            raise ValueError("Nonfinite entries in readout bias b are forbidden")
        eps_f = float(eps)
        if not math.isfinite(eps_f) or eps_f < 0.0:
            raise ValueError(f"eps must be finite and >= 0; got {eps!r}")
        top_k = int(top_k_candidates)
        if top_k < 1:
            raise ValueError(f"top_k_candidates must be >= 1; got {top_k_candidates!r}")

        self.A = A_arr.copy()
        self.b = b_arr.copy()
        self.eps = eps_f
        self.top_k_candidates = top_k
        self.V, self.D = self.A.shape
        self._abs_A = np.abs(self.A)
        self._abs_b = np.abs(self.b)
        self._gamma_D = _gamma_tilde(self.D + 2)
        self._gamma_2 = _gamma_tilde(2)
        self.charts: list[dict[str, Any]] = []
        self._centers_cap = 256
        self._centers_buf = np.empty((self._centers_cap, self.D), dtype=np.float64)
        self._n_centers = 0
        # Cache direct (dA, dA_norms_ub, db, db_err) per unique winner token (scaling-safe, Hauser-tight!)
        self._winner_tables: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def _host_eval_error_bound(self, x_c: np.ndarray, std_x: float) -> np.ndarray:
        """Scaling-safe upward-rounded bound `etaX[i] >= |fl((A[i]@x_c)/std_x + b[i]) - sReal[i]|`."""
        abs_x = np.abs(x_c)
        abs_dot_div_ub = _scaled_abs_dot_div_upper(self._abs_A, abs_x, std_x)
        # Also detect unscaled host `fl(A[i] @ x_c)` intermediate overflow (e.g. `1e200 * 1e200 / 1e200`)
        unscaled_abs_dot_ub = _scaled_abs_dot_div_upper(self._abs_A, abs_x, 1.0)
        # Account for unscaled host `fl(A[i,j] * x_c[j])` subnormal underflows divided by `std_x`
        subnorm_div_ub = _mul_div_nonneg_upper(float(self.D + 4), _BINARY64_ETA_MIN, std_x)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            raw = (
                self._gamma_D * abs_dot_div_ub
                + self._gamma_2 * self._abs_b
                + subnorm_div_ub
                + 4.0 * _BINARY64_ETA_MIN
            )
            res = (1.0 + 8.0 * _BINARY64_U) * raw + 4.0 * _BINARY64_ETA_MIN
            res = np.where(np.isfinite(unscaled_abs_dot_ub), res, np.inf)
        return _bump_up_2ulp(res)

    def _get_winner_tables(self, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if w not in self._winner_tables:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                aw = self.A[w]
                # Direct row-difference `A[w] - A` + Hauser's theorem (zero subnormal subtraction error!)
                dA = aw[None, :] - self.A
                dA_norms_ub = np.nextafter((1.0 + 4.0 * _BINARY64_U) * _row_l2_norm_upper(dA), np.inf)
                bw = float(self.b[w])
                db = bw - self.b
                # Hauser's theorem on `fl(bw - b[i])`: error <= (u/(1-u)) * |db[i]| <= 2*u*|db[i]|
                db_err = np.where(db == 0.0, 0.0, _bump_up_2ulp(2.0 * _BINARY64_U * np.abs(db)))
            self._winner_tables[w] = (dA, dA_norms_ub, db, db_err)
        return self._winner_tables[w]

    def _subset_certified_lower_bound(
        self,
        ch: dict[str, Any],
        sub: np.ndarray,
        dx: np.ndarray,
        std_x: float,
        rho: float,
        rho_err: float,
        eta_x: np.ndarray,
        dA: np.ndarray,
        db: np.ndarray,
        db_err: np.ndarray,
    ) -> np.ndarray:
        """Compute scaling-safe transported margin lower bound `mHat - (tau + etaX[w] + etaX[sub])` for `sub`."""
        w_c = ch["w"]
        m0_sub = ch["margins0"][sub]
        m0_err_sub = ch["m0_err"][sub]
        db_sub = db[sub]
        db_err_sub = db_err[sub]
        dA_sub = dA[sub]

        # By Hauser's theorem, `dA_sub` and `dx` each have relative error <= 2*u (zero subnormal error!),
        # contributing <= 5*u relative error to `(|dA_sub| @ |dx|) / std_x`.
        term3, e_t3 = _scaled_dot_div_with_err(dA_sub, dx, std_x, extra_rel=6.0 * _BINARY64_U)

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            term1 = rho * m0_sub
            one_minus_rho = 1.0 - rho
            term2 = one_minus_rho * db_sub
            m_hat = term1 + term2 + term3

            e_t1 = (
                _mul_div_nonneg_upper(rho, m0_err_sub, 1.0)
                + _mul_div_nonneg_upper(rho_err, np.abs(m0_sub) + m0_err_sub, 1.0)
                + _BINARY64_U * np.abs(term1)
                + _BINARY64_ETA_MIN
            )
            omr_err = rho_err + _BINARY64_U * (1.0 + abs(rho)) + _BINARY64_ETA_MIN
            e_t2 = (
                _mul_div_nonneg_upper(abs(one_minus_rho), db_err_sub, 1.0)
                + _mul_div_nonneg_upper(omr_err, np.abs(db_sub) + db_err_sub, 1.0)
                + _BINARY64_U * np.abs(term2)
                + _BINARY64_ETA_MIN
            )
            e_add = 2.0 * _BINARY64_U * (np.abs(term1) + np.abs(term2) + np.abs(term3))
            tau_sub = _bump_up_2ulp((1.0 + 16.0 * _BINARY64_U) * (e_t1 + e_t2 + e_t3 + e_add) + 8.0 * _BINARY64_ETA_MIN)
            total_err = _bump_up_2ulp(
                (1.0 + 8.0 * _BINARY64_U) * (tau_sub + float(eta_x[w_c]) + eta_x[sub]) + 4.0 * _BINARY64_ETA_MIN
            )
            return m_hat - total_err

    def try_certify_with_margin_lb(
        self,
        x_c: np.ndarray,
        std_x: float,
    ) -> tuple[bool, int | None, int | None, float | None]:
        """Try to certify `x_c` with scaling-safe IEEE-754 `binary64` rounding bounds across ALL `V` tokens.

        Returns `(hit, winner_id, chart_id, min_margin_lb)`. Whenever `hit=True`, `min_margin_lb > 0`
        is finite and certifies BOTH exact real dominance AND IEEE-754 float host dominance (`F5a`).
        Any nonfinite input/intermediate or rounding/underflow overlap with `0` returns `(False, None, None, None)`.
        """
        if self._n_centers == 0:
            return False, None, None, None
        x_arr = np.asarray(x_c, dtype=np.float64)
        std_f = float(std_x)
        if x_arr.ndim != 1 or x_arr.shape[0] != self.D:
            return False, None, None, None
        if not bool(np.all(np.isfinite(x_arr))) or not math.isfinite(std_f) or std_f <= 0.0:
            return False, None, None, None

        eta_x = self._host_eval_error_bound(x_arr, std_f)
        if not bool(np.all(np.isfinite(eta_x))):
            return False, None, None, None

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            diffs = self._centers_buf[: self._n_centers] - x_arr[None, :]
            dists = _row_l2_norm_upper(diffs)
        finite_cands = np.where(np.isfinite(dists))[0]
        if len(finite_cands) == 0:
            return False, None, None, None
        k = min(self.top_k_candidates, len(finite_cands))
        if k < len(finite_cands):
            sub_order = np.argpartition(dists[finite_cands], k - 1)[:k]
            cand_idxs = finite_cands[sub_order[np.argsort(dists[finite_cands[sub_order]])]]
        else:
            cand_idxs = finite_cands[np.argsort(dists[finite_cands])]

        for idx_np in cand_idxs:
            ch_idx = int(idx_np)
            ch = self.charts[ch_idx]
            w_c = ch["w"]
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                rho = ch["std"] / std_f
                rho_err = float(np.nextafter(_BINARY64_U * abs(rho) + _BINARY64_ETA_MIN, np.inf))
                dx = x_arr - ch["x_c"]
            if not (math.isfinite(rho) and math.isfinite(rho_err) and rho > 0.0):
                continue
            if not bool(np.all(np.isfinite(dx))):
                continue

            dA, dA_norms_ub, db, db_err = self._get_winner_tables(w_c)
            if not (bool(np.all(np.isfinite(db_err))) and bool(np.all(np.isfinite(dA)))):
                continue

            # Tier 1: Exact scaling-safe fast-reject on chart's hardest rivals
            hard = ch["hard_rivals"]
            if len(hard) > 0:
                h_lb = self._subset_certified_lower_bound(
                    ch, hard, dx, std_f, rho, rho_err, eta_x, dA, db, db_err
                )
                if (not bool(np.all(np.isfinite(h_lb)))) or float(np.min(h_lb)) <= 0.0:
                    continue

            # Tier 2: Full-vocab coarse Cauchy bound with scaling-safe `frexp`/`ldexp` arithmetic
            dx_n_ub = float(np.nextafter((1.0 + 4.0 * _BINARY64_U) * _row_l2_norm_upper(dx), np.inf))
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                term1_all = rho * ch["margins0"]
                one_minus_rho = 1.0 - rho
                omr_err = rho_err + _BINARY64_U * (1.0 + abs(rho)) + _BINARY64_ETA_MIN
                term2_mag = _mul_div_nonneg_upper(abs(one_minus_rho), np.abs(db), 1.0)
                term3_mag = _mul_div_nonneg_upper(dA_norms_ub, dx_n_ub, std_f)
                coarse_tau = _bump_up_2ulp(
                    (1.0 + 16.0 * _BINARY64_U)
                    * (
                        _mul_div_nonneg_upper(rho, ch["m0_err"], 1.0)
                        + _mul_div_nonneg_upper(rho_err, np.abs(ch["margins0"]) + ch["m0_err"], 1.0)
                        + _mul_div_nonneg_upper(abs(one_minus_rho), db_err, 1.0)
                        + _mul_div_nonneg_upper(omr_err, np.abs(db) + db_err, 1.0)
                        + 3.0 * _BINARY64_U * (np.abs(term1_all) + term2_mag + term3_mag)
                    )
                    + 8.0 * _BINARY64_ETA_MIN
                )
                coarse_total_err = _bump_up_2ulp(
                    (1.0 + 8.0 * _BINARY64_U) * (coarse_tau + float(eta_x[w_c]) + eta_x) + 4.0 * _BINARY64_ETA_MIN
                )
                coarse_lb = term1_all - term2_mag - term3_mag - coarse_total_err
            coarse_lb[w_c] = np.inf

            rival_mask = np.ones(self.V, dtype=bool)
            rival_mask[w_c] = False
            # Force ANY non-positive, -inf, OR NaN entry into `frontier`!
            frontier = np.where(rival_mask & ((~np.isfinite(coarse_lb)) | (~(coarse_lb > 0.0))))[0]
            if len(frontier) == 0:
                min_lb = float(np.min(coarse_lb[rival_mask]))
                if math.isfinite(min_lb) and min_lb > 0.0:
                    ch["hits"] += 1
                    return True, w_c, ch_idx, min_lb
                continue

            f_lb = self._subset_certified_lower_bound(
                ch, frontier, dx, std_f, rho, rho_err, eta_x, dA, db, db_err
            )
            if (not bool(np.all(np.isfinite(f_lb)))) or float(np.min(f_lb)) <= 0.0:
                continue
            min_f = float(np.min(f_lb))
            non_frontier_mask = rival_mask.copy()
            non_frontier_mask[frontier] = False
            if bool(np.any(non_frontier_mask)):
                non_f_vals = coarse_lb[non_frontier_mask]
                if not bool(np.all(np.isfinite(non_f_vals))):
                    continue
                min_lb = min(min_f, float(np.min(non_f_vals)))
            else:
                min_lb = min_f
            if math.isfinite(min_lb) and min_lb > 0.0:
                ch["hits"] += 1
                return True, w_c, ch_idx, min_lb

        return False, None, None, None

    def try_certify(self, x_c: np.ndarray, std_x: float) -> tuple[bool, int | None, int | None]:
        """Try to certify `x_c` against existing charts across ALL `V` vocab tokens (`F5a`)."""
        hit, w_c, ch_idx, _ = self.try_certify_with_margin_lb(x_c, std_x)
        return hit, w_c, ch_idx

    def spawn_chart(self, x_c: np.ndarray, std_x: float, logits: np.ndarray, winner: int) -> int:
        """Spawn a new certified chart centered at `(x_c, std_x, winner)` (fail-closed validation)."""
        x_arr = np.asarray(x_c, dtype=np.float64)
        logits_arr = np.asarray(logits, dtype=np.float64)
        std_f = float(std_x)
        w_int = int(winner)
        if x_arr.ndim != 1 or x_arr.shape[0] != self.D or not bool(np.all(np.isfinite(x_arr))):
            raise ValueError("spawn_chart requires finite 1D x_c of length D")
        if not math.isfinite(std_f) or std_f <= 0.0:
            raise ValueError(f"spawn_chart requires finite std_x > 0; got {std_x!r}")
        if logits_arr.ndim != 1 or logits_arr.shape[0] != self.V or not bool(np.all(np.isfinite(logits_arr))):
            raise ValueError("spawn_chart requires finite 1D logits of length V")
        if w_int < 0 or w_int >= self.V:
            raise ValueError(f"spawn_chart winner {w_int} out of range [0, {self.V})")

        eta_c = self._host_eval_error_bound(x_arr, std_f)
        if not bool(np.all(np.isfinite(eta_c))):
            raise ValueError("spawn_chart center host evaluation error bound overflowed")
        with np.errstate(over="ignore", invalid="ignore"):
            lw = float(logits_arr[w_int])
            margins0 = lw - logits_arr
            # Hauser's theorem on `fl(lw - logits_arr[i])`
            m0_sub_err = np.where(margins0 == 0.0, 0.0, _bump_up_2ulp(2.0 * _BINARY64_U * np.abs(margins0)))
            m0_err = _bump_up_2ulp(
                (1.0 + 8.0 * _BINARY64_U) * (float(eta_c[w_int]) + eta_c + m0_sub_err) + 4.0 * _BINARY64_ETA_MIN
            )
        if not (bool(np.all(np.isfinite(margins0))) and bool(np.all(np.isfinite(m0_err)))):
            raise ValueError("spawn_chart margins or margin error bounds overflowed")

        cid = len(self.charts)
        m_tmp = margins0.copy()
        m_tmp[w_int] = np.inf
        k_hard = min(16, self.V - 1)
        hard = np.argpartition(m_tmp, k_hard - 1)[:k_hard]
        self.charts.append({
            "id": cid,
            "w": w_int,
            "x_c": x_arr.copy(),
            "std": std_f,
            "margins0": margins0,
            "m0_err": m0_err,
            "hard_rivals": hard,
            "hits": 0,
        })
        self._get_winner_tables(w_int)
        if self._n_centers >= self._centers_cap:
            self._centers_cap *= 2
            new_buf = np.empty((self._centers_cap, self.D), dtype=np.float64)
            new_buf[: self._n_centers] = self._centers_buf[: self._n_centers]
            self._centers_buf = new_buf
        self._centers_buf[self._n_centers] = x_arr
        self._n_centers += 1
        return cid
