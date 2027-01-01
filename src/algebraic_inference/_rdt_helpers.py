"""Self-contained IEEE-754 `binary32` rank Galois adjunction and Čech-nerve Betti helpers.

Pure stdlib (`fractions.Fraction`) + `numpy` (`0` external pillar imports, `0` bare `assert`s).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any, Sequence

import numpy as np

MAX_B32_FINITE_RANK = 0x7F7FFFFF
ONE_B32_RANK = 0x3F800000
ONE_NEXT_B32_RANK = 0x3F800001


def b32_pos_val(rank: int) -> Fraction:
    """Exact rational value of a nonnegative IEEE-754 binary32 rank."""
    if rank < 0:
        raise ValueError(f"b32_pos_val expects rank >= 0, got {rank}")
    if rank == 0:
        return Fraction(0)
    if rank <= MAX_B32_FINITE_RANK:
        exp_field = rank >> 23
        mant = rank & 0x7FFFFF
        if exp_field == 0:
            return Fraction(mant, 1 << 149)
        shift = exp_field - 150
        sig = (1 << 23) + mant
        if shift >= 0:
            return Fraction(sig << shift, 1)
        return Fraction(sig, 1 << (-shift))
    max_val = b32_pos_val(MAX_B32_FINITE_RANK)
    return max_val + Fraction(rank - MAX_B32_FINITE_RANK, 1)


def b32_val(rank: int) -> Fraction:
    """Exact rational value of a signed IEEE-754 binary32 rank."""
    return b32_pos_val(rank) if rank >= 0 else -b32_pos_val(-rank)


def b32_floor_rank(x: Fraction) -> int:
    """Exact Galois right adjoint `max {k in Z | b32_val(k) <= x}`."""
    x_frac = Fraction(x)
    if x_frac == 0:
        return 0
    if x_frac > 0:
        max_val = b32_pos_val(MAX_B32_FINITE_RANK)
        if x_frac >= max_val:
            return MAX_B32_FINITE_RANK + math.floor(x_frac - max_val)
        lo, hi = 0, MAX_B32_FINITE_RANK
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if b32_pos_val(mid) <= x_frac:
                lo = mid
            else:
                hi = mid - 1
        return lo
    ax = -x_frac
    max_val = b32_pos_val(MAX_B32_FINITE_RANK)
    if ax > max_val:
        return -(MAX_B32_FINITE_RANK + math.ceil(ax - max_val))
    lo, hi = 1, MAX_B32_FINITE_RANK
    while lo < hi:
        mid = (lo + hi) // 2
        if b32_pos_val(mid) >= ax:
            hi = mid
        else:
            lo = mid + 1
    return -lo


@dataclass(frozen=True)
class SimplicialHomologyCertificate:
    max_degree: int
    f_vector: tuple[int, ...]
    euler_characteristic: int
    betti_numbers: tuple[int, ...]
    hodge_harmonic_nullities: tuple[int, ...]
    max_d2_residual: float
    max_hodge_harmonic_residual: float
    euler_poincare_residual: int


def _boxes_overlap_matrix(
    lo_a: np.ndarray, hi_a: np.ndarray, lo_b: np.ndarray, hi_b: np.ndarray, tol: float
) -> np.ndarray:
    if lo_a.shape[1] == 2:
        return (
            (lo_a[:, 0:1] <= hi_b[None, :, 0] + tol)
            & (lo_b[None, :, 0] <= hi_a[:, 0:1] + tol)
            & (lo_a[:, 1:2] <= hi_b[None, :, 1] + tol)
            & (lo_b[None, :, 1] <= hi_a[:, 1:2] + tol)
        )
    return np.all(
        (lo_a[:, None, :] <= hi_b[None, :, :] + tol) & (lo_b[None, :, :] <= hi_a[:, None, :] + tol),
        axis=2,
    )


def validate_simplicial_complex(simplices: Sequence[Sequence[Any]]) -> tuple[tuple[Any, ...], ...]:
    canon_set: set[tuple[Any, ...]] = set()
    for raw in simplices:
        verts = tuple(sorted(raw))
        if len(verts) == 0:
            raise ValueError("Simplicial complex must not contain the empty simplex")
        if len(set(verts)) != len(verts):
            raise ValueError(f"Simplex contains duplicate vertices: {raw!r}")
        canon_set.add(verts)
    for simp in canon_set:
        if len(simp) >= 2:
            for j in range(len(simp)):
                face = simp[:j] + simp[j + 1 :]
                if face not in canon_set:
                    raise ValueError(f"Simplicial complex is not downward-closed: missing face {face!r}")
    return tuple(sorted(canon_set, key=lambda s: (len(s), s)))


def _simplices_by_degree(canon_simplices: tuple[tuple[Any, ...], ...]) -> dict[int, tuple[tuple[Any, ...], ...]]:
    by_deg: dict[int, list[tuple[Any, ...]]] = {}
    for s in canon_simplices:
        by_deg.setdefault(len(s) - 1, []).append(s)
    return {q: tuple(sorted(ss)) for q, ss in by_deg.items()}


def simplicial_coboundary_matrix(simplices: Sequence[Sequence[Any]], degree: int) -> np.ndarray:
    if degree < 0:
        raise ValueError(f"Degree must be non-negative, got {degree}")
    canon = validate_simplicial_complex(simplices)
    by_deg = _simplices_by_degree(canon)
    q_simps = by_deg.get(degree, ())
    qp1_simps = by_deg.get(degree + 1, ())
    mat = np.zeros((len(qp1_simps), len(q_simps)), dtype=np.float64)
    if not q_simps or not qp1_simps:
        return mat
    q_index = {s: idx for idx, s in enumerate(q_simps)}
    for row_idx, tau in enumerate(qp1_simps):
        for j in range(len(tau)):
            face = tau[:j] + tau[j + 1 :]
            mat[row_idx, q_index[face]] += -1.0 if (j % 2 == 1) else 1.0
    return mat


def exact_rational_rank(mat: np.ndarray) -> int:
    rows, cols = mat.shape
    if rows == 0 or cols == 0:
        return 0
    work = [[Fraction(int(round(float(mat[r, c])))) for c in range(cols)] for r in range(rows)]
    rank = 0
    for c in range(cols):
        piv = None
        for r in range(rank, rows):
            if work[r][c] != 0:
                piv = r
                break
        if piv is None:
            continue
        work[rank], work[piv] = work[piv], work[rank]
        piv_val = work[rank][c]
        work[rank] = [v / piv_val for v in work[rank]]
        for r in range(rank + 1, rows):
            factor = work[r][c]
            if factor != 0:
                row_piv = work[rank]
                row_r = work[r]
                for k in range(c, cols):
                    row_r[k] -= factor * row_piv[k]
        rank += 1
        if rank == rows:
            break
    return rank


def cech_nerve_from_boxes(
    lo_arr: np.ndarray,
    hi_arr: np.ndarray,
    *,
    tol: float = 1e-12,
    max_degree: int | None = None,
) -> tuple[tuple[int, ...], ...]:
    lo = np.asarray(lo_arr, dtype=np.float64)
    hi = np.asarray(hi_arr, dtype=np.float64)
    n = lo.shape[0]
    if n == 0:
        return ()
    ov = _boxes_overlap_matrix(lo, hi, lo, hi, tol)
    adj: list[list[int]] = [[j for j in range(i + 1, n) if bool(ov[i, j])] for i in range(n)]
    simplices: list[tuple[int, ...]] = []
    max_size = n if max_degree is None else int(max_degree) + 1

    def _extend(clique: tuple[int, ...], candidates: list[int]) -> None:
        simplices.append(clique)
        if len(clique) >= max_size:
            return
        for idx, v in enumerate(candidates):
            next_cands = [u for u in candidates[idx + 1 :] if bool(ov[v, u])]
            _extend(clique + (v,), next_cands)

    for i in range(n):
        _extend((i,), adj[i])
    return tuple(sorted(simplices, key=lambda s: (len(s), s)))


def certify_cech_nerve_homology(
    simplices: Sequence[Sequence[Any]],
    *,
    max_degree: int | None = None,
    tol: float = 1e-10,
) -> SimplicialHomologyCertificate:
    canon = validate_simplicial_complex(simplices)
    by_deg = _simplices_by_degree(canon)
    top_deg = max(by_deg.keys(), default=0)
    use_max = top_deg if max_degree is None else max(int(max_degree), top_deg)
    f_vec = tuple(len(by_deg.get(q, ())) for q in range(use_max + 1))
    chi = sum((-1 if q % 2 == 1 else 1) * f_vec[q] for q in range(len(f_vec)))
    d_mats = [simplicial_coboundary_matrix(canon, q) for q in range(use_max + 1)]
    ranks = [exact_rational_rank(d_mats[q]) for q in range(use_max + 1)]
    max_d2 = 0.0
    for q in range(use_max):
        if d_mats[q + 1].size > 0 and d_mats[q].size > 0:
            err = float(np.linalg.norm(d_mats[q + 1] @ d_mats[q], ord="fro"))
            if err > max_d2:
                max_d2 = err
    bettis: list[int] = []
    nullities: list[int] = []
    max_harm_res = 0.0
    for q in range(use_max + 1):
        ker_dim = f_vec[q] - ranks[q]
        img_prev = 0 if q == 0 else ranks[q - 1]
        bettis.append(ker_dim - img_prev)
        n_q = f_vec[q]
        if n_q == 0:
            nullities.append(0)
        else:
            L_up = d_mats[q].T @ d_mats[q]
            L_down = np.zeros((n_q, n_q), dtype=np.float64) if q == 0 else d_mats[q - 1] @ d_mats[q - 1].T
            eigvals = np.linalg.eigvalsh(L_down + L_up)
            zero_mask = np.abs(eigvals) <= tol
            nullities.append(int(np.sum(zero_mask)))
            if bool(np.any(zero_mask)):
                harm_err = float(np.max(np.abs(eigvals[zero_mask])))
                if harm_err > max_harm_res:
                    max_harm_res = harm_err
    alt_betti = sum((-1 if q % 2 == 1 else 1) * bettis[q] for q in range(len(bettis)))
    return SimplicialHomologyCertificate(
        max_degree=use_max,
        f_vector=f_vec,
        euler_characteristic=chi,
        betti_numbers=tuple(bettis),
        hodge_harmonic_nullities=tuple(nullities),
        max_d2_residual=max_d2,
        max_hodge_harmonic_residual=max_harm_res,
        euler_poincare_residual=chi - alt_betti,
    )
