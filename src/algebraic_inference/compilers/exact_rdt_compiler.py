"""Constructive RDT & Datasheet -> Certified Native `Binary32` Network Compiler (`algebraic_inference.compilers.exact_rdt_compiler`).

Pure Python stdlib + `fractions.Fraction` + `numpy` (DLL-free, zero external Node/`Handwired`
dependency, zero PyTorch/organism imports, `-B -O`-safe with zero bare `assert`s).

Operationalizes the formal synthesis theorems of:
  - `AtlasTheory.RDT.ChamberwiseAffineAndGLUCompiler` (`ENS1-ENS4`: 1-layer ReLU wall-jump rank-1
    cocycle test & weight recovery, 4-chamber quadrant obstruction detection, `delta`-slab
    clipped-ramp ReGLU chamber patching, and `2k`-neuron AM-GM balanced antipodal-paired GLU /
    Pre-Norm quadratic RDT synthesis),
  - `AtlasTheory.Numerics.OptimalFiberBinary32NetSynthesis` (`ENS5-ENS8`: Hahn-Jordan `kappa = 1`
    zero-cancellation branch split, order-independent non-negative tree float positivity, coupled
    `Binary32.project` + Higham `RoundedEval` tree dot-product margin warranty, and binary-`max`
    join polymorphism unique greatest global datasheet section), and
  - `AtlasTheory.Crystallization.SemanticCircuitRecompilation` (`ENS12`: closed-loop construct ->
    cold readback Cech-nerve & Eckmann-Hodge Betti isomorphism).

Declared Blind Class & Scope Boundaries:
  - `chamberRampReGLU` (`ENS3`) achieves exact `0.0` approximation residual on `delta`-cleared
    strict chamber interiors `|<w_i, x> + b_i| >= delta`; inside the thin `(-delta, +delta)` wall
    slab, continuous clipped ramps interpolate smoothly rather than jumping discontinuously.
  - Floating-point tree-rounding warranties (`ENS6-ENS7`) hold for finite non-overflowing IEEE-754
    `binary32` / `bfloat16` operands (`|v| < overflowMidpoint`).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import struct
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .. import _datasheet_shim as DS
from verification_kernel.certificates.core import decide
from .._rdt_helpers import (
    MAX_B32_FINITE_RANK,
    b32_floor_rank,
    b32_val,
)
from .._rdt_helpers import (
    cech_nerve_from_boxes,
    certify_cech_nerve_homology,
)


U_FP32 = float(2.0**-24)
U_BF16 = float(2.0**-8)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"[exact_rdt_compiler] {message}")


def project_b32_scalar(x: float) -> float:
    """IEEE-754 round-to-nearest-even `binary32` projection (`Binary32.project`)."""
    return float(struct.unpack("<f", struct.pack("<f", float(x)))[0])


def project_b32_array(arr: np.ndarray) -> np.ndarray:
    """Coordinatewise IEEE-754 RNE `binary32` projection promoted back to `float64` for exact comparison."""
    return np.asarray(arr, dtype=np.float32).astype(np.float64)


def project_bf16_scalar(x: float) -> float:
    """IEEE-754 round-to-nearest-even `bfloat16` projection."""
    f32_bits = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    exp = (f32_bits >> 23) & 0xFF
    if exp == 0xFF:
        return float(x)
    lsb = (f32_bits >> 16) & 1
    rounding_bias = 0x7FFF + lsb
    bf16_bits = (f32_bits + rounding_bias) & 0xFFFF0000
    return float(struct.unpack("<f", struct.pack("<I", bf16_bits))[0])


def rounded_tree_sum(values: Sequence[float], *, order: str = "pairwise", fmt: str = "fp32") -> float:
    """Evaluate a finite sum in `fp32` or `bf16` under explicit tree reduction orders (`ENS6-ENS7`)."""
    proj = project_b32_scalar if fmt == "fp32" else project_bf16_scalar
    vals = [proj(float(v)) for v in values]
    if not vals:
        return 0.0
    if order == "left_to_right":
        acc = vals[0]
        for v in vals[1:]:
            acc = proj(acc + v)
        return acc
    if order == "right_to_left":
        acc = vals[-1]
        for v in reversed(vals[:-1]):
            acc = proj(acc + v)
        return acc
    if order == "pairwise":
        cur = vals
        while len(cur) > 1:
            nxt: list[float] = []
            for idx in range(0, len(cur), 2):
                if idx + 1 < len(cur):
                    nxt.append(proj(cur[idx] + cur[idx + 1]))
                else:
                    nxt.append(cur[idx])
            cur = nxt
        return cur[0]
    raise ValueError(f"Unknown tree reduction order: {order!r}")


def higham_gamma(depth: int, u: float) -> float:
    """Higham error factor `gamma_d(u) = d * u / (1 - d * u)` (`FloatCancellationFlipLaw.highamGamma`)."""
    _require(depth >= 0 and u >= 0.0 and depth * u < 1.0, f"Invalid Higham parameters depth={depth}, u={u}")
    return (depth * u) / (1.0 - depth * u)


def fan_kappa(contribs: np.ndarray) -> float:
    """Exact rational condition number `kappa = G / M = 2 * CS - 1` (`ControlFlipLaw.kappa`, zero 1e-30 underflow cutoff)."""
    from fractions import Fraction
    from verification_kernel.certificates.semantic_applicability import exact_dyadic

    raw_arr = np.asarray(contribs, dtype=object)
    if raw_arr.size == 0:
        raise ValueError("fan_kappa: contribs must be non-empty")
    vals = [exact_dyadic(v, field_name="contribs") for v in raw_arr.flat]
    margin_q = sum(vals, Fraction(0))
    gross_q = sum((abs(v) for v in vals), Fraction(0))
    if margin_q == Fraction(0):
        return math.inf
    return float(gross_q / margin_q)


# =============================================================================
# Stage 1A: Multi-Port Polymorphism & Binary32 Rank-Clearing Gate (`ENS8`)
# =============================================================================


def is_max_polymorphism(allowed_tuples: Sequence[Sequence[int]]) -> bool:
    """Check whether a finite discrete relation `R` is closed under coordinatewise `max` (`ENS8`, strict uniform arity)."""
    rows = list(allowed_tuples)
    if not rows:
        return True
    arity: int | None = None
    rel_set: set[tuple[int, ...]] = set()
    for r_idx, row in enumerate(rows):
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise ValueError(f"is_max_polymorphism: row {r_idx} must be a sequence of ints")
        norm_row: list[int] = []
        for c_idx, v in enumerate(row):
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
                raise ValueError(f"is_max_polymorphism: entry ({r_idx},{c_idx}) must be strict int, got {type(v).__name__}({v!r})")
            norm_row.append(int(v))
        if arity is None:
            arity = len(norm_row)
        elif len(norm_row) != arity:
            raise ValueError(f"is_max_polymorphism: ragged tuple at row {r_idx} (len {len(norm_row)} != {arity})")
        rel_set.add(tuple(norm_row))
    for t1 in rel_set:
        for t2 in rel_set:
            joined = tuple(max(a, b) for a, b in zip(t1, t2, strict=True))
            if joined not in rel_set:
                return False
    return True


def check_and_solve_finite_csp_datasheet(
    num_vars: int,
    domain_values: Sequence[int],
    constraints: Sequence[tuple[tuple[int, ...], Sequence[Sequence[int]]]],
) -> dict[str, Any]:
    """Verify binary-`max` join polymorphism and solve for the unique greatest global datasheet section (`ENS8`).

    Also detects pairwise-2-consistent mirages (such as the Tetrahedron `1-in-3` Mirage where every
    pair of variables is locally consistent yet `CSPGlobalSections == empty`).
    """
    dom = sorted(set(int(v) for v in domain_values))
    _require(num_vars > 0 and len(dom) > 0, "CSP datasheet requires positive variables and non-empty domain")

    norm_constraints: list[tuple[tuple[int, ...], set[tuple[int, ...]]]] = []
    all_max_closed = True
    violating_constraint_idx: int | None = None
    for idx, (scope, allowed) in enumerate(constraints):
        sc = tuple(int(v) for v in scope)
        rel = {tuple(int(x) for x in tup) for tup in allowed}
        if not is_max_polymorphism(tuple(rel)):
            all_max_closed = False
            if violating_constraint_idx is None:
                violating_constraint_idx = idx
        norm_constraints.append((sc, rel))

    # Pairwise 2-consistency diagnostic across shared-variable pairs
    pairwise_2consistent = True
    for i in range(len(norm_constraints)):
        sc_i, rel_i = norm_constraints[i]
        for j in range(i + 1, len(norm_constraints)):
            sc_j, rel_j = norm_constraints[j]
            shared = sorted(set(sc_i) & set(sc_j))
            if not shared:
                continue
            pos_i = [sc_i.index(v) for v in shared]
            pos_j = [sc_j.index(v) for v in shared]
            proj_i = {tuple(t[p] for p in pos_i) for t in rel_i}
            proj_j = {tuple(t[p] for p in pos_j) for t in rel_j}
            if proj_i != proj_j or len(proj_i) == 0:
                pairwise_2consistent = False
                break

    global_sections: list[tuple[int, ...]] = []
    for assign in itertools.product(dom, repeat=num_vars):
        ok = True
        for sc, rel in norm_constraints:
            proj = tuple(assign[v] for v in sc)
            if proj not in rel:
                ok = False
                break
        if ok:
            global_sections.append(assign)

    if not global_sections:
        status = "NON_POLYMORPHIC_EMPTY_SECTION" if not all_max_closed else "EMPTY_GLOBAL_SECTION"
        return {
            "status": status,
            "all_max_polymorphic": all_max_closed,
            "violating_constraint_idx": violating_constraint_idx,
            "pairwise_2consistent": pairwise_2consistent,
            "is_pairwise_mirage": bool(pairwise_2consistent),
            "num_global_sections": 0,
            "greatest_section": None,
        }

    greatest = tuple(max(sec[v] for sec in global_sections) for v in range(num_vars))
    greatest_in_sections = greatest in global_sections
    if all_max_closed:
        _require(greatest_in_sections, "ENS8 invariant violated: max-polymorphic sections must contain componentwise sup")

    return {
        "status": "GREATEST_SECTION_FOUND" if greatest_in_sections else "FEASIBLE_WITHOUT_UNIQUE_GREATEST",
        "all_max_polymorphic": all_max_closed,
        "violating_constraint_idx": violating_constraint_idx,
        "pairwise_2consistent": pairwise_2consistent,
        "is_pairwise_mirage": False,
        "num_global_sections": len(global_sections),
        "greatest_section": greatest if greatest_in_sections else None,
        "sample_section": global_sections[0],
    }


def solve_b32_monotone_port_synthesis(
    lo_floats: Sequence[float],
    hi_floats: Sequence[float],
    constraints: Sequence[tuple[int, Callable[[Sequence[Fraction]], Fraction], bool]],
    *,
    max_rounds: int = 100000,
) -> dict[str, Any]:
    """Chaotic worklist `Binary32.FiniteWord` rank clearing for `n`-ary monotone datasheet ports (`ENS8`).

    Each constraint `(dst, cap_fn, strict)` enforces:
      - `b32_val(r[dst]) <= project_b32(cap_fn(b32_val(r)))` if `strict == False`
      - `b32_val(r[dst]) < cap_fn(b32_val(r))` if `strict == True`
    """
    n = len(lo_floats)
    _require(n > 0 and len(hi_floats) == n, "lo_floats and hi_floats must have matching positive length")
    lo_ranks = [b32_floor_rank(Fraction(project_b32_scalar(v))) for v in lo_floats]
    hi_ranks = [b32_floor_rank(Fraction(project_b32_scalar(v))) for v in hi_floats]
    for idx in range(n):
        if lo_ranks[idx] > hi_ranks[idx]:
            return {
                "status": "B32_INVERTED_BOX",
                "failed_coord": idx,
                "trace": (),
            }

    ranks = list(hi_ranks)
    trace: list[tuple[int, int, int]] = []
    for _round in range(max_rounds):
        changed = False
        vals = [b32_val(r) for r in ranks]
        for c_idx, (dst, cap_fn, strict) in enumerate(constraints):
            bound_val = Fraction(cap_fn(vals))
            if strict:
                cap_rank = b32_floor_rank(bound_val)
                if b32_val(cap_rank) >= bound_val:
                    cap_rank -= 1
            else:
                # Project through Binary32 RNE when inside finite float range
                cap_rank = b32_floor_rank(bound_val)
            if cap_rank < ranks[dst]:
                old_r = ranks[dst]
                ranks[dst] = cap_rank
                vals[dst] = b32_val(cap_rank)
                trace.append((c_idx, dst, cap_rank))
                changed = True
                if cap_rank < lo_ranks[dst]:
                    return {
                        "status": "B32_RANK_CYCLE_INFEASIBLE",
                        "failed_coord": dst,
                        "failed_rank": cap_rank,
                        "lo_rank": lo_ranks[dst],
                        "old_rank": old_r,
                        "trace": tuple(trace),
                    }
        if not changed:
            materialized = np.array([float(b32_val(r)) for r in ranks], dtype=np.float32)
            return {
                "status": "GREATEST",
                "greatest_ranks": tuple(ranks),
                "greatest_b32": materialized,
                "num_updates": len(trace),
                "trace": tuple(trace),
            }
    return {"status": "BUDGET_EXCEEDED", "num_updates": len(trace)}


# =============================================================================
# Stage 1B: Polyhedral / Chamberwise-Affine Compiler (`ENS1-ENS3`)
# =============================================================================


@dataclass(frozen=True)
class CompiledChamberwiseNet:
    """Constructed 1-layer ReLU (`ENS1`) or `delta`-slab clipped-ramp ReGLU (`ENS3`) network."""

    architecture: str  # "relu1Layer" | "chamberRampReGLU"
    W_hyp: np.ndarray  # (m, d)
    b_hyp: np.ndarray  # (m,)
    c_base: float
    u_base: np.ndarray  # (d,)
    a_relu: np.ndarray | None  # (m,) for relu1Layer
    realized_chambers: tuple[tuple[bool, ...], ...]
    chamber_laws: dict[tuple[bool, ...], tuple[float, np.ndarray]]
    slab_delta: float
    cocycle_max_residual: float

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(x, dtype=np.float64))
        single = np.asarray(x).ndim == 1
        pre = pts @ self.W_hyp.T + self.b_hyp[None, :]
        if self.architecture == "relu1Layer":
            _require(self.a_relu is not None, "relu1Layer requires a_relu weights")
            out = self.c_base + pts @ self.u_base + np.maximum(pre, 0.0) @ self.a_relu
        else:
            delta = self.slab_delta
            out = np.zeros(pts.shape[0], dtype=np.float64)
            for sig in self.realized_chambers:
                c_s, u_s = self.chamber_laws[sig]
                gate = np.ones(pts.shape[0], dtype=np.float64)
                for idx, bit in enumerate(sig):
                    z = pre[:, idx] if bit else -pre[:, idx]
                    ramp = (np.maximum(z + delta, 0.0) - np.maximum(z - delta, 0.0)) / (2.0 * delta)
                    gate = gate * ramp
                out = out + gate * (c_s + pts @ u_s)
        return float(out[0]) if single else out


def compile_chamberwise_affine_datasheet(
    W_hyp: np.ndarray,
    b_hyp: np.ndarray,
    chamber_laws: Mapping[Sequence[bool], tuple[float, Sequence[float]]],
    *,
    slab_delta: float = 0.0625,
    allow_ramp_upgrade: bool = True,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Compile a `ChamberwiseAffineSubmodule` datasheet into 1-layer ReLU (`ENS1`) or ReGLU patch (`ENS3`)."""
    W = np.asarray(W_hyp, dtype=np.float64)
    b = np.asarray(b_hyp, dtype=np.float64).ravel()
    m, d = W.shape
    _require(b.shape == (m,) and slab_delta > 0.0, "Invalid hyperplane shapes or non-positive slab_delta")

    laws: dict[tuple[bool, ...], tuple[float, np.ndarray]] = {}
    for sig_raw, (c_val, u_val) in chamber_laws.items():
        sig = tuple(bool(v) for v in sig_raw)
        _require(len(sig) == m, f"Chamber signature length {len(sig)} != {m}")
        u_vec = np.asarray(u_val, dtype=np.float64).ravel()
        _require(u_vec.shape == (d,), f"Slope vector shape {u_vec.shape} != ({d},)")
        laws[sig] = (float(c_val), u_vec)
    _require(len(laws) > 0, "At least one realized chamber required")

    chambers = tuple(sorted(laws.keys()))
    a_est = np.zeros(m, dtype=np.float64)
    a_seen = np.zeros(m, dtype=bool)
    max_cocycle_err = 0.0
    cocycle_witness: dict[str, Any] | None = None

    # Test ENS1 rank-1 wall-jump cocycle across all realized single-bit flips
    for sig in chambers:
        for i in range(m):
            if not sig[i]:
                sig_pos = sig[:i] + (True,) + sig[i + 1 :]
                if sig_pos in laws:
                    c_neg, u_neg = laws[sig]
                    c_pos, u_pos = laws[sig_pos]
                    du = u_pos - u_neg
                    dc = c_pos - c_neg
                    w_i = W[i]
                    wnorm_sq = float(np.dot(w_i, w_i))
                    _require(wnorm_sq > 0.0, f"Zero hyperplane normal at index {i}")
                    ai_cand = float(np.dot(du, w_i) / wnorm_sq)
                    slope_err = float(np.linalg.norm(du - ai_cand * w_i))
                    bias_err = abs(dc - ai_cand * float(b[i]))
                    pair_err = max(slope_err, bias_err)
                    if a_seen[i]:
                        const_err = abs(ai_cand - float(a_est[i])) * math.sqrt(wnorm_sq + float(b[i]) ** 2)
                        pair_err = max(pair_err, const_err)
                    else:
                        a_est[i] = ai_cand
                        a_seen[i] = True
                    if pair_err > max_cocycle_err:
                        max_cocycle_err = pair_err
                        if pair_err > tol:
                            cocycle_witness = {
                                "hyperplane_idx": i,
                                "chamber_neg": sig,
                                "chamber_pos": sig_pos,
                                "slope_jump": du.tolist(),
                                "bias_jump": dc,
                                "residual": pair_err,
                            }

    # Global consistency check from base chamber `chambers[0]`
    sig0 = chambers[0]
    c0_raw, u0_raw = laws[sig0]
    u_base = u0_raw - sum(a_est[i] * W[i] for i in range(m) if sig0[i])
    c_base = c0_raw - sum(float(a_est[i] * b[i]) for i in range(m) if sig0[i])
    for sig in chambers:
        c_pred = c_base + sum(float(a_est[i] * b[i]) for i in range(m) if sig[i])
        u_pred = u_base + sum(a_est[i] * W[i] for i in range(m) if sig[i])
        c_true, u_true = laws[sig]
        fit_err = max(abs(c_pred - c_true), float(np.linalg.norm(u_pred - u_true)))
        if fit_err > max_cocycle_err:
            max_cocycle_err = fit_err
            if fit_err > tol and cocycle_witness is None:
                cocycle_witness = {"chamber": sig, "fit_residual": fit_err}

    if max_cocycle_err <= tol:
        net = CompiledChamberwiseNet(
            architecture="relu1Layer",
            W_hyp=W,
            b_hyp=b,
            c_base=float(c_base),
            u_base=u_base,
            a_relu=a_est,
            realized_chambers=chambers,
            chamber_laws=laws,
            slab_delta=slab_delta,
            cocycle_max_residual=max_cocycle_err,
        )
        return {"status": "COMPILED_RELU1LAYER", "net": net, "cocycle_max_residual": max_cocycle_err}

    if not allow_ramp_upgrade:
        return {
            "status": "NON_RANK1_WALL_JUMP_COCYCLE",
            "cocycle_max_residual": max_cocycle_err,
            "witness": cocycle_witness,
        }

    net = CompiledChamberwiseNet(
        architecture="chamberRampReGLU",
        W_hyp=W,
        b_hyp=b,
        c_base=0.0,
        u_base=np.zeros(d, dtype=np.float64),
        a_relu=None,
        realized_chambers=chambers,
        chamber_laws=laws,
        slab_delta=slab_delta,
        cocycle_max_residual=max_cocycle_err,
    )
    return {
        "status": "COMPILED_CHAMBER_RAMP_REGLU",
        "net": net,
        "cocycle_max_residual": max_cocycle_err,
        "upgraded_from_obstruction": cocycle_witness,
    }


# =============================================================================
# Stage 1C: Spectral Antipodal-Paired GLU & Pre-Norm Quadratic Compiler (`ENS4`)
# =============================================================================


def _unit_sum_gate(z: np.ndarray, gate_kind: str) -> np.ndarray:
    if gate_kind == "swiglu":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
    if gate_kind == "reglu":
        return np.where(z > 0.0, 1.0, np.where(z < 0.0, 0.0, 0.5))
    if gate_kind == "geglu":
        return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
    raise ValueError(f"Unsupported unit-sum gate kind: {gate_kind!r}")


@dataclass(frozen=True)
class CompiledSpectralGLUNet:
    """Constructed `2k`-neuron AM-GM balanced antipodal-paired GLU (+ optional Pre-Norm) block (`ENS4`)."""

    gate_kind: str
    W_g: np.ndarray  # (m, d_in)
    W_u: np.ndarray  # (m, d_in)
    W_d: np.ndarray  # (d_out, m)
    bias_out: np.ndarray  # (d_out,)
    prenorm_eps: float | None
    antipodal_paired: bool

    def forward(self, x: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(x, dtype=np.float64))
        single = np.asarray(x).ndim == 1
        if self.prenorm_eps is not None:
            d_in = float(pts.shape[1])
            rms = np.sqrt(self.prenorm_eps + np.sum(pts * pts, axis=1, keepdims=True) / d_in)
            z_in = pts / rms
        else:
            z_in = pts
        g_pre = z_in @ self.W_g.T
        u_pre = z_in @ self.W_u.T
        act = g_pre * _unit_sum_gate(g_pre, self.gate_kind) * u_pre
        out = act @ self.W_d.T + self.bias_out[None, :]
        return out[0] if single else out


def compile_quadratic_glu_datasheet(
    quadratic_forms: Sequence[np.ndarray],
    *,
    biases: Sequence[float] | None = None,
    gate_kind: str = "swiglu",
    prenorm_eps: float | None = None,
    antipodal_paired: bool = True,
    require_zero_odd_drift: bool = True,
    eig_tol: float = 1e-11,
) -> dict[str, Any]:
    """Synthesize minimal AM-GM balanced antipodal-paired GLU weights for quadratic/Pre-Norm RDTs (`ENS4`)."""
    num_out = len(quadratic_forms)
    _require(num_out > 0, "At least one quadratic readout form required")
    H_list = [0.5 * (np.asarray(H, dtype=np.float64) + np.asarray(H, dtype=np.float64).T) for H in quadratic_forms]
    d_in = H_list[0].shape[0]
    for H in H_list:
        _require(H.shape == (d_in, d_in), f"Quadratic form shape mismatch: {H.shape}")
    b_out = np.zeros(num_out, dtype=np.float64) if biases is None else np.asarray(biases, dtype=np.float64).ravel()
    _require(b_out.shape == (num_out,), "Output bias length mismatch")

    if not antipodal_paired and require_zero_odd_drift:
        # Exhibit nonzero odd-part drift on first nonzero eigenvector
        eigvals0, eigvecs0 = np.linalg.eigh(H_list[0])
        nz = np.where(np.abs(eigvals0) > eig_tol)[0]
        probe = 3.0 * eigvecs0[:, int(nz[0])] if nz.size > 0 else np.ones(d_in, dtype=np.float64)
        g_val = float(np.dot(eigvecs0[:, int(nz[0])], probe)) if nz.size > 0 else 1.0
        odd_leak = abs(g_val * g_val * float(2.0 * _unit_sum_gate(np.array([g_val]), gate_kind)[0] - 1.0))
        return {
            "status": "UNPAIRED_ODD_PART_DRIFT_REFUSED",
            "probe_x": probe,
            "odd_part_magnitude": odd_leak,
        }

    wg_rows: list[np.ndarray] = []
    wu_rows: list[np.ndarray] = []
    wd_cols: list[np.ndarray] = []

    for out_idx, H in enumerate(H_list):
        eigvals, eigvecs = np.linalg.eigh(H)
        e_out = np.zeros(num_out, dtype=np.float64)
        e_out[out_idx] = 1.0
        for r_idx in range(d_in):
            lam = float(eigvals[r_idx])
            if abs(lam) <= eig_tol:
                continue
            q_r = eigvecs[:, r_idx]
            alpha = math.sqrt(abs(lam))
            sgn = 1.0 if lam > 0.0 else -1.0
            if antipodal_paired:
                # ENS4 balanced antipodal pair: (q_r, sgn*sqrt|lam|*q_r, sqrt|lam|*e_out) + (-q_r, -sgn*sqrt|lam|*q_r, sqrt|lam|*e_out)
                wg_rows.append(q_r)
                wu_rows.append((sgn * alpha) * q_r)
                wd_cols.append(alpha * e_out)

                wg_rows.append(-q_r)
                wu_rows.append((-sgn * alpha) * q_r)
                wd_cols.append(alpha * e_out)
            else:
                wg_rows.append(q_r)
                wu_rows.append((2.0 * sgn * alpha) * q_r)
                wd_cols.append(alpha * e_out)

    if not wg_rows:
        W_g = np.zeros((1, d_in), dtype=np.float64)
        W_u = np.zeros((1, d_in), dtype=np.float64)
        W_d = np.zeros((num_out, 1), dtype=np.float64)
    else:
        W_g = np.stack(wg_rows, axis=0)
        W_u = np.stack(wu_rows, axis=0)
        W_d = np.stack(wd_cols, axis=1)

    net = CompiledSpectralGLUNet(
        gate_kind=gate_kind,
        W_g=W_g,
        W_u=W_u,
        W_d=W_d,
        bias_out=b_out,
        prenorm_eps=prenorm_eps,
        antipodal_paired=antipodal_paired,
    )
    return {
        "status": "COMPILED_SPECTRAL_ANTIPODAL_GLU",
        "net": net,
        "num_neurons": int(W_g.shape[0]),
    }


# =============================================================================
# Stage 2 & 3: Optimal-Fiber `kappa = 1` Binary32 Materialization & Cold Readback (`ENS5-ENS7`, `ENS12`)
# =============================================================================


@dataclass(frozen=True)
class MaterializedBinary32LinearClassifier:
    """Optimal-fiber Hahn-Jordan `kappa = 1` split `Binary32` classifier (`ENS5-ENS7`)."""

    W_pos_b32: np.ndarray  # (C, d) float32 >= 0
    W_neg_b32: np.ndarray  # (C, d) float32 >= 0
    bias_pos_b32: np.ndarray  # (C,) float32 >= 0
    bias_neg_b32: np.ndarray  # (C,) float32 >= 0
    max_weight_quant_err: float
    error_envelope_fp32: float
    error_envelope_bf16: float

    def evaluate_rounded(self, x: np.ndarray, *, order: str = "pairwise", fmt: str = "fp32") -> np.ndarray:
        """Evaluate class scores via two `kappa = 1` non-negative trees (`v_pos - v_neg`)."""
        proj = project_b32_scalar if fmt == "fp32" else project_bf16_scalar
        x_proj = [proj(float(v)) for v in np.asarray(x, dtype=np.float64).ravel()]
        num_classes, dim = self.W_pos_b32.shape
        _require(len(x_proj) == dim, "Input dimension mismatch")
        scores = np.zeros(num_classes, dtype=np.float64)
        for c_idx in range(num_classes):
            pos_leaves: list[float] = [proj(float(self.bias_pos_b32[c_idx]))]
            neg_leaves: list[float] = [proj(float(self.bias_neg_b32[c_idx]))]
            for j in range(dim):
                wp = proj(float(self.W_pos_b32[c_idx, j]))
                wn = proj(float(self.W_neg_b32[c_idx, j]))
                xj = x_proj[j]
                prod_p = proj(wp * xj)
                prod_n = proj(wn * xj)
                # Route each signed product leaf to its exact non-negative branch (`ENS5-ENS6`)!
                if prod_p >= 0.0:
                    pos_leaves.append(prod_p)
                else:
                    neg_leaves.append(-prod_p)
                if prod_n >= 0.0:
                    neg_leaves.append(prod_n)
                else:
                    pos_leaves.append(-prod_n)
            v_pos = rounded_tree_sum(pos_leaves, order=order, fmt=fmt)
            v_neg = rounded_tree_sum(neg_leaves, order=order, fmt=fmt)
            scores[c_idx] = proj(v_pos - v_neg)
        return scores


def materialize_optimal_b32_classifier(
    W_ideal: np.ndarray,
    bias_ideal: np.ndarray | None = None,
    *,
    box_bound_B: float = 1.0,
    cover_centers: np.ndarray | None = None,
    cover_radii: np.ndarray | None = None,
    cover_labels: Sequence[int] | None = None,
    positive_scale: float = 1.0,
) -> dict[str, Any]:
    """Materialize an `RDTEquiv`-scaled, Hahn-Jordan `kappa = 1` `Binary32` classifier (`ENS5-ENS7`, `ENS12`)."""
    _require(positive_scale > 0.0 and box_bound_B >= 0.0, "positive_scale > 0 and box_bound_B >= 0 required")
    W_scaled = positive_scale * np.asarray(W_ideal, dtype=np.float64)
    num_classes, dim = W_scaled.shape
    b_scaled = (
        np.zeros(num_classes, dtype=np.float64)
        if bias_ideal is None
        else positive_scale * np.asarray(bias_ideal, dtype=np.float64).ravel()
    )
    _require(b_scaled.shape == (num_classes,) and num_classes >= 2, "Need >= 2 classes and matching bias")

    W_pos = np.maximum(W_scaled, 0.0)
    W_neg = np.maximum(-W_scaled, 0.0)
    b_pos = np.maximum(b_scaled, 0.0)
    b_neg = np.maximum(-b_scaled, 0.0)

    W_pos_f32 = W_pos.astype(np.float32)
    W_neg_f32 = W_neg.astype(np.float32)
    b_pos_f32 = b_pos.astype(np.float32)
    b_neg_f32 = b_neg.astype(np.float32)

    W_eff_f32 = W_pos_f32.astype(np.float64) - W_neg_f32.astype(np.float64)
    b_eff_f32 = b_pos_f32.astype(np.float64) - b_neg_f32.astype(np.float64)

    delta_q = float(
        max(
            np.max(np.abs(W_eff_f32 - W_scaled)),
            np.max(np.abs(b_eff_f32 - b_scaled)),
        )
    )
    tree_depth = max(1, math.ceil(math.log2(dim + 2)) + 1)
    gam_fp32 = higham_gamma(tree_depth, U_FP32)
    gam_bf16 = higham_gamma(tree_depth, U_BF16)

    max_l1 = float(np.max(np.sum(np.abs(W_scaled) + delta_q, axis=1) + np.abs(b_scaled) + delta_q))
    eff_B = max(1.0, float(box_bound_B))
    env_fp32 = float((dim + 1) * eff_B * delta_q + (gam_fp32 + U_FP32) * eff_B * max_l1)
    env_bf16 = float((dim + 1) * eff_B * delta_q + (gam_bf16 + U_BF16) * eff_B * max_l1)

    clf = MaterializedBinary32LinearClassifier(
        W_pos_b32=W_pos_f32,
        W_neg_b32=W_neg_f32,
        bias_pos_b32=b_pos_f32,
        bias_neg_b32=b_neg_f32,
        max_weight_quant_err=delta_q,
        error_envelope_fp32=env_fp32,
        error_envelope_bf16=env_bf16,
    )

    # Verify `kappa == 1.0` on both branches
    pos_kappas = [fan_kappa(W_pos_f32[c]) for c in range(num_classes) if float(np.sum(W_pos_f32[c])) > 0.0]
    neg_kappas = [fan_kappa(W_neg_f32[c]) for c in range(num_classes) if float(np.sum(W_neg_f32[c])) > 0.0]
    max_branch_kappa_err = max([abs(k - 1.0) for k in pos_kappas + neg_kappas], default=0.0)

    if cover_centers is None:
        return {
            "status": "MATERIALIZED_UNCOVERED",
            "classifier": clf,
            "max_branch_kappa_err": max_branch_kappa_err,
            "error_envelope_fp32": env_fp32,
        }

    centers = np.atleast_2d(np.asarray(cover_centers, dtype=np.float64))
    radii = np.asarray(cover_radii, dtype=np.float64).ravel()
    labels = tuple(int(y) for y in (cover_labels or ()))
    n_balls = centers.shape[0]
    _require(radii.shape == (n_balls,) and len(labels) == n_balls, "Cover center/radius/label length mismatch")

    L_s = float(np.max(np.linalg.norm(W_scaled, axis=1)))
    slacks: list[float] = []
    for i in range(n_balls):
        scores_i = W_scaled @ centers[i] + b_scaled
        y_i = labels[i]
        rivals = [scores_i[c] for c in range(num_classes) if c != y_i]
        margin_i = float(scores_i[y_i] - max(rivals))
        slacks.append(margin_i - 2.0 * L_s * float(radii[i]))
    eta_star = min(slacks)

    if 2.0 * env_fp32 >= eta_star:
        return {
            "status": "INSUFFICIENT_B32_MARGIN_ENVELOPE",
            "eta_star": eta_star,
            "required_two_eps_fp32": 2.0 * env_fp32,
            "classifier": clf,
        }

    # Closed-loop cold readback (`ENS12`): compute Cech nerve & Eckmann-Hodge Betti spectrum
    lo_boxes = centers - radii[:, None] / math.sqrt(max(1, dim))
    hi_boxes = centers + radii[:, None] / math.sqrt(max(1, dim))
    spec_winners = [int(np.argmax(W_scaled @ centers[i] + b_scaled)) for i in range(n_balls)]
    net_winners_lr = [int(np.argmax(clf.evaluate_rounded(centers[i], order="left_to_right"))) for i in range(n_balls)]
    net_winners_rl = [int(np.argmax(clf.evaluate_rounded(centers[i], order="right_to_left"))) for i in range(n_balls)]
    net_winners_pw = [int(np.argmax(clf.evaluate_rounded(centers[i], order="pairwise"))) for i in range(n_balls)]
    _require(
        spec_winners == list(labels) == net_winners_lr == net_winners_rl == net_winners_pw,
        "ENS7/ENS12 winner mismatch across tree reduction orders",
    )

    betti_by_label_spec: dict[int, tuple[int, ...]] = {}
    betti_by_label_net: dict[int, tuple[int, ...]] = {}
    for y_cls in sorted(set(labels)):
        idx_spec = [i for i, y in enumerate(spec_winners) if y == y_cls]
        idx_net = [i for i, y in enumerate(net_winners_pw) if y == y_cls]
        nerve_spec = cech_nerve_from_boxes(lo_boxes[idx_spec], hi_boxes[idx_spec], max_degree=2)
        nerve_net = cech_nerve_from_boxes(lo_boxes[idx_net], hi_boxes[idx_net], max_degree=2)
        betti_by_label_spec[y_cls] = certify_cech_nerve_homology(nerve_spec, max_degree=2).betti_numbers
        betti_by_label_net[y_cls] = certify_cech_nerve_homology(nerve_net, max_degree=2).betti_numbers

    # Issue and validate a `recovered-component-datasheet/v1` entry
    w_bytes = W_pos_f32.tobytes() + W_neg_f32.tobytes() + b_pos_f32.tobytes() + b_neg_f32.tobytes()
    w_sha = hashlib.sha256(w_bytes).hexdigest()
    eta_q = Fraction(eta_star)
    two_eps_q = Fraction(2.0 * env_fp32)
    kappa_err_q = Fraction(max_branch_kappa_err)
    betti_diff_q = Fraction(int(betti_by_label_spec != betti_by_label_net))
    live_verdict = decide(
        kind="native-class-enclosure",
        theorem="AlgebraicInference.Foundations.LocalBallTubePipeline.b32_quantized_tree_cover_strictWinner",
        emitted={
            "eta_star": eta_q,
            "two_eps_fp32": two_eps_q,
            "margin_slack": eta_q - two_eps_q,
            "branch_kappa_err": kappa_err_q,
            "betti_mismatch": betti_diff_q,
        },
        claims=(
            ("positive cover stability radius eta_star", "eta_star", ">", 0),
            ("coupled fp32 quantization + tree envelope clears eta_star / 2", "margin_slack", ">", 0),
            ("Hahn-Jordan branch kappa deviation from 1", "branch_kappa_err", "<=", Fraction(1, 10**12)),
            ("closed-loop Betti mismatch count", "betti_mismatch", "==", 0),
        ),
    )
    cert_verdict = DS.ref_verdict("c-b32-warranty", live_verdict, establishes="sufficient", role="admission-and-rdt")
    cert_bind = DS.ref_record("c-weights", "in-memory://optimal-b32-classifier", w_sha, role="synthesized-weights")
    sheet = DS.entry(
        name="synthesized-b32-rdt-classifier",
        kind="constructed-rdt-classifier",
        grain="functional",
        partition=f"{num_classes}-class-certified-cover",
        subject={"classes": num_classes, "dim": dim, "weights_sha256": w_sha},
        source={"domain": f"{n_balls}-ball certified cover within [-{box_bound_B}, {box_bound_B}]^{dim}", "semantics": "IEEE-754 binary32"},
        admission={
            "grade": "sufficient",
            "statement": "Input x lies in the union of the certified Lipschitz margin balls.",
            "certificates": ["c-b32-warranty", "c-weights"],
            "refusal_meaning": "Outside cover or 2 * eps_fp32 >= eta_star leaves boundary uncertified.",
        },
        observable_state=[
            {
                "consumer_class": "argmax-winner",
                "consumer_kind": "choice",
                "required_state": "strict-winner-index",
                "grade": "sufficient",
                "certificates": ["c-b32-warranty"],
            }
        ],
        update_law={"kind": "static", "statement": "Two-branch kappa=1 Hahn-Jordan binary32 dot-product evaluation."},
        future_contract={"statement": "Stateless exact winner & Cech-nerve Betti preservation across all fp32 tree orders.", "scope": "single-step"},
        certificates=[cert_verdict, cert_bind],
        arithmetic={"semantics": "binary32-rne-any-tree-order"},
        nonclaims=[
            "Does not claim exact winner preservation on boundary points outside the certified margin-ball cover.",
            "Does not cover IEEE-754 overflow outside finite binary32 range.",
        ],
        provenance={"producer": "exact_rdt_compiler", "owner": "algebraic_inference.compilers.exact_rdt_compiler", "date": "2026-12-03"},
    )
    sheet_verdict = DS.validate(sheet)
    _require(sheet_verdict.holds, f"Compiled datasheet failed validation: {sheet_verdict.notes}")

    return {
        "status": "CERTIFIED_B32_RDT_NET",
        "classifier": clf,
        "eta_star": eta_star,
        "error_envelope_fp32": env_fp32,
        "error_envelope_bf16": env_bf16,
        "max_branch_kappa_err": max_branch_kappa_err,
        "betti_by_label_spec": betti_by_label_spec,
        "betti_by_label_net": betti_by_label_net,
        "datasheet": sheet,
        "datasheet_verdict": sheet_verdict,
    }
