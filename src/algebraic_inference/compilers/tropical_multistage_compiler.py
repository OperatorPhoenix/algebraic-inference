"""Zero-Slab (`delta = 0`) Tropical `ReLU` Compiler & Multi-Stage `Binary32` Datasheet Composer
(`algebraic_inference.compilers.tropical_multistage_compiler`).

Pure Python stdlib + `fractions.Fraction` + `numpy` (DLL-free, zero PyTorch/organism imports,
`-B -O`-safe with zero bare `assert`s).

Operationalizes:
  1. `AtlasTheory.RDT.TropicalMaxMinZeroSlabCompiler` (`ENS13-ENS16`):
     - Verifies wall-continuity across shared hyperplane interfaces (`ENS16` refuses discontinuous
       step jumps with `WALL_CONTINUITY_VIOLATED`), discovers Ovchinnikov supporting-selector
       sets `T_c` (`ENS15`), and compiles `max_{c} min_{j in T_c} l_j(x)` into a **genuine
       multi-layer zero-skip `ReLU` MLP** (`h_{t+1} = ReLU(W_t h_t + b_t)`, `y = w_out . h_D + b_out`)
       via balanced binary `reluMin2` / `reluMax2` / `reluId` trees (`ENS13-ENS14`) achieving
       **`0.0` error on every hyperplane wall, crease, and vertex (`delta = 0`)** and `1.0x`
       depth-independent `l_infty` leaf-quantization stability.
  2. `AtlasTheory.Numerics.MultiStageDatasheetBinary32Composition` (`ENS17-ENS20`):
     - Propagates input `BallCover` balls through `K` heterogeneous compiled stages via the
       local ball-tube recurrence `c_{k+1} = g_k(c_k)`, `R_{k+1} = L_k R_k + eta_k` (`ENS17`),
       applies `Pre-RMSNorm` stagewise radius saturation `R_sat = sqrt(d_k) * Gamma_k` (`ENS18`)
       to eliminate quadratic `SwiGLU` pruning blowup, materializes a `kappa = 1` Hahn-Jordan
       `Binary32` readout (`ENS5-ENS7`), and certifies end-to-end strict-winner preservation across
       every ball (`ENS19`) while catching suffix-amplified margin violations (`ENS20`).

Declared Blind Class & Scope Boundaries:
  - Zero-slab tropical `ReLU` compilation (`ENS15`) requires continuous piecewise-affine specs
    admitting Ovchinnikov supporting selectors `T_c` (`f(x) <= l_j(x)` on `Omega_c` and global
    separation `exists j in T_c, l_j(x) <= f(x)`); discontinuous specs must fall back to `ENS3`
    (`delta > 0` clipped-ramp `ReGLU`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Sequence

import numpy as np

from .. import _datasheet_shim as DS
from verification_kernel.certificates.core import decide
from .exact_rdt_compiler import (
    U_FP32,
    higham_gamma,
    materialize_optimal_b32_classifier,
    project_b32_array,
    project_b32_scalar,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"[tropical_multistage_compiler] {message}")


# =============================================================================
# Part A: Zero-Slab (`delta = 0`) Tropical `Max-Min` Pure-`ReLU` Compiler (`ENS13-ENS16`)
# =============================================================================


@dataclass(frozen=True)
class CompiledZeroSlabReLUNet:
    """Standard zero-skip multi-layer `ReLU` MLP compiled from a balanced `LatticeTree` (`ENS13-ENS15`)."""

    hidden_layers: tuple[tuple[np.ndarray, np.ndarray], ...]  # ((W_t, b_t), ...)
    w_out: np.ndarray  # (m_last,)
    b_out: float
    tree_depth: int
    leaf_quant_linf_bound_b32: float

    def forward_f64(self, x: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(x, dtype=np.float64))
        single = np.asarray(x).ndim == 1
        h = pts
        for W, b in self.hidden_layers:
            h = np.maximum(h @ W.T + b[None, :], 0.0)
        out = h @ self.w_out + float(self.b_out)
        return float(out[0]) if single else out

    def forward_b32(self, x: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(x, dtype=np.float32))
        single = np.asarray(x).ndim == 1
        h = pts
        for W, b in self.hidden_layers:
            W32 = np.asarray(W, dtype=np.float32)
            b32 = np.asarray(b, dtype=np.float32)
            h = np.maximum(h @ W32.T + b32[None, :], np.float32(0.0))
        w32 = np.asarray(self.w_out, dtype=np.float32)
        b_out32 = np.float32(self.b_out)
        out = (h @ w32 + b_out32).astype(np.float64)
        return float(out[0]) if single else out


def _compile_balanced_group_stage(
    op: str,
    expr_rows: list[tuple[np.ndarray, float]],
    prev_dim: int,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], tuple[np.ndarray, float], int]:
    """Compile a balanced binary tree of `min` or `max` over `expr_rows` into zero-skip `ReLU` layers (`ENS13-ENS14`).

    Each `expr` in `expr_rows` is `(u, c)` representing `u . h_prev + c`.
    """
    _require(op in ("min", "max"), f"Unsupported lattice op {op!r}")
    _require(len(expr_rows) >= 1, "Need at least one expression in lattice group")
    layers: list[tuple[np.ndarray, np.ndarray]] = []
    cur_exprs = list(expr_rows)
    cur_dim = int(prev_dim)
    depth = 0

    while len(cur_exprs) > 1:
        W_rows: list[np.ndarray] = []
        b_rows: list[float] = []
        next_exprs: list[tuple[np.ndarray, float]] = []
        idx = 0
        # Total neuron count in this layer: 3 per binary pair + 2 per odd singleton (`reluId`)
        n_pairs = len(cur_exprs) // 2
        has_odd = (len(cur_exprs) % 2) == 1
        layer_width = 3 * n_pairs + (2 if has_odd else 0)
        offset = 0

        while idx + 1 < len(cur_exprs):
            u_a, c_a = cur_exprs[idx]
            u_b, c_b = cur_exprs[idx + 1]
            # Neuron 0: +a, Neuron 1: -a (`reluId(a) = relu(+a) - relu(-a)`)
            W_rows.append(u_a.copy())
            b_rows.append(float(c_a))
            W_rows.append(-u_a.copy())
            b_rows.append(float(-c_a))
            u_next = np.zeros(layer_width, dtype=np.float64)
            u_next[offset] = 1.0
            u_next[offset + 1] = -1.0
            if op == "min":
                # `reluMin2(a, b) = reluId(a) - max(a - b, 0)` (`ENS13a`)
                W_rows.append(u_a - u_b)
                b_rows.append(float(c_a - c_b))
                u_next[offset + 2] = -1.0
            else:
                # `reluMax2(a, b) = reluId(a) + max(b - a, 0)` (`ENS13b`)
                W_rows.append(u_b - u_a)
                b_rows.append(float(c_b - c_a))
                u_next[offset + 2] = 1.0
            next_exprs.append((u_next, 0.0))
            offset += 3
            idx += 2

        if idx < len(cur_exprs):
            u_last, c_last = cur_exprs[idx]
            W_rows.append(u_last.copy())
            b_rows.append(float(c_last))
            W_rows.append(-u_last.copy())
            b_rows.append(float(-c_last))
            u_next = np.zeros(layer_width, dtype=np.float64)
            u_next[offset] = 1.0
            u_next[offset + 1] = -1.0
            next_exprs.append((u_next, 0.0))
            offset += 2

        W_mat = np.stack(W_rows, axis=0)
        b_vec = np.asarray(b_rows, dtype=np.float64)
        layers.append((W_mat, b_vec))
        cur_exprs = next_exprs
        cur_dim = layer_width
        depth += 1

    return layers, cur_exprs[0], depth


def compile_tropical_max_min_to_zero_slab_relu(
    leaf_slopes: np.ndarray,
    leaf_biases: np.ndarray,
    selector_groups: Sequence[Sequence[int]],
    *,
    box_bound_B: float = 2.0,
) -> dict[str, Any]:
    """Compile `f(x) = max_{c} min_{j in T_c} (<a_j, x> + b_j)` into a zero-skip `ReLU` MLP (`ENS13-ENS15`)."""
    A = np.atleast_2d(np.asarray(leaf_slopes, dtype=np.float64))
    b = np.asarray(leaf_biases, dtype=np.float64).ravel()
    num_leaves, dim = A.shape
    _require(b.shape == (num_leaves,) and num_leaves >= 1, "Leaf slope/bias shape mismatch")
    _require(len(selector_groups) >= 1, "At least one selector group required")

    # Layer 0: `reluId` encoding of all unique affine leaves `[+l_0, -l_0, ..., +l_{J-1}, -l_{J-1}]`
    W0_rows: list[np.ndarray] = []
    b0_rows: list[float] = []
    for j in range(num_leaves):
        W0_rows.append(A[j].copy())
        b0_rows.append(float(b[j]))
        W0_rows.append(-A[j].copy())
        b0_rows.append(float(-b[j]))
    W0 = np.stack(W0_rows, axis=0)
    b0 = np.asarray(b0_rows, dtype=np.float64)
    layers: list[tuple[np.ndarray, np.ndarray]] = [(W0, b0)]
    cur_dim = 2 * num_leaves

    # Stage 1: parallel balanced `min` trees across all chamber selector groups `T_c`
    group_states: list[list[tuple[np.ndarray, float]]] = []
    for grp in selector_groups:
        idxs = [int(j) for j in grp]
        _require(len(idxs) >= 1, "Empty selector group")
        exprs: list[tuple[np.ndarray, float]] = []
        for j in idxs:
            _require(0 <= j < num_leaves, f"Leaf index {j} out of range")
            u = np.zeros(cur_dim, dtype=np.float64)
            u[2 * j] = 1.0
            u[2 * j + 1] = -1.0
            exprs.append((u, 0.0))
        group_states.append(exprs)

    min_depth = 0
    while any(len(st) > 1 for st in group_states):
        W_rows: list[np.ndarray] = []
        b_rows: list[float] = []
        # Compute total width across all groups at this synchronized level
        total_width = 0
        for st in group_states:
            total_width += 3 * (len(st) // 2) + (2 if (len(st) % 2) == 1 else 0)
        next_group_states: list[list[tuple[np.ndarray, float]]] = []
        offset = 0
        for st in group_states:
            nxt_st: list[tuple[np.ndarray, float]] = []
            idx = 0
            while idx + 1 < len(st):
                u_a, c_a = st[idx]
                u_b, c_b = st[idx + 1]
                W_rows.append(u_a.copy())
                b_rows.append(float(c_a))
                W_rows.append(-u_a.copy())
                b_rows.append(float(-c_a))
                W_rows.append(u_a - u_b)
                b_rows.append(float(c_a - c_b))
                u_nxt = np.zeros(total_width, dtype=np.float64)
                u_nxt[offset] = 1.0
                u_nxt[offset + 1] = -1.0
                u_nxt[offset + 2] = -1.0
                nxt_st.append((u_nxt, 0.0))
                offset += 3
                idx += 2
            if idx < len(st):
                u_last, c_last = st[idx]
                W_rows.append(u_last.copy())
                b_rows.append(float(c_last))
                W_rows.append(-u_last.copy())
                b_rows.append(float(-c_last))
                u_nxt = np.zeros(total_width, dtype=np.float64)
                u_nxt[offset] = 1.0
                u_nxt[offset + 1] = -1.0
                nxt_st.append((u_nxt, 0.0))
                offset += 2
            next_group_states.append(nxt_st)
        layers.append((np.stack(W_rows, axis=0), np.asarray(b_rows, dtype=np.float64)))
        group_states = next_group_states
        cur_dim = total_width
        min_depth += 1

    # Stage 2: balanced `max` tree across the chamber `min` outputs
    chamber_exprs = [st[0] for st in group_states]
    max_layers, (w_out, b_out), max_depth = _compile_balanced_group_stage("max", chamber_exprs, cur_dim)
    layers.extend(max_layers)

    # Leaf `Binary32` rounding + weight-quantization `l_infty` bound (`ENS14`: 1-Lipschitz across depth!)
    A_b32 = project_b32_array(A)
    b_b32 = project_b32_array(b)
    delta_q = float(max(np.max(np.abs(A_b32 - A)), np.max(np.abs(b_b32 - b))))
    gam_leaf = higham_gamma(dim + 1, U_FP32)
    max_leaf_l1 = float(np.max(np.sum(np.abs(A) + delta_q, axis=1) + np.abs(b) + delta_q))
    eff_B = max(1.0, float(box_bound_B))
    leaf_linf_b32 = float((dim + 1) * eff_B * delta_q + gam_leaf * eff_B * max_leaf_l1)

    total_depth = 1 + min_depth + max_depth
    net = CompiledZeroSlabReLUNet(
        hidden_layers=tuple(layers),
        w_out=w_out,
        b_out=float(b_out),
        tree_depth=total_depth,
        leaf_quant_linf_bound_b32=leaf_linf_b32,
    )
    return {
        "status": "COMPILED_ZERO_SLAB_TROPICAL_RELU",
        "net": net,
        "num_hidden_layers": len(layers),
        "total_relu_units": int(sum(W.shape[0] for W, _ in layers)),
        "leaf_linf_bound_b32": leaf_linf_b32,
        "global_lipschitz_l2": float(np.max(np.linalg.norm(A, axis=1))),
    }


def compile_chamberwise_continuous_rdt_zero_slab(
    walls_w: np.ndarray,
    walls_b: np.ndarray,
    chamber_points: np.ndarray,
    chamber_slopes: np.ndarray,
    chamber_biases: np.ndarray,
    *,
    wall_probe_points: Sequence[tuple[np.ndarray, int, int]] | None = None,
    continuity_tol: float = 1e-9,
    ovchinnikov_tol: float = 1e-9,
    box_bound_B: float = 2.0,
) -> dict[str, Any]:
    """Verify wall continuity (`ENS16`), discover Ovchinnikov selectors (`ENS15`), and compile to zero-slab `ReLU`."""
    W_walls = np.atleast_2d(np.asarray(walls_w, dtype=np.float64))
    b_walls = np.asarray(walls_b, dtype=np.float64).ravel()
    pts = np.atleast_2d(np.asarray(chamber_points, dtype=np.float64))
    slopes = np.atleast_2d(np.asarray(chamber_slopes, dtype=np.float64))
    biases = np.asarray(chamber_biases, dtype=np.float64).ravel()
    n_chambers, dim = slopes.shape
    _require(pts.shape == (n_chambers, dim) and biases.shape == (n_chambers,), "Chamber spec shape mismatch")
    _require(W_walls.shape[1] == dim and b_walls.shape == (W_walls.shape[0],), "Wall spec shape mismatch")

    # 1. Check wall continuity on adjacent sign profiles and explicit wall probe points (`ENS16`)
    signs = (pts @ W_walls.T + b_walls[None, :]) >= 0.0
    for c1 in range(n_chambers):
        for c2 in range(c1 + 1, n_chambers):
            diff_walls = np.where(signs[c1] != signs[c2])[0]
            if diff_walls.size == 1:
                w_idx = int(diff_walls[0])
                w_vec = W_walls[w_idx]
                b_val = float(b_walls[w_idx])
                w_norm_sq = float(np.dot(w_vec, w_vec))
                if w_norm_sq > 1e-20:
                    da = slopes[c1] - slopes[c2]
                    db = float(biases[c1] - biases[c2])
                    # On `{x : w . x + b = 0}`, `da . x + db == 0` iff `da = lam * w` and `db = lam * b`
                    lam = float(np.dot(da, w_vec)) / w_norm_sq
                    wall_err = float(max(np.linalg.norm(da - lam * w_vec), abs(db - lam * b_val)))
                    if wall_err > continuity_tol:
                        # Construct explicit wall point witnessing the jump
                        x_wall = (-b_val / w_norm_sq) * w_vec
                        return {
                            "status": "WALL_CONTINUITY_VIOLATED",
                            "chamber_pair": (c1, c2),
                            "wall_index": w_idx,
                            "wall_mismatch": wall_err,
                            "witness_wall_point": x_wall,
                        }

    if wall_probe_points is not None:
        for x_probe, c1, c2 in wall_probe_points:
            xp = np.asarray(x_probe, dtype=np.float64).ravel()
            v1 = float(np.dot(slopes[c1], xp) + biases[c1])
            v2 = float(np.dot(slopes[c2], xp) + biases[c2])
            if abs(v1 - v2) > continuity_tol:
                return {
                    "status": "WALL_CONTINUITY_VIOLATED",
                    "chamber_pair": (int(c1), int(c2)),
                    "wall_mismatch": abs(v1 - v2),
                    "witness_wall_point": xp,
                }

    # 2. Deduplicate affine pieces and discover Ovchinnikov selector sets `T_c` (`ENS15`)
    unique_slopes: list[np.ndarray] = []
    unique_biases: list[float] = []
    chamber_leaf_idx: list[int] = []
    for c in range(n_chambers):
        found = -1
        for u_idx, (ua, ub) in enumerate(zip(unique_slopes, unique_biases)):
            if float(np.max(np.abs(slopes[c] - ua))) <= 1e-12 and abs(float(biases[c]) - ub) <= 1e-12:
                found = u_idx
                break
        if found < 0:
            found = len(unique_slopes)
            unique_slopes.append(slopes[c].copy())
            unique_biases.append(float(biases[c]))
        chamber_leaf_idx.append(found)

    U_slopes = np.stack(unique_slopes, axis=0)
    U_biases = np.asarray(unique_biases, dtype=np.float64)
    f_vals = np.sum(slopes * pts, axis=1) + biases  # exact target values at chamber witnesses
    all_leaf_vals = pts @ U_slopes.T + U_biases[None, :]  # (n_chambers, n_unique)

    selector_groups: list[list[int]] = []
    for u_c in sorted(set(chamber_leaf_idx)):
        # All witness points belonging to piece `u_c`
        own_mask = np.array([idx == u_c for idx in chamber_leaf_idx], dtype=bool)
        # `j in T_c` iff `l_j(x) >= f(x)` across all witness points of piece `u_c`
        dom_j = [
            j
            for j in range(len(unique_slopes))
            if np.all(all_leaf_vals[own_mask, j] >= f_vals[own_mask] - ovchinnikov_tol)
        ]
        _require(u_c in dom_j, "Chamber's own affine piece must dominate itself")
        selector_groups.append(dom_j)

    # Verify Ovchinnikov global separation (`hsep`) across all chamber witnesses
    for grp in selector_groups:
        min_on_pts = np.min(all_leaf_vals[:, grp], axis=1)
        if not np.all(min_on_pts <= f_vals + ovchinnikov_tol):
            return {
                "status": "OVCHINNIKOV_SEPARATION_FAILED",
                "max_excess": float(np.max(min_on_pts - f_vals)),
            }

    compiled = compile_tropical_max_min_to_zero_slab_relu(
        U_slopes,
        U_biases,
        selector_groups,
        box_bound_B=box_bound_B,
    )
    compiled["selector_groups"] = selector_groups
    compiled["unique_affine_pieces"] = len(unique_slopes)
    return compiled


# =============================================================================
# Part B: Multi-Stage Datasheet Composition & `Binary32` `BallCover` Tube Verifier (`ENS17-ENS20`)
# =============================================================================


@dataclass(frozen=True)
class PipelineStageContract:
    """Single stage specification in a heterogeneous multi-stage datasheet pipeline (`ENS17-ENS18`)."""

    name: str
    forward_ideal: Callable[[np.ndarray], np.ndarray]
    forward_b32: Callable[[np.ndarray], np.ndarray]
    local_lipschitz_fn: Callable[[np.ndarray, float], float]
    local_error_fn: Callable[[np.ndarray, float], float]
    prenorm_saturated_radius: float | None = None


def make_prenorm_swiglu_stage_contract(
    name: str,
    rms_gamma: np.ndarray,
    W_gate: np.ndarray,
    W_up: np.ndarray,
    W_down: np.ndarray,
    *,
    rms_eps: float = 1e-5,
    prune_count: int = 0,
) -> PipelineStageContract:
    """Build a `Pre-RMSNorm + SwiGLU` stage contract using `ENS18` radius saturation (`sqrt(d) * Gamma`)."""
    gamma = np.asarray(rms_gamma, dtype=np.float64).ravel()
    Wg = np.asarray(W_gate, dtype=np.float64)
    Wu = np.asarray(W_up, dtype=np.float64)
    Wd = np.asarray(W_down, dtype=np.float64)
    k_tot, d_in = Wg.shape
    _require(gamma.shape == (d_in,) and Wu.shape == (k_tot, d_in) and Wd.shape[1] == k_tot, "SwiGLU shape mismatch")

    triple = np.linalg.norm(Wg, axis=1) * np.linalg.norm(Wu, axis=1) * np.linalg.norm(Wd, axis=0)
    order_asc = np.argsort(triple)
    p_cnt = min(max(0, int(prune_count)), k_tot - 1)
    pruned_idx = order_asc[:p_cnt]
    kept_idx = np.sort(order_asc[p_cnt:])

    Wg_K = Wg[kept_idx]
    Wu_K = Wu[kept_idx]
    Wd_K = Wd[:, kept_idx]

    gamma_f32 = gamma.astype(np.float32)
    Wg_K_f32 = Wg_K.astype(np.float32)
    Wu_K_f32 = Wu_K.astype(np.float32)
    Wd_K_f32 = Wd_K.astype(np.float32)

    # `ENS18`: `||RMSNorm_{gamma, eps}(h)||_2 <= sqrt(d_in) * max|gamma_j|` uniformly for ALL `h`!
    Gamma_max = float(np.max(np.abs(gamma)))
    R_sat = math.sqrt(float(d_in)) * Gamma_max

    if p_cnt > 0:
        Wg_P = Wg[pruned_idx]
        Wu_P = Wu[pruned_idx]
        Wd_P = Wd[:, pruned_idx]
        op_Wd_P = float(np.linalg.norm(Wd_P, ord=2)) * (1.0 + 1e-12)
        H_kr = 0.5 * ((Wg_P @ Wg_P.T) * (Wu_P @ Wu_P.T) + ((Wg_P @ Wg_P.T) * (Wu_P @ Wu_P.T)).T)
        lam_kr = max(0.0, float(np.linalg.eigvalsh(H_kr)[-1])) * ((1.0 + 1e-12) ** 2)
        prune_bound_sat = (R_sat**2) * op_Wd_P * math.sqrt(lam_kr)
    else:
        prune_bound_sat = 0.0

    # `Binary32` weight/eval envelope on saturated `R_sat` ball
    b32_quant_err = float(
        max(
            np.max(np.abs(Wg_K_f32.astype(np.float64) - Wg_K)),
            np.max(np.abs(Wu_K_f32.astype(np.float64) - Wu_K)),
            np.max(np.abs(Wd_K_f32.astype(np.float64) - Wd_K)),
        )
    )
    op_Wg = float(np.linalg.norm(Wg, ord=2))
    op_Wu = float(np.linalg.norm(Wu, ord=2))
    op_Wd = float(np.linalg.norm(Wd, ord=2))
    b32_eval_bound = float(
        8.0 * U_FP32 * (R_sat**2 + 1.0) * (op_Wd * op_Wg * op_Wu + k_tot * b32_quant_err + 1e-6)
    )
    total_sat_err = float(prune_bound_sat + b32_eval_bound)

    def _silu64(z: np.ndarray) -> np.ndarray:
        return z / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))

    def forward_ideal(h: np.ndarray) -> np.ndarray:
        hv = np.asarray(h, dtype=np.float64).ravel()
        rms = math.sqrt(rms_eps + float(np.dot(hv, hv)) / float(d_in))
        hn = (hv / rms) * gamma
        return Wd @ (_silu64(Wg @ hn) * (Wu @ hn))

    def forward_b32(h: np.ndarray) -> np.ndarray:
        hv = np.asarray(h, dtype=np.float32).ravel()
        rms = np.float32(math.sqrt(float(np.float32(rms_eps) + np.mean(hv * hv))))
        hn = (hv / rms) * gamma_f32
        g32 = Wg_K_f32 @ hn
        sig32 = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(g32, np.float32(-60.0), np.float32(60.0))))
        act32 = (g32 * sig32) * (Wu_K_f32 @ hn)
        return (Wd_K_f32 @ act32).astype(np.float64)

    def local_lipschitz(center: np.ndarray, radius: float) -> float:
        # Local Lipschitz of `RMSNorm` on `{x : ||x - c|| <= r}`:
        # `||RMSNorm(x) - RMSNorm(y)||_2 <= (2 * sqrt(d_in) * Gamma_max / max(||c||_2 - r, sqrt(d_in * eps))) * ||x - y||_2`
        c_norm = float(np.linalg.norm(center))
        min_norm = max(c_norm - float(radius), math.sqrt(float(d_in) * rms_eps))
        lip_rms = (2.0 * R_sat) / min_norm
        # On `||h_norm||_2 <= R_sat`, `SwiGLU` Jacobian norm <= `3 * R_sat * ||Wd||_op * ||Wg||_op * ||Wu||_op`
        lip_swiglu = 3.0 * R_sat * op_Wd * op_Wg * op_Wu
        return float(lip_swiglu * lip_rms)

    def local_error(_center: np.ndarray, _radius: float) -> float:
        return total_sat_err

    return PipelineStageContract(
        name=name,
        forward_ideal=forward_ideal,
        forward_b32=forward_b32,
        local_lipschitz_fn=local_lipschitz,
        local_error_fn=local_error,
        prenorm_saturated_radius=R_sat,
    )


def compile_and_certify_multistage_b32_pipeline(
    stages: Sequence[PipelineStageContract],
    readout_W: np.ndarray,
    readout_b: np.ndarray | None,
    cover_centers: np.ndarray,
    cover_radii: np.ndarray,
    cover_labels: Sequence[int],
) -> dict[str, Any]:
    """Propagate `BallCover` tubes through `K` stages (`ENS17-ENS18`) and certify `Binary32` `argmax` (`ENS19-ENS20`)."""
    _require(len(stages) >= 1, "At least one pipeline stage required")
    centers = np.atleast_2d(np.asarray(cover_centers, dtype=np.float64))
    radii = np.asarray(cover_radii, dtype=np.float64).ravel()
    labels = [int(y) for y in cover_labels]
    n_balls = centers.shape[0]
    _require(radii.shape == (n_balls,) and len(labels) == n_balls, "BallCover shape mismatch")

    W_head = np.atleast_2d(np.asarray(readout_W, dtype=np.float64))
    num_classes, d_final = W_head.shape
    b_head = (
        np.zeros(num_classes, dtype=np.float64)
        if readout_b is None
        else np.asarray(readout_b, dtype=np.float64).ravel()
    )
    L_head = float(np.max(np.linalg.norm(W_head, axis=1)))

    ball_reports: list[dict[str, Any]] = []
    final_centers: list[np.ndarray] = []
    max_final_coord_bound = 1.0
    worst_two_total_err_over_slack = 0.0
    min_ball_slack_minus_two_err = float("inf")
    worst_ball_idx = 0

    # First pass: propagate tubes `(c_k, R_k)` (`ENS17`) for every ball `i in S`
    per_ball_delta_pipe: list[float] = []
    per_ball_L_pipe: list[float] = []
    for b_idx in range(n_balls):
        c_cur = centers[b_idx].copy()
        R_cur = float(radii[b_idx])
        stage_L: list[float] = []
        stage_eta: list[float] = []
        tube_radii: list[float] = [R_cur]

        for st in stages:
            Lk = float(st.local_lipschitz_fn(c_cur, R_cur))
            etak = float(st.local_error_fn(c_cur, R_cur))
            c_nxt = np.asarray(st.forward_ideal(c_cur), dtype=np.float64).ravel()
            R_nxt = Lk * R_cur + etak
            stage_L.append(Lk)
            stage_eta.append(etak)
            c_cur = c_nxt
            R_cur = R_nxt
            tube_radii.append(R_cur)

        # `ENS17c`: `Delta_pipe = sum_k eta_k * prod_{j > k} L_j`
        K = len(stages)
        delta_pipe = 0.0
        L_prod_all = 1.0
        for k in range(K):
            L_prod_all *= stage_L[k]
            suffix = 1.0
            for j in range(k + 1, K):
                suffix *= stage_L[j]
            delta_pipe += stage_eta[k] * suffix

        final_centers.append(c_cur)
        per_ball_delta_pipe.append(delta_pipe)
        per_ball_L_pipe.append(L_prod_all)
        max_final_coord_bound = max(max_final_coord_bound, float(np.linalg.norm(c_cur, ord=np.inf) + R_cur))
        ball_reports.append(
            {
                "ball_index": b_idx,
                "tube_radii": tube_radii,
                "stage_lipschitz": stage_L,
                "stage_eta": stage_eta,
                "delta_pipe": delta_pipe,
                "L_pipe": L_prod_all,
            }
        )

    # Materialize zero-cancellation Hahn-Jordan `kappa = 1` `Binary32` classifier on `E_K` (`ENS5-ENS7`)
    head_mat = materialize_optimal_b32_classifier(
        W_head,
        b_head,
        box_bound_B=max_final_coord_bound,
    )
    clf = head_mat["classifier"]
    delta_head = float(head_mat["error_envelope_fp32"])

    # Check `ENS19` margin budget on every ball of the cover
    for b_idx in range(n_balls):
        z_center = final_centers[b_idx]
        scores_center = W_head @ z_center + b_head
        y_i = labels[b_idx]
        rivals = [scores_center[c] for c in range(num_classes) if c != y_i]
        center_margin = float(scores_center[y_i] - max(rivals))
        L_comp = L_head * per_ball_L_pipe[b_idx]
        ball_slack = center_margin - 2.0 * L_comp * float(radii[b_idx])
        total_err = L_head * per_ball_delta_pipe[b_idx] + delta_head
        net_clearance = ball_slack - 2.0 * total_err
        ball_reports[b_idx]["center_margin"] = center_margin
        ball_reports[b_idx]["ball_slack"] = ball_slack
        ball_reports[b_idx]["total_score_error_bound"] = total_err
        ball_reports[b_idx]["net_margin_clearance"] = net_clearance
        if net_clearance < min_ball_slack_minus_two_err:
            min_ball_slack_minus_two_err = net_clearance
            worst_ball_idx = b_idx
        if ball_slack > 0.0:
            worst_two_total_err_over_slack = max(worst_two_total_err_over_slack, (2.0 * total_err) / ball_slack)

    def evaluate_pipeline_ideal(x: np.ndarray) -> np.ndarray:
        z = np.asarray(x, dtype=np.float64).ravel()
        for st in stages:
            z = np.asarray(st.forward_ideal(z), dtype=np.float64).ravel()
        return W_head @ z + b_head

    def evaluate_pipeline_b32(x: np.ndarray) -> np.ndarray:
        z = np.asarray(x, dtype=np.float64).ravel()
        for st in stages:
            z = np.asarray(st.forward_b32(z), dtype=np.float64).ravel()
        return clf.evaluate_rounded(z, order="pairwise", fmt="fp32")

    if min_ball_slack_minus_two_err <= 0.0:
        return {
            "status": "PIPELINE_MARGIN_BUDGET_EXCEEDED",
            "worst_ball_index": worst_ball_idx,
            "min_net_margin_clearance": min_ball_slack_minus_two_err,
            "delta_head_fp32": delta_head,
            "ball_reports": ball_reports,
            "evaluate_ideal": evaluate_pipeline_ideal,
            "evaluate_b32": evaluate_pipeline_b32,
        }

    verdict = decide(
        kind="native-class-enclosure",
        theorem="AlgebraicInference.Foundations.LocalBallTubePipeline.multistage_b32_pipeline_cover_strictWinner",
        emitted={
            "min_net_clearance": Fraction(min_ball_slack_minus_two_err),
            "branch_kappa_err": Fraction(head_mat["max_branch_kappa_err"]),
        },
        claims=(
            ("multi-stage net margin clearance positive", "min_net_clearance", ">", 0),
            ("Hahn-Jordan branch kappa error zero", "branch_kappa_err", "==", 0),
        ),
    )
    c_pipe = DS.ref_verdict("c-multistage-b32", verdict, establishes="sufficient", role="pipeline-warranty")
    ds_row = DS.entry(
        name="multistage-b32-pipeline-v1",
        kind="composed-multistage-b32-pipeline",
        grain="functional",
        partition="forwarded-ball-tube-optimal-fiber",
        subject={"stages": [st.name for st in stages], "num_balls": int(n_balls), "num_classes": int(num_classes)},
        source={"domain": "certified-ball-cover", "semantics": "IEEE-754 binary32"},
        admission={
            "grade": "sufficient",
            "statement": "Forwarded ball-tube local Lipschitz & Pre-RMSNorm saturation strict-winner preservation.",
            "certificates": ["c-multistage-b32"],
            "refusal_meaning": "Margin budget exceeded on at least one forwarded ball tube.",
        },
        observable_state=[
            {
                "consumer_class": "argmax-winner",
                "consumer_kind": "choice",
                "required_state": "stage-chain-final-score-margins",
                "grade": "sufficient",
                "certificates": ["c-multistage-b32"],
            }
        ],
        update_law={"kind": "static", "statement": "Sequential stageChainEval + Hahn-Jordan kappa=1 binary32 tree."},
        future_contract={"statement": "Preserves strict argmax across all balls of (S, C).", "scope": "multi-stage"},
        certificates=[c_pipe],
        arithmetic={"semantics": "binary32-rne"},
        nonclaims=["Local ball-tube bounds hold on the union of declared cover balls, not on unbounded inputs outside the cover unless Pre-RMSNorm saturated."],
        provenance={
            "producer": "tropical_multistage_compiler",
            "owner": "algebraic_inference.compilers.tropical_multistage_compiler",
            "date": "2026-12-03",
        },
    )
    ds_verdict = DS.validate(ds_row)
    _require(ds_verdict.holds, f"Multi-stage datasheet validation failed: {ds_verdict.notes}")

    return {
        "status": "CERTIFIED_MULTISTAGE_B32_PIPELINE",
        "min_net_margin_clearance": min_ball_slack_minus_two_err,
        "worst_budget_utilization": worst_two_total_err_over_slack,
        "delta_head_fp32": delta_head,
        "max_branch_kappa_err": float(head_mat["max_branch_kappa_err"]),
        "ball_reports": ball_reports,
        "certificate": verdict,
        "datasheet": ds_row,
        "datasheet_verdict": ds_verdict,
        "classifier": clf,
        "evaluate_ideal": evaluate_pipeline_ideal,
        "evaluate_b32": evaluate_pipeline_b32,
    }
