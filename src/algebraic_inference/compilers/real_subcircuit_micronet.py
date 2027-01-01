"""Real-Subcircuit Distillation to Standalone Certified `Binary32` Micro-Nets
(`algebraic_inference.compilers.real_subcircuit_micronet`).

Pure Python stdlib + `fractions.Fraction` + `numpy` (DLL-free, zero PyTorch/safetensors C-extension
or organism imports, `-B -O`-safe with zero bare `assert`s; reads `.safetensors` byte ranges directly).

Operationalizes `AtlasTheory.Crystallization.SubcircuitMicroNetDistillation` (`ENS21-ENS24`) and
`AtlasTheory.Numerics.MultiStageDatasheetBinary32Composition` (`ENS18`):
  1. **Zero-DLL Byte-Range `.safetensors` Reader (`BF16`/`F16`/`F32`/`F64` -> Exact `float64`):**
     Reads single or sharded `.safetensors` snapshots by seeking strictly to requested tensor/row
     byte offsets (zero full-shard memory maps, zero live hooks; `recon == model` from raw weights).
  2. **Gain-Absorbed Standard `(r + 1)`-Width `RMSNorm` + `SwiGLU` Micro-Net Compiler (`ENS21`):**
     Absorbs ambient `RMSNorm` gains `gamma in R^D` into `(W'_g, W'_u)`, extracts the top-`r`
     right singular subspace `Q in R^{r x D}`, and compiles a **100% standard `(r + 1)`-dimensional
     `RMSNorm` + `SwiGLU` + Hahn-Jordan `kappa = 1` `Binary32` micro-net** using
     `eps_comp = (D / (r + 1)) * eps` and uniform gain `gain_comp = sqrt(D / (r + 1))`.
  3. **Three-Term (`Prune + SVD + Binary32`) Analytical Ball/Global Bound & Betti Readback (`ENS22-ENS23`):**
     Combines `Pre-RMSNorm` saturated Khatri-Rao tail pruning (`ENS18`), truncated-SVD `SwiGLU`
     subspace drift (`ENS22`), and `Binary32` Hahn-Jordan tree rounding (`ENS7`) to certify
     `BallCover` strict-winner & Cech-nerve Betti preservation (`ENS23`).
  4. **Complement-Coordinate Omission Distortion Diagnostic (`ENS24`):**
     Quantifies the exact `(r + 1)`-vs-`r` `RMSNorm` denominator distortion `(eps + ||x||^2 / D) / (eps + ||Q x||^2 / D)`
     showing why naive `r`-coordinate subspace slicing blows up `SwiGLU` outputs on realistic
     ambient residual streams (`||P_perp x||_2 >> ||P_Q x||_2`).
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .. import _datasheet_shim as DS
from verification_kernel.certificates.core import decide
from .._rdt_helpers import (
    cech_nerve_from_boxes,
    certify_cech_nerve_homology,
)
from .exact_rdt_compiler import (
    U_FP32,
    MaterializedBinary32LinearClassifier,
    materialize_optimal_b32_classifier,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"[real_subcircuit_micronet] {message}")


# =============================================================================
# 1. Pure-Stdlib Byte-Range `.safetensors` Reader & Writer (Zero PyTorch/DLLs)
# =============================================================================

_DTYPE_ELEM_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8}


def _decode_safetensors_bytes(raw: bytes, dtype: str, shape: Sequence[int]) -> np.ndarray:
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        u32 = u16.astype("<u4") << 16
        arr = u32.view("<f4").astype(np.float64)
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float64)
    elif dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    elif dtype == "F64":
        arr = np.frombuffer(raw, dtype="<f8").copy()
    else:
        raise ValueError(f"Unsupported safetensors dtype {dtype!r} for exact float64 widening")
    return arr.reshape(tuple(int(s) for s in shape))


def write_safetensors_file(path: str | Path, tensors: Mapping[str, tuple[np.ndarray, str]]) -> dict[str, str]:
    """Write a deterministic `.safetensors` shard (`BF16` or `F32`) and return per-tensor SHA-256 digests."""
    out_path = Path(path)
    header: dict[str, Any] = {}
    payloads: list[bytes] = []
    digests: dict[str, str] = {}
    offset = 0
    for name in sorted(tensors.keys()):
        arr_in, dtype = tensors[name]
        arr = np.ascontiguousarray(arr_in, dtype=np.float64)
        if dtype == "BF16":
            # IEEE-754 RNE float64 -> float32 -> bfloat16
            f32_u32 = arr.astype("<f4").view("<u4")
            lsb = (f32_u32 >> 16) & np.uint32(1)
            rounded = (f32_u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
            raw = rounded.astype("<u2").tobytes()
        elif dtype == "F32":
            raw = arr.astype("<f4").tobytes()
        elif dtype == "F64":
            raw = arr.astype("<f8").tobytes()
        else:
            raise ValueError(f"Unsupported write dtype {dtype!r}")
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype,
            "shape": [int(s) for s in arr.shape],
            "data_offsets": [offset, end],
        }
        payloads.append(raw)
        digests[name] = hashlib.sha256(raw).hexdigest()
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment per safetensors spec
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes = hdr_bytes + (b" " * pad)
    with out_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for chunk in payloads:
            fh.write(chunk)
    return digests


class PureSafetensorsReader:
    """Zero-DLL byte-seeking `.safetensors` reader supporting single-file and sharded model dirs."""

    def __init__(self, model_dir_or_file: str | Path):
        p = Path(model_dir_or_file)
        if p.is_file():
            self.shard_map: dict[str, Path] = {}
            self._headers: dict[Path, tuple[int, dict[str, Any]]] = {}
            hdr_end, hdr = self._read_header(p)
            self._headers[p] = (hdr_end, hdr)
            for k in hdr:
                if k != "__metadata__":
                    self.shard_map[k] = p
        else:
            _require(p.is_dir(), f"Model path does not exist: {p}")
            idx_file = p / "model.safetensors.index.json"
            self._headers = {}
            self.shard_map = {}
            if idx_file.is_file():
                wm = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
                for k, rel in wm.items():
                    self.shard_map[k] = p / rel
            else:
                single = p / "model.safetensors"
                _require(single.is_file(), f"No model.safetensors or index in {p}")
                hdr_end, hdr = self._read_header(single)
                self._headers[single] = (hdr_end, hdr)
                for k in hdr:
                    if k != "__metadata__":
                        self.shard_map[k] = single

    @staticmethod
    def _read_header(shard: Path) -> tuple[int, dict[str, Any]]:
        with shard.open("rb") as fh:
            n_raw = fh.read(8)
            _require(len(n_raw) == 8, f"Truncated safetensors header in {shard}")
            (hdr_len,) = struct.unpack("<Q", n_raw)
            hdr_json = fh.read(hdr_len).decode("utf-8")
            return 8 + int(hdr_len), json.loads(hdr_json)

    def _meta(self, name: str) -> tuple[Path, int, dict[str, Any]]:
        _require(name in self.shard_map, f"Tensor {name!r} not in safetensors directory")
        shard = self.shard_map[name]
        if shard not in self._headers:
            self._headers[shard] = self._read_header(shard)
        data_base, hdr = self._headers[shard]
        return shard, data_base, hdr[name]

    def get_tensor(self, name: str, *, expected_sha256: str | None = None) -> np.ndarray:
        shard, data_base, info = self._meta(name)
        dtype = str(info["dtype"])
        shape = [int(s) for s in info["shape"]]
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        with shard.open("rb") as fh:
            fh.seek(data_base + start)
            raw = fh.read(end - start)
        _require(len(raw) == (end - start), f"Short read on tensor {name!r}")
        if expected_sha256 is not None:
            got_sha = hashlib.sha256(raw).hexdigest()
            _require(got_sha == expected_sha256, f"SHA-256 mismatch on {name!r}: {got_sha} != {expected_sha256}")
        return _decode_safetensors_bytes(raw, dtype, shape)

    def get_rows(self, name: str, row_indices: Sequence[int]) -> np.ndarray:
        shard, data_base, info = self._meta(name)
        dtype = str(info["dtype"])
        shape = [int(s) for s in info["shape"]]
        _require(len(shape) == 2 and dtype in _DTYPE_ELEM_BYTES, f"get_rows requires 2D exact tensor, got {shape}/{dtype}")
        n_rows, n_cols = shape
        row_bytes = n_cols * _DTYPE_ELEM_BYTES[dtype]
        start_0 = int(info["data_offsets"][0])
        chunks: list[np.ndarray] = []
        with shard.open("rb") as fh:
            for r in row_indices:
                ri = int(r)
                _require(0 <= ri < n_rows, f"Row index {ri} out of range [0, {n_rows})")
                fh.seek(data_base + start_0 + ri * row_bytes)
                raw = fh.read(row_bytes)
                _require(len(raw) == row_bytes, f"Short row read on {name!r}[{ri}]")
                chunks.append(_decode_safetensors_bytes(raw, dtype, (1, n_cols))[0])
        return np.stack(chunks, axis=0)


# =============================================================================
# 2. Standalone `(r + 1)`-Width Standard `RMSNorm + SwiGLU` `Binary32` Micro-Net (`ENS21-ENS24`)
# =============================================================================


def _silu_f64(z: np.ndarray) -> np.ndarray:
    return z / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


@dataclass(frozen=True)
class StandaloneBinary32SubcircuitMicroNet:
    """Distilled `(r + 1)`-width standard `RMSNorm` + `SwiGLU` + `kappa = 1` `Binary32` micro-net (`ENS21-ENS23`)."""

    Q_basis: np.ndarray  # (r, D) orthonormal active basis
    ambient_dim_D: int
    subspace_rank_r: int
    rms_eps_comp_b32: float  # `(D / (r + 1)) * eps` (`ENS21`)
    rms_gain_comp_b32: float  # `sqrt(D / (r + 1))` (`ENS21`)
    W_gate_micro_b32: np.ndarray  # (k_keep, r + 1) float32, last col == 0
    W_up_micro_b32: np.ndarray  # (k_keep, r + 1) float32, last col == 0
    readout_clf_b32: MaterializedBinary32LinearClassifier

    def compress_input(self, x: np.ndarray) -> np.ndarray:
        """Compute `compressedRMSVec(Q, x) = (<q_0, x>, ..., <q_{r-1}, x>, ||x - Q^T Q x||_2)` (`ENS11`/`ENS21`)."""
        xv = np.asarray(x, dtype=np.float64).ravel()
        _require(xv.shape == (self.ambient_dim_D,), "Ambient input dimension mismatch")
        c = self.Q_basis @ xv
        proj = self.Q_basis.T @ c
        orth_norm = float(np.linalg.norm(xv - proj))
        return np.concatenate([c, np.array([orth_norm], dtype=np.float64)])

    def forward_micro_exact_f64(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the `(r + 1)`-wide standard `RMSNorm + SwiGLU` micro-net in float64 (for `ENS21` check)."""
        z = self.compress_input(x)
        r1 = float(self.subspace_rank_r + 1)
        ratio = float(self.ambient_dim_D) / r1
        eps_c = ratio * (float(self.rms_eps_comp_b32) / ratio)
        rms_c = math.sqrt(eps_c + float(np.dot(z, z)) / r1)
        zn = (math.sqrt(ratio) * z) / rms_c
        Wg = self.W_gate_micro_b32.astype(np.float64)
        Wu = self.W_up_micro_b32.astype(np.float64)
        act = _silu_f64(Wg @ zn) * (Wu @ zn)
        W_eff = self.readout_clf_b32.W_pos_b32.astype(np.float64) - self.readout_clf_b32.W_neg_b32.astype(np.float64)
        b_eff = self.readout_clf_b32.bias_pos_b32.astype(np.float64) - self.readout_clf_b32.bias_neg_b32.astype(np.float64)
        return W_eff @ act + b_eff

    def forward_micro_b32(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the standalone `(r + 1)`-wide `RMSNorm + SwiGLU` + `kappa = 1` tree readout in native `Binary32`."""
        z32 = self.compress_input(x).astype(np.float32)
        eps32 = np.float32(self.rms_eps_comp_b32)
        gain32 = np.float32(self.rms_gain_comp_b32)
        rms32 = np.float32(math.sqrt(float(eps32 + np.mean(z32 * z32))))
        zn32 = (gain32 * z32) / rms32
        g32 = self.W_gate_micro_b32 @ zn32
        sig32 = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(g32, np.float32(-60.0), np.float32(60.0))))
        act32 = (g32 * sig32) * (self.W_up_micro_b32 @ zn32)
        return self.readout_clf_b32.evaluate_rounded(act32, order="pairwise", fmt="fp32")

    def forward_naive_r_coord_broken(self, x: np.ndarray, *, base_rms_eps: float) -> np.ndarray:
        """Evaluate naive `r`-coordinate truncation omitting the `(r + 1)`-th complement-norm coordinate (`ENS24`)."""
        xv = np.asarray(x, dtype=np.float64).ravel()
        c = self.Q_basis @ xv  # (r,) -- missing `||P_perp x||_2`!
        r_dim = max(1, self.subspace_rank_r)
        # Naive `r`-wide `RMSNorm` divides only by `||c||^2 / r` instead of `||x||^2 / D`!
        rms_naive = math.sqrt(float(base_rms_eps) + float(np.dot(c, c)) / float(r_dim))
        cn = c / rms_naive
        Wg_r = self.W_gate_micro_b32[:, : self.subspace_rank_r].astype(np.float64)
        Wu_r = self.W_up_micro_b32[:, : self.subspace_rank_r].astype(np.float64)
        act_naive = _silu_f64(Wg_r @ cn) * (Wu_r @ cn)
        W_eff = self.readout_clf_b32.W_pos_b32.astype(np.float64) - self.readout_clf_b32.W_neg_b32.astype(np.float64)
        b_eff = self.readout_clf_b32.bias_pos_b32.astype(np.float64) - self.readout_clf_b32.bias_neg_b32.astype(np.float64)
        return W_eff @ act_naive + b_eff


def distill_subcircuit_to_b32_micronet(
    rms_gamma: np.ndarray,
    W_gate: np.ndarray,
    W_up: np.ndarray,
    W_down: np.ndarray,
    U_contrast: np.ndarray,
    bias_contrast: np.ndarray | None = None,
    *,
    rms_eps: float = 1e-5,
    keep_neurons: int = 32,
    subspace_rank_r: int = 8,
    cover_centers: np.ndarray | None = None,
    cover_radii: np.ndarray | None = None,
    cover_labels: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Distill a `D`-wide `Pre-RMSNorm + SwiGLU` + contrast head into an `(r + 1)`-wide `Binary32` micro-net (`ENS21-ENS24`)."""
    gamma = np.asarray(rms_gamma, dtype=np.float64).ravel()
    Wg = np.asarray(W_gate, dtype=np.float64)
    Wu = np.asarray(W_up, dtype=np.float64)
    Wd = np.asarray(W_down, dtype=np.float64)
    U_c = np.atleast_2d(np.asarray(U_contrast, dtype=np.float64))

    k_tot, D = Wg.shape
    num_classes = U_c.shape[0]
    _require(
        gamma.shape == (D,) and Wu.shape == (k_tot, D) and Wd.shape == (D, k_tot) and U_c.shape == (num_classes, D),
        f"Subcircuit tensor shapes incompatible: gamma={gamma.shape}, Wg={Wg.shape}, Wd={Wd.shape}, U_c={U_c.shape}",
    )
    b_c = np.zeros(num_classes, dtype=np.float64) if bias_contrast is None else np.asarray(bias_contrast, dtype=np.float64).ravel()
    _require(b_c.shape == (num_classes,), "bias_contrast length mismatch")

    k_keep = min(max(1, int(keep_neurons)), k_tot)
    r = min(max(1, int(subspace_rank_r)), D - 1 if D > 1 else 1)

    # Step 1: Absorb `rms_gamma` into `(Wg, Wu)` (`ENS21`: `rmsnorm_gain_absorption_linear_eq`)
    Wg_abs = Wg * gamma[None, :]  # (k_tot, D)
    Wu_abs = Wu * gamma[None, :]  # (k_tot, D)
    C_down = U_c @ Wd  # (num_classes, k_tot): contrast-projected `W_down`!

    # Step 2: Rank neurons by contrast-projected triple norm and compute `ENS18` Khatri-Rao pruning bound
    triple = np.linalg.norm(Wg_abs, axis=1) * np.linalg.norm(Wu_abs, axis=1) * np.linalg.norm(C_down, axis=0)
    order_desc = np.argsort(triple)[::-1]
    kept_idx = np.sort(order_desc[:k_keep])
    pruned_idx = np.sort(order_desc[k_keep:])

    # Under absorbed unweighted `RMSNorm`, `||x_tilde||_2 <= sqrt(D)` for ALL `x in R^D` (`ENS18` with `Gamma = 1`)!
    R_tilde_sq = float(D)
    if pruned_idx.size > 0:
        Wg_P = Wg_abs[pruned_idx]
        Wu_P = Wu_abs[pruned_idx]
        Cd_P = C_down[:, pruned_idx]
        op_Cd_P = float(np.linalg.norm(Cd_P, ord=2)) * (1.0 + 1e-12)
        # Chunked or direct `|P| x |P|` Hadamard-Gram spectral norm (`SP2`)
        if pruned_idx.size <= 2048:
            Gg = Wg_P @ Wg_P.T
            Gu = Wu_P @ Wu_P.T
            H_kr = 0.5 * ((Gg * Gu) + (Gg * Gu).T)
            lam_kr = max(0.0, float(np.linalg.eigvalsh(H_kr)[-1])) * ((1.0 + 1e-12) ** 2)
            eps_prune = R_tilde_sq * op_Cd_P * math.sqrt(lam_kr)
        else:
            # 3-spectral-norm closed-form upper bound (`SP4`) for huge `|P| > 2048` to stay fast!
            op_Wg_P = float(np.linalg.norm(Wg_P, ord=2)) * (1.0 + 1e-12)
            op_Wu_P = float(np.linalg.norm(Wu_P, ord=2)) * (1.0 + 1e-12)
            eps_prune = R_tilde_sq * op_Cd_P * op_Wg_P * op_Wu_P
    else:
        eps_prune = 0.0

    Wg_K = Wg_abs[kept_idx]  # (k_keep, D)
    Wu_K = Wu_abs[kept_idx]  # (k_keep, D)
    Cd_K = C_down[:, kept_idx]  # (num_classes, k_keep)

    # Step 3: Extract top-`r` right singular basis `Q` of `[Wg_K; Wu_K]` (`ENS21-ENS22`)
    M_stack = np.vstack([Wg_K, Wu_K])  # (2 * k_keep, D)
    _U_svd, svals, Vt_svd = np.linalg.svd(M_stack, full_matrices=False)
    Q_basis = Vt_svd[:r].copy()  # (r, D) orthonormal rows!

    Wg_Q = Wg_K @ Q_basis.T  # (k_keep, r)
    Wu_Q = Wu_K @ Q_basis.T  # (k_keep, r)
    Wg_perp = Wg_K - (Wg_Q @ Q_basis)  # (k_keep, D) residual on `V_read^perp`
    Wu_perp = Wu_K - (Wu_Q @ Q_basis)  # (k_keep, D) residual on `V_read^perp`

    # Analytical global-in-`x` `ENS22` subspace truncation bound (`||x_tilde||_2 <= sqrt(D)`):
    # `|g1_i| <= sqrt(D) ||wg_i||_2`, `|u1_i - u2_i| <= sqrt(D) ||wu_perp_i||_2`,
    # `|g1_i - g2_i| <= sqrt(D) ||wg_perp_i||_2`, `|u2_i| <= sqrt(D) ||wu_Q_i||_2`
    op_Cd_K = float(np.linalg.norm(Cd_K, ord=2)) * (1.0 + 1e-12)
    row_bound_vec = float(D) * (
        np.linalg.norm(Wg_K, axis=1) * np.linalg.norm(Wu_perp, axis=1)
        + 2.0 * np.linalg.norm(Wg_perp, axis=1) * np.linalg.norm(Wu_Q, axis=1)
    )
    eps_svd = float(op_Cd_K * np.linalg.norm(row_bound_vec))

    # Step 4: Build `(r + 1)`-wide standard `RMSNorm` + `Binary32` `SwiGLU` + `kappa = 1` readout (`ENS21`)
    ratio = float(D) / float(r + 1)
    eps_comp = ratio * float(rms_eps)
    gain_comp = math.sqrt(ratio)

    Wg_micro = np.hstack([Wg_Q, np.zeros((k_keep, 1), dtype=np.float64)]).astype(np.float32)
    Wu_micro = np.hstack([Wu_Q, np.zeros((k_keep, 1), dtype=np.float64)]).astype(np.float32)

    # Bound maximum hidden activation coordinate `|act_i| <= D * max_i (||wg_Q_i|| * ||wu_Q_i||)`
    max_act_B = max(
        1.0,
        float(D) * float(np.max(np.linalg.norm(Wg_Q, axis=1) * np.linalg.norm(Wu_Q, axis=1)) + 1e-6),
    )
    head_mat = materialize_optimal_b32_classifier(Cd_K, b_c, box_bound_B=max_act_B)
    clf_b32 = head_mat["classifier"]

    # Include `Binary32` quantization drift of `(Wg_micro, Wu_micro)` + readout tree envelope
    dq_gu = float(
        max(
            np.max(np.abs(Wg_micro.astype(np.float64)[:, :r] - Wg_Q)),
            np.max(np.abs(Wu_micro.astype(np.float64)[:, :r] - Wu_Q)),
        )
    )
    eps_b32_hidden = float(
        op_Cd_K
        * float(D)
        * math.sqrt(float(r + 1))
        * dq_gu
        * float(np.linalg.norm(np.linalg.norm(Wg_Q, axis=1) + 2.0 * np.linalg.norm(Wu_Q, axis=1)))
        + 16.0 * U_FP32 * op_Cd_K * max_act_B * math.sqrt(float(k_keep))
    )
    eps_b32 = float(head_mat["error_envelope_fp32"] + eps_b32_hidden)
    eps_total = float(eps_prune + eps_svd + eps_b32)

    micronet = StandaloneBinary32SubcircuitMicroNet(
        Q_basis=Q_basis,
        ambient_dim_D=D,
        subspace_rank_r=r,
        rms_eps_comp_b32=eps_comp,
        rms_gain_comp_b32=gain_comp,
        W_gate_micro_b32=Wg_micro,
        W_up_micro_b32=Wu_micro,
        readout_clf_b32=clf_b32,
    )

    def forward_source_full(x: np.ndarray) -> np.ndarray:
        xv = np.asarray(x, dtype=np.float64).ravel()
        rms = math.sqrt(float(rms_eps) + float(np.dot(xv, xv)) / float(D))
        xn = (xv / rms) * gamma
        act = _silu_f64(Wg @ xn) * (Wu @ xn)
        return C_down @ act + b_c

    orig_params = int(gamma.size + Wg.size + Wu.size + Wd.size + U_c.size + b_c.size)
    # Standalone micro-net parameters (excluding input basis adapter `Q` vs including `Q`):
    core_micro_params = int(
        (r + 1) + Wg_micro.size + Wu_micro.size + clf_b32.W_pos_b32.size + clf_b32.W_neg_b32.size + 2 * b_c.size
    )

    result: dict[str, Any] = {
        "status": "DISTILLED_B32_MICRONET",
        "micronet": micronet,
        "forward_source_full": forward_source_full,
        "ambient_dim_D": D,
        "micro_dim_r_plus_1": r + 1,
        "orig_neurons": k_tot,
        "kept_neurons": k_keep,
        "eps_prune": eps_prune,
        "eps_svd": eps_svd,
        "eps_b32": eps_b32,
        "eps_total_3term": eps_total,
        "singular_value_energy_captured": float(np.sum(svals[:r] ** 2) / max(float(np.sum(svals**2)), 1e-30)),
        "orig_params": orig_params,
        "core_micro_params": core_micro_params,
        "core_compression_ratio": float(orig_params) / float(core_micro_params),
        "max_branch_kappa_err": float(head_mat["max_branch_kappa_err"]),
    }

    # Optional `ENS23` `BallCover` + Cold-Read Cech-Nerve Betti Certification
    if cover_centers is not None and cover_radii is not None and cover_labels is not None:
        centers = np.atleast_2d(np.asarray(cover_centers, dtype=np.float64))
        radii = np.asarray(cover_radii, dtype=np.float64).ravel()
        labels = [int(y) for y in cover_labels]
        n_balls = centers.shape[0]
        _require(radii.shape == (n_balls,) and len(labels) == n_balls, "Cover shape mismatch")

        # Compute local Lipschitz `L_s` of `forward_source_full` on the cover
        op_Wg_all = float(np.linalg.norm(Wg_abs, ord=2))
        op_Wu_all = float(np.linalg.norm(Wu_abs, ord=2))
        op_Cd_all = float(np.linalg.norm(C_down, ord=2))
        min_center_clear = min(
            max(float(np.linalg.norm(centers[i])) - float(radii[i]), math.sqrt(float(D) * rms_eps))
            for i in range(n_balls)
        )
        L_rms = (2.0 * math.sqrt(float(D))) / min_center_clear
        L_src = float(3.0 * math.sqrt(float(D)) * op_Cd_all * op_Wg_all * op_Wu_all * L_rms)

        slacks: list[float] = []
        for i in range(n_balls):
            sc = forward_source_full(centers[i])
            yi = labels[i]
            riv = [sc[c] for c in range(num_classes) if c != yi]
            slacks.append(float(sc[yi] - max(riv)) - 2.0 * L_src * float(radii[i]))
        eta_star = min(slacks)
        certified = (2.0 * eps_total) < eta_star
        result["cover_eta_star"] = eta_star
        result["cover_certified_3term"] = bool(certified)

        # Cold-read Cech nerve homology on projected 2-D active coordinates (`Q[:2]`) for Betti verification (`ENS23b`)
        proj_dim = min(2, r)
        c_proj = centers @ Q_basis[:proj_dim].T
        lo_boxes = c_proj - radii[:, None] / math.sqrt(float(proj_dim))
        hi_boxes = c_proj + radii[:, None] / math.sqrt(float(proj_dim))
        micro_labels = [int(np.argmax(micronet.forward_micro_b32(centers[i]))) for i in range(n_balls)]
        src_labels = [int(np.argmax(forward_source_full(centers[i]))) for i in range(n_balls)]

        betti_src: dict[int, tuple[int, ...]] = {}
        betti_micro: dict[int, tuple[int, ...]] = {}
        for y_cls in sorted(set(labels)):
            idx_s = [i for i, y in enumerate(src_labels) if y == y_cls]
            idx_m = [i for i, y in enumerate(micro_labels) if y == y_cls]
            if idx_s:
                ns = cech_nerve_from_boxes(lo_boxes[idx_s], hi_boxes[idx_s], max_degree=2)
                betti_src[y_cls] = tuple(certify_cech_nerve_homology(ns, max_degree=2).betti_numbers)
            if idx_m:
                nm = cech_nerve_from_boxes(lo_boxes[idx_m], hi_boxes[idx_m], max_degree=2)
                betti_micro[y_cls] = tuple(certify_cech_nerve_homology(nm, max_degree=2).betti_numbers)

        result["betti_source"] = betti_src
        result["betti_micronet"] = betti_micro
        result["betti_identical"] = betti_src == betti_micro

        if certified and result["betti_identical"]:
            verdict = decide(
                kind="native-class-enclosure",
                theorem="AlgebraicInference.Compilers.SubcircuitMicroNetDistillation.subcircuit_micronet_three_term_isCertifiedCover",
                emitted={
                    "net_clearance": Fraction(eta_star - 2.0 * eps_total),
                    "betti_mismatch": Fraction(0),
                },
                claims=(
                    ("three-term margin budget positive", "net_clearance", ">", 0),
                    ("Cech nerve Betti mismatch zero", "betti_mismatch", "==", 0),
                ),
            )
            c_ref = DS.ref_verdict("c-micronet-3term", verdict, establishes="sufficient", role="subcircuit-distillation")
            ds_row = DS.entry(
                name="distilled-subcircuit-b32-micronet",
                kind="subcircuit-micronet-distillation",
                grain="functional",
                partition="pythagorean-rmsnorm-khatri-rao",
                subject={"ambient_dim": D, "micro_dim": r + 1, "kept_neurons": k_keep},
                source={"domain": "certified-ball-cover", "semantics": "IEEE-754 binary32"},
                admission={
                    "grade": "sufficient",
                    "statement": "Three-term (prune + SVD + Binary32) certified cover (subcircuit_micronet_three_term_isCertifiedCover) & direct projected Cech Betti match.",
                    "certificates": ["c-micronet-3term"],
                    "refusal_meaning": "Three-term error envelope exceeded coverStabilityRadius / 2.",
                },
                observable_state=[
                    {
                        "consumer_class": "argmax-winner",
                        "consumer_kind": "choice",
                        "required_state": "compressed-rmsnorm-vec-and-kept-neurons",
                        "grade": "sufficient",
                        "certificates": ["c-micronet-3term"],
                    }
                ],
                update_law={"kind": "static", "statement": "Standard (r+1)-wide RMSNorm + SwiGLU + kappa=1 Binary32 tree."},
                future_contract={"statement": "Preserves contrast winner & Cech Betti numbers on cover.", "scope": "single-block"},
                certificates=[c_ref],
                arithmetic={"semantics": "binary32-rne"},
                nonclaims=["Approximates discarded orthogonal singular tail within eps_svd rather than exact zero when sigma_{r+1} > 0."],
                provenance={
                    "producer": "real_subcircuit_micronet",
                    "owner": "algebraic_inference.compilers.real_subcircuit_micronet",
                    "date": "2026-12-03",
                },
            )
            ds_verdict = DS.validate(ds_row)
            _require(ds_verdict.holds, f"Micro-net datasheet validation failed: {ds_verdict.notes}")
            result["status"] = "CERTIFIED_B32_SUBCIRCUIT_MICRONET"
            result["certificate"] = verdict
            result["datasheet"] = ds_row

    return result


def distill_hf_safetensors_layer_subcircuit(
    model_dir: str | Path,
    *,
    layer_idx: int = 0,
    contrast_token_pairs: Sequence[tuple[int, int]] = ((10, 20), (30, 40), (50, 60)),
    keep_neurons: int = 64,
    subspace_rank_r: int = 16,
) -> dict[str, Any]:
    """Read a real Llama/Qwen-family `.safetensors` layer read-only and distill a contrast subcircuit (`ENS21-ENS24`)."""
    root = Path(model_dir)
    cfg_path = root / "config.json"
    rms_eps = 1e-5
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        rms_eps = float(cfg.get("rms_norm_eps", 1e-5))

    reader = PureSafetensorsReader(root)
    pfx = f"model.layers.{int(layer_idx)}"
    gamma = reader.get_tensor(f"{pfx}.post_attention_layernorm.weight")
    Wg = reader.get_tensor(f"{pfx}.mlp.gate_proj.weight")
    Wu = reader.get_tensor(f"{pfx}.mlp.up_proj.weight")
    Wd = reader.get_tensor(f"{pfx}.mlp.down_proj.weight")

    head_name = "lm_head.weight" if "lm_head.weight" in reader.shard_map else "model.embed_tokens.weight"
    flat_ids = sorted({int(t) for pair in contrast_token_pairs for t in pair})
    id_to_pos = {tid: pos for pos, tid in enumerate(flat_ids)}
    fetched_rows = reader.get_rows(head_name, flat_ids)
    contrast_rows = np.stack(
        [fetched_rows[id_to_pos[int(a)]] - fetched_rows[id_to_pos[int(b)]] for a, b in contrast_token_pairs],
        axis=0,
    )

    return distill_subcircuit_to_b32_micronet(
        gamma,
        Wg,
        Wu,
        Wd,
        contrast_rows,
        rms_eps=rms_eps,
        keep_neurons=keep_neurons,
        subspace_rank_r=subspace_rank_r,
    )
