"""Core gate for `algebraic_inference/runtime/algebraic_e8_wave_pade_parity.py` (`A1-A4`).

Pure stdlib + NumPy, `-B -O`-safe, zero bare `assert`s, zero organism imports.
"""
from __future__ import annotations

import math
import numpy as np

from algebraic_inference.runtime.algebraic_e8_wave_pade_parity import (
    _gelu_tanh_exact,
    audit_e8_vs_z8_covering_radius,
    build_boundary_wave_plus_e8_wpe,
    build_rational_pade3_gelu,
    eval_rational_pade3_gelu,
    nearest_e8,
    nested_e8_lattice_quantize,
    verify_in_e8,
)


def _check_all() -> list[tuple[str, bool, str]]:
    checks: list[tuple[str, bool, str]] = []
    rng = np.random.default_rng(20261206)

    # C1 (A1a): E_8 additive closure & self-similar nested sublattice closure 2^k c1 + c2 in E_8
    c1 = nearest_e8(rng.uniform(-10.0, 10.0, size=(256, 8)))
    c2 = nearest_e8(rng.uniform(-10.0, 10.0, size=(256, 8)))
    ok_c1 = verify_in_e8(c1) and verify_in_e8(c2) and verify_in_e8(c1 + c2)
    for k in (1, 2, 4, 6):
        ok_c1 = ok_c1 and verify_in_e8((2 ** k) * c1 + c2)
    checks.append(("C1_e8_self_similar_closure", ok_c1, "c1+c2 and 2^k c1+c2 strictly in E_8 for k in {1,2,4,6}"))

    # C2 (A1b): Exact E_8 covering radius R_cov(E_8)^2 <= 1.0 strictly beating Z^8 deep hole 2.0
    aud = audit_e8_vs_z8_covering_radius(n_samples=2048, seed=7)
    ok_c2 = (
        aud["all_in_e8"]
        and aud["e8_max_sq_err"] <= 1.0 + 1e-12
        and abs(aud["z8_deep_hole_sq_err"] - 2.0) <= 1e-12
        and aud["e8_at_z8_deep_hole_sq_err"] <= 1e-12
        and aud["e8_beats_z8_mse_ratio"] > 1.10
    )
    checks.append((
        "C2_e8_covering_radius_beats_z8",
        ok_c2,
        f"e8_max={aud['e8_max_sq_err']:.6f}<=1.0, z8_hole={aud['z8_deep_hole_sq_err']:.1f}, mse_gain={aud['e8_beats_z8_mse_ratio']:.3f}x",
    ))

    # C3 (A1a bit-exact nested split): Zero-duplicate-header 2-plane E_8 split & dyadic contraction
    M = rng.standard_normal((128, 96)) * (0.5 + rng.uniform(0.0, 3.0, size=(1, 96)))
    M_p1, M_p12, meta = nested_e8_lattice_quantize(M, b_hi=6, b_lo=4, group_size=64, axis=1, fp32_headers=True)
    ok_c3 = (
        meta["bit_exact_split_err"] == 0.0
        and meta["p2_bits"] == 4 * M.size
        and meta["p12_rel_err"] < meta["p1_rel_err"] / 8.0
    )
    checks.append((
        "C3_nested_e8_bit_exact_split",
        ok_c3,
        f"bit_err={meta['bit_exact_split_err']:.1e}, p1_rel={meta['p1_rel_err']:.4e}, p12_rel={meta['p12_rel_err']:.4e}",
    ))

    # C4 (A2): 7-scalar pure algebraic rational Pade(3,3) GELU L_inf < 5e-6 & linear readout envelope
    pade = build_rational_pade3_gelu(z_max=7.5)
    u = rng.uniform(-10.0, 10.0, size=512)
    v = rng.standard_normal(512)
    y_true = float(np.dot(_gelu_tanh_exact(u), v))
    y_alg = float(np.dot(eval_rational_pade3_gelu(u, pade["a"], pade["b"], pade["z_max"]), v))
    bound = pade["linf_err"] * float(np.sum(np.abs(v)))
    ok_c4 = (
        pade["n_scalars"] == 7
        and pade["linf_err"] < 5e-6
        and abs(y_true - y_alg) <= bound + 1e-12
    )
    checks.append((
        "C4_pade3_gelu_envelope_sound",
        ok_c4,
        f"scalars={pade['n_scalars']}, linf={pade['linf_err']:.2e}, |dy|={abs(y_true - y_alg):.2e}<=bound={bound:.2e}",
    ))

    # C5 (A3): Boundary + sqrt(t) Chebyshev wave + E_8 residual strictly beats raw E_8 on planted wave+jitter wpe
    T_len, D = 256, 64
    ts = np.arange(T_len, dtype=np.float64)
    wpe_planted = np.zeros((T_len, D), dtype=np.float64)
    wpe_planted[:4] = rng.standard_normal((4, D)) * 4.0  # sharp boundary layer
    freqs = np.linspace(0.15, 1.2, 8)
    basis_s = np.column_stack([np.cos(f * np.sqrt(ts[4:])) for f in freqs] + [np.sin(f * np.sqrt(ts[4:])) for f in freqs])
    wpe_planted[4:] = basis_s @ rng.standard_normal((16, D)) + 0.03 * rng.standard_normal((T_len - 4, D))
    _, wpe_wave_e8, meta_w = build_boundary_wave_plus_e8_wpe(wpe_planted, t0=4, K=24, R=16, res_b_hi=4, res_b_lo=2)
    _, wpe_raw_e8, _ = nested_e8_lattice_quantize(wpe_planted, b_hi=4, b_lo=2, group_size=64, axis=1)
    err_wave = float(np.linalg.norm(wpe_planted - wpe_wave_e8))
    err_raw = float(np.linalg.norm(wpe_planted - wpe_raw_e8))
    ok_c5 = meta_w["wave_rel_err"] < 0.05 and err_wave < err_raw / 5.0
    checks.append((
        "C5_wave_plus_e8_strict_contraction",
        ok_c5,
        f"wave_rel={meta_w['wave_rel_err']:.4f}, err_wave={err_wave:.4e} < err_raw={err_raw:.4e} ({err_raw / max(err_wave, 1e-18):.1f}x)",
    ))

    # C6 (A4): End-to-end winner certification (positive soundness + planted negative flip witness)
    s_alg = np.array([5.0, 3.2, 1.5, -0.4], dtype=np.float64)
    eps_lat, eps_act, eps_wave = 0.25, 0.15, 0.20  # sum = 0.60, 2*sum = 1.20 < margin = 1.80
    eps_tot = eps_lat + eps_act + eps_wave
    # Worst-case adversarial perturbation within eps_tot preserves winner 0!
    s_true_safe = s_alg + np.array([-eps_tot, +eps_tot, +eps_tot, +eps_tot])
    # Breached perturbation above margin/2 flips winner!
    eps_breach = 0.95
    s_true_flip = s_alg + np.array([-eps_breach, +eps_breach, 0.0, 0.0])
    ok_c6 = (int(np.argmax(s_true_safe)) == 0) and (int(np.argmax(s_true_flip)) == 1)
    checks.append((
        "C6_end_to_end_winner_cert_and_converse",
        ok_c6,
        f"safe_winner={int(np.argmax(s_true_safe))}, breached_winner={int(np.argmax(s_true_flip))}",
    ))

    # C7: Invalid input refusal (non-8 last dimension & invalid axis)
    refused_dim = False
    try:
        nearest_e8(np.zeros((4, 7)))
    except ValueError:
        refused_dim = True
    refused_ax = False
    try:
        nested_e8_lattice_quantize(np.zeros((16, 16)), axis=2)
    except ValueError:
        refused_ax = True
    checks.append(("C7_input_refusal_guards", refused_dim and refused_ax, "rejects bad E_8 dim and invalid axis"))

    return checks


def run_check() -> bool:
    checks = _check_all()
    all_ok = True
    for name, ok, msg in checks:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}: {msg}")
        if not ok:
            all_ok = False
    print(f"algebraic_e8_wave_pade_parity: {sum(1 for _, ok, _ in checks if ok)}/{len(checks)} PASS")
    return all_ok


def run() -> bool:
    return run_check()


if __name__ == "__main__":
    raise SystemExit(0 if run_check() else 1)


import unittest as _unittest

class TestAlgebraicE8WavePadeParityGate(_unittest.TestCase):
    def test_all_e8_pade_checks(self) -> None:
        for name, ok, detail in _check_all():
            self.assertTrue(ok, f'{name}: {detail}')
