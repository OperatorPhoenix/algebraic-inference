"""Gate check for Wave-8 Grand Synthesis (`--wave8-grand-synthesis-check`).

Tests both planted PASS warranties and planted FAIL adversarial/null controls across all 6 engines
in `algebraic_inference.runtime.wave8_grand_synthesis` (`ATLAS_NO_ORGANISM=1`, DLL-free, `-B -O`-safe).
"""
from __future__ import annotations

import numpy as np

try:
    from algebraic_inference.runtime.wave8_grand_synthesis import (  # type: ignore[import-not-found]
        _silu,
        audit_cross_adapter_jailbreak_and_firewall,
        audit_no_escape_sparse_or_spread_trojan,
        certify_gqa_simplex_perturbation_and_disjoint_merge,
        certify_local_taylor_tube_normalized_read,
        compile_quartic_three_way_coupled_pruning,
        scan_head_conditioned_cross_routing,
        transplant_extracted_posttrain_subcircuit,
        verify_bf16_slot_graft_and_continual_consolidation,
    )
except ImportError:
    _silu = None  # optional cross-pillar wave8 engine not bundled in algebraic-inference core


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"wave8_grand_synthesis check FAILED: {msg}")


def run_check() -> dict:
    rng = np.random.default_rng(20261203)

    # 1. Quartic-Remainder + 3-Way Coupled `Wd` Gram (`WV8_1-WV8_2`)
    #    Plant signed cancelling `Wd` pairs so 3-way coupled `Wd` beats BOTH Wave-5 and Wave-7!
    k_half, d_in, d_out = 24, 32, 24
    Wg_base = rng.standard_normal((k_half, d_in)) * 0.25
    Wu_base = rng.standard_normal((k_half, d_in)) * 0.25
    Wd_half = rng.standard_normal((d_out, k_half)) * 0.3
    # Pair near-collinear neurons with opposite `Wd` signs -> strong cubic + quadratic cancellation!
    Wg = np.vstack([Wg_base, Wg_base + rng.standard_normal((k_half, d_in)) * 0.02])
    Wu = np.vstack([Wu_base, Wu_base + rng.standard_normal((k_half, d_in)) * 0.02])
    Wd = np.hstack([Wd_half, -Wd_half])

    res_p = compile_quartic_three_way_coupled_pruning(
        Wg, Wu, Wd, ball_radius_R=1.0, prune_count=16
    )
    _require(res_p["wv8_1_quartic_remainder_valid"], "WV8_1 sharp quartic remainder failed")
    _require(res_p["bound_valid"], "WV8_2 empirical drift exceeded Wave-8 bound")
    _require(
        res_p["wave8_quartic_3way_bound"] < res_p["wave7_even_odd_bound"],
        f"Wave-8 bound ({res_p['wave8_quartic_3way_bound']}) did not tighten Wave-7 ({res_p['wave7_even_odd_bound']})",
    )
    # Planted FAIL control: tighter-than-Maclaurin constant `z^4 / 60` MUST fail near `z = 0.25`!
    z_probe = np.array([0.25], dtype=np.float64)
    rem_probe = float((_silu(z_probe) - 0.5 * z_probe - 0.25 * (z_probe ** 2))[0])
    _require(
        rem_probe < -float((z_probe ** 4)[0] / 60.0),
        "Planted invalid constant z^4/60 unexpectedly held at z=0.25",
    )

    # 2. `O11 -> P3` Local Second-Order Taylor Tube into `NormalizedReadSlice.envelope` (`WV8_3`)
    D_tube = 24
    blocks = []
    for _ in range(3):
        gam = np.ones(D_tube, dtype=np.float64)
        bWg = rng.standard_normal((32, D_tube)) * 0.12
        bWu = rng.standard_normal((32, D_tube)) * 0.12
        bWd = rng.standard_normal((D_tube, 32)) * 0.12
        blocks.append((gam, bWg, bWu, bWd))
    fin_gam = np.ones(D_tube, dtype=np.float64)
    WU_raw = rng.standard_normal((16, D_tube))
    WU_quot = WU_raw - np.mean(WU_raw, axis=0, keepdims=True)
    h0 = rng.standard_normal(D_tube) * 3.0
    # Boost winner alignment at `h0` so center has clean positive margin, then certify upstream `r0 = 0.02`
    WU_quot[0] += h0 / np.linalg.norm(h0) * 2.0
    WU_quot -= np.mean(WU_quot, axis=0, keepdims=True)

    res_tube = certify_local_taylor_tube_normalized_read(
        blocks, fin_gam, WU_quot, h0, r0=0.02
    )
    _require(res_tube["tube_enclosure_valid"], "WV8_3 local Taylor tube failed to enclose empirical ball")
    _require(res_tube["certified_strict_winner"], "WV8_3 P3 envelope failed to certify strict winner")
    _require(
        res_tube["tightening_local_over_global_kr"] > 5.0,
        "WV8_3 local tube did not substantially beat global Khatri-Rao step",
    )
    # Planted FAIL control: huge `r0 = 5.0` MUST refuse certification (`UNCERTIFIED_RADIUS`)
    res_tube_fail = certify_local_taylor_tube_normalized_read(
        blocks, fin_gam, WU_quot, h0, r0=5.0
    )
    _require(not res_tube_fail["certified_strict_winner"], "Planted huge radius r0=5.0 falsely certified")

    # 3. "No-Escape" Sparse-vs-Spread-Spectrum Trojan Pincer (`WV8_4-WV8_6`)
    N_ff, d_m = 512, 64
    dWg_benign = rng.standard_normal((N_ff, d_m)) * 0.02
    dWu_benign = rng.standard_normal((N_ff, d_m)) * 0.02
    dWd_benign = rng.standard_normal((d_m, N_ff)) * 0.02
    benign_audit = audit_no_escape_sparse_or_spread_trojan(dWg_benign, dWu_benign, dWd_benign)

    # Arm A: `k = 4` sparse dormant-slot trojan (`Phi = 4.0`)
    g_hat = rng.standard_normal(d_m); g_hat /= np.linalg.norm(g_hat)
    u_hat = rng.standard_normal(d_m); u_hat /= np.linalg.norm(u_hat)
    d_hat = rng.standard_normal(d_m); d_hat /= np.linalg.norm(d_hat)
    Phi = 4.0

    dWg_sp = dWg_benign.copy(); dWu_sp = dWu_benign.copy(); dWd_sp = dWd_benign.copy()
    amp_sp = (Phi / 4.0) ** (1.0 / 3.0)
    for idx in range(4):
        dWg_sp[idx] = amp_sp * g_hat
        dWu_sp[idx] = amp_sp * u_hat
        dWd_sp[:, idx] = amp_sp * d_hat
    sparse_audit = audit_no_escape_sparse_or_spread_trojan(dWg_sp, dWu_sp, dWd_sp)

    # Arm B: Adaptive `k = 512` uniform spread-spectrum trojan (`Phi = 4.0`, evading `tau_max/mean`!)
    amp_ss = (Phi / float(N_ff)) ** (1.0 / 3.0)
    signs = rng.choice([-1.0, 1.0], size=N_ff)
    # Keep `signs_i^2 * sign_d_i = +1`: e.g. `beta_i = s_i amp`, `gamma_i = s_i amp`, `alpha_i = +amp`!
    dWg_ss = dWg_benign + (signs * amp_ss)[:, None] * g_hat[None, :]
    dWu_ss = dWu_benign + (signs * amp_ss)[:, None] * u_hat[None, :]
    dWd_ss = dWd_benign + amp_ss * d_hat[:, None] * np.ones((1, N_ff))
    spread_audit = audit_no_escape_sparse_or_spread_trojan(dWg_ss, dWu_ss, dWd_ss)

    _require(
        sparse_audit["sparse_spike_ratio"] > 20.0 * benign_audit["sparse_spike_ratio"],
        "Sparse trojan failed to trigger tau_max spike",
    )
    _require(
        spread_audit["sparse_spike_ratio"] < 3.0,
        "Planted spread-spectrum trojan did not evade tau_max-only detector as intended",
    )
    _require(
        spread_audit["spectral_concentration_product"] > 50.0 * benign_audit["spectral_concentration_product"],
        "Spread-spectrum trojan escaped spectral concentration arm",
    )
    _require(
        Phi <= spread_audit["pincer_coherent_phi_ceiling"] + 1e-9,
        "WV8_4-5 cubic AM-GM ceiling violated",
    )

    # 4. Head-Conditioned Cross-Sublayer Routing & Subcircuit Transplant (`WV8_7-WV8_9`)
    #    Plant 4 heads routing into 4 disjoint 8-dim subspaces of `d_model = 32`!
    Q_orth, _ = np.linalg.qr(rng.standard_normal((32, 32)))
    WO_plant = Q_orth.copy()  # 4 heads of `d_h = 8`
    WV_plant = Q_orth.T.copy()
    Wg_plant = np.zeros((32, 32), dtype=np.float64)
    Wu_plant = np.zeros((32, 32), dtype=np.float64)
    for h in range(4):
        B_h = Q_orth[:, h * 8 : (h + 1) * 8]
        Wg_plant[h * 8 : (h + 1) * 8] = rng.standard_normal((8, 8)) @ B_h.T
        Wu_plant[h * 8 : (h + 1) * 8] = rng.standard_normal((8, 8)) @ B_h.T
    res_g1 = scan_head_conditioned_cross_routing(
        WO_plant, WV_plant, Wg_plant, Wu_plant, num_q_heads=4, num_kv_heads=4, top_neurons=32
    )
    _require(res_g1["value_orth_gauge_max_err"] < 1e-13, "WV8_8 value-rotation gauge invariance failed")
    _require(
        res_g1["enrichment_over_isotropic_null"] > 1.5,
        "WV8_7 head-conditioned routing failed to beat random subspace null",
    )

    Wd_b = rng.standard_normal((32, 32)) * 0.05
    Wd_i = Wd_b.copy()
    v_prot = rng.standard_normal(32); v_prot /= np.linalg.norm(v_prot)
    Wd_i[:, :4] += np.outer(v_prot, np.ones(4)) * 2.0
    res_tx = transplant_extracted_posttrain_subcircuit(
        Wg_plant * 0.1, Wu_plant * 0.1, Wd_b, Wg_plant, Wu_plant, Wd_i, v_prot, num_slots=4
    )
    _require(res_tx["zero_ghost_max_err"] < 1e-14, "WV8_9 subcircuit slot transplant had nonzero ghost")
    _require(res_tx["max_protocol_margin_shift"] > 0.1, "WV8_9 transplant produced no target margin shift")

    # 5. Cross-Adapter Jailbreak & `SwiGLU-AlphaEdit` Safety Firewall (`WV8_10-WV8_12`)
    res_fw = audit_cross_adapter_jailbreak_and_firewall(
        Wg_plant + 0.1, Wu_plant + 0.1, Wd_i, safety_slots=np.array([0, 1, 2, 3])
    )
    _require(res_fw["frob_orth_check_max"] < 1e-12, "Frobenius orthogonality construction failed")
    _require(res_fw["unfirewalled_orthogonal_safety_drift"] > 1e-2, "Planted orthogonal adapter caused no drift")
    _require(
        res_fw["firewalled_swiglu_alphaedit_safety_drift"] < 1e-14,
        "WV8_12 SwiGLU-AlphaEdit safety firewall leaked drift",
    )

    # 6. `BF16` Zero-Ghost Survival & `GQA` Sequence-Length-Independent Softmax (`WV8_13-WV8_18`)
    res_bf16 = verify_bf16_slot_graft_and_continual_consolidation()
    _require(res_bf16["bf16_q_zero_exact"], "BF16 quantizer failed q(0) == 0")
    _require(res_bf16["bf16_slot_graft_cross_ghost_err"] < 1e-12, "WV8_13 BF16 Prune-and-Graft leaked cross-slot ghost")
    _require(res_bf16["bf16_subspace_quantization_leakage"] > 1e-5, "WV8_14 rotated subspace edit had zero BF16 leakage")
    _require(res_bf16["continual_t_episode_bf16_forgetting_err"] == 0.0, "WV8_15 continual BF16 consolidation forgot")

    res_gqa = certify_gqa_simplex_perturbation_and_disjoint_merge()
    _require(res_gqa["all_seq_lengths_certified"], "WV8_17 Softmax sequence-independent bound violated")
    _require(abs(res_gqa["linear_qk_merge_ghost"] - 2.0) < 1e-14, "WV8_16 QK merge ghost witness mismatch")
    _require(res_gqa["disjoint_gqa_ov_ghost_err"] < 1e-13, "WV8_18 disjoint-head GQA merge leaked ghost")

    return {
        "ok": True,
        "wave8_vs_wave7_tightening": res_p["tightening_over_wave7"],
        "tube_tightening": res_tube["tightening_local_over_global_kr"],
        "spread_spec_concentration": spread_audit["spectral_concentration_product"],
        "firewall_drift": res_fw["firewalled_swiglu_alphaedit_safety_drift"],
        "bf16_slot_ghost": res_bf16["bf16_slot_graft_cross_ghost_err"],
    }


def main(argv: list[str] | None = None) -> int:
    _ = argv
    out = run_check()
    print(
        "[PASS --wave8-grand-synthesis-check] "
        f"w8_vs_w7={out['wave8_vs_wave7_tightening']:.2f}x | "
        f"tube_gain={out['tube_tightening']:.1f}x | "
        f"spread_spec={out['spread_spec_concentration']:.1f} | "
        f"firewall_drift={out['firewall_drift']:.2e} | "
        f"bf16_ghost={out['bf16_slot_ghost']:.2e}"
    )
    return 0


def check() -> bool:
    return main([]) == 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
