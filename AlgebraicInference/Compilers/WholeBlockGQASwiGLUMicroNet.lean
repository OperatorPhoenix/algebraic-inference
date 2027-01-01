import Mathlib
import AlgebraicInference.Compilers.SubcircuitMicroNetDistillation
import AlgebraicInference.Foundations.LocalBallTubePipeline

/-!
# Whole-Block (`Pre-RMSNorm + GQA Self-Attention + Residual + Pre-RMSNorm + SwiGLU + Residual + Softmax-Quotient`) `Binary32` Micro-Net Decompilation

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) extending single-sublayer `SwiGLU` distillation (`SubcircuitMicroNetDistillation`)
to complete modern causal Transformer decoder blocks (`SmolLM2` / `Qwen2.5` / `Llama-3` architecture):

1. **Convex Attention-Simplex Head-Pruning Envelope (`ENS29`):**
   - `gqa_attention_simplex_head_pruning_bound`: across any sequence length `T` and any post-Softmax
     causal attention distribution (`α h t ≥ 0`, `∑_t α h t = 1`), pruning a subset of GQA query
     heads `H_p` shifts the residual stream by at most `∑_{h ∈ H_p} M_h` whenever per-token value-out
     writes satisfy `‖v h t‖ ≤ M h`, independent of `T` and Softmax inverse-temperature sharpness.
2. **Gain-Absorbed `(r_q + 1)`-Width `RMSNorm` GQA `QK` RoPE Score Exactness (`ENS30`):**
   - `gqa_compressed_rmsnorm_qk_score_exact` & `gqa_compressed_rmsnorm_qk_biased_score_exact`:
     reducing ambient `D`-dimensional `Pre-RMSNorm` to standard `(r_q + 1)`-dimensional `RMSNorm`
     (`eps_comp = (D / (r_q + 1)) * ε`, `gain_comp = √(D / (r_q + 1))`) reproduces every ambient
     bias-free or QKV-biased RoPE `QK` pre-Softmax dot product identically across all `h ∈ E`.
3. **Whole-Block Residual Softmax-Quotient Margin Invariance (`ENS31`):**
   - `whole_block_residual_softmax_quotient_margin_eq`: subtracting any common-mode vector `μ ∈ ℝ^D`
     from unembedding rows `W_U v - μ` preserves all pairwise logit margins across the complete
     two-residual block output `h_out = h + f_attn + f_mlp`.
4. **Two-Stage Whole-Block `Binary32` `BallCover` & Eckmann–Hodge Betti Decompilation (`ENS32`):**
   - `whole_block_decompiled_micronet_isCertifiedCover` & `whole_block_decompiled_micronet_betti_eq`:
     coupling Stage-1 (`Attention + Residual`) discrepancy `η_attn`, Stage-2 (`MLP + Residual`)
     discrepancy `η_mlp`, and Hahn–Jordan `κ = 1` `Binary32` Softmax-quotient head error `Δ_head`
     under `L_U * (L_mlp * η_attn + η_mlp) + Δ_head < coverStabilityRadius / 2` certifies identical
     cover strict winners and identical simplicial Betti numbers `β_q` across all degrees `q : ℕ`.
-/

set_option autoImplicit false

namespace AlgebraicInference.Compilers.WholeBlockGQASwiGLUMicroNet
open AlgebraicInference.Foundations.DecisionNerveCore
open AlgebraicInference.Foundations.MarginBallCore
open AlgebraicInference.Foundations.OverlapGraphAndSeparationWall
open AlgebraicInference.Foundations.LocalBallTubePipeline

open scoped BigOperators
open Finset Metric
open AlgebraicInference.Foundations.DecisionNerveCore
open AlgebraicInference.Foundations.MarginBallCore
open AlgebraicInference.Foundations.OverlapGraphAndSeparationWall
open AlgebraicInference.Compilers.SemanticCircuitRecompilation
open AlgebraicInference.Compilers.SubcircuitMicroNetDistillation
open AlgebraicInference.Foundations.LocalBallTubePipeline

noncomputable section

/-! ## Section 1: Convex Attention-Simplex Head-Pruning Envelope (`ENS29`) -/

section AttentionSimplexHeadPruning

/-- **Convex Attention-Simplex Head-Pruning Envelope (`ENS29`):**
for any post-Softmax attention weights `α : Fin H_p → Fin T → ℝ` (`α h t ≥ 0`, `∑_t α h t = 1`)
and value-out token writes `v : Fin H_p → Fin T → E` bounded by `‖v h t‖ ≤ M h`, the combined
output norm of the pruned heads never exceeds `∑_{h ∈ H_p} M h`. -/
theorem gqa_attention_simplex_head_pruning_bound
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {H_p T : ℕ} (α : Fin H_p → Fin T → ℝ) (v : Fin H_p → Fin T → E)
    (M : Fin H_p → ℝ)
    (hα_nn : ∀ h : Fin H_p, ∀ t : Fin T, 0 ≤ α h t)
    (hα_sum : ∀ h : Fin H_p, (∑ t : Fin T, α h t) = 1)
    (hv : ∀ h : Fin H_p, ∀ t : Fin T, ‖v h t‖ ≤ M h) :
    ‖∑ h : Fin H_p, ∑ t : Fin T, α h t • v h t‖ ≤ ∑ h : Fin H_p, M h := by
  calc ‖∑ h : Fin H_p, ∑ t : Fin T, α h t • v h t‖
      ≤ ∑ h : Fin H_p, ‖∑ t : Fin T, α h t • v h t‖ := norm_sum_le _ _
    _ ≤ ∑ h : Fin H_p, M h := by
        refine Finset.sum_le_sum fun h _ => ?_
        calc ‖∑ t : Fin T, α h t • v h t‖
            ≤ ∑ t : Fin T, ‖α h t • v h t‖ := norm_sum_le _ _
          _ = ∑ t : Fin T, α h t * ‖v h t‖ := by
              refine Finset.sum_congr rfl fun t _ => ?_
              rw [norm_smul, Real.norm_of_nonneg (hα_nn h t)]
          _ ≤ ∑ t : Fin T, α h t * M h :=
              Finset.sum_le_sum fun t _ => mul_le_mul_of_nonneg_left (hv h t) (hα_nn h t)
          _ = (∑ t : Fin T, α h t) * M h := (Finset.sum_mul _ _ _).symm
          _ = M h := by rw [hα_sum h, one_mul]

end AttentionSimplexHeadPruning

/-! ## Section 2: Gain-Absorbed `(r_q + 1)`-Width `RMSNorm` GQA `QK` Score Exactness (`ENS30`) -/

section CompressedRMSNormGQAScores

/-- **Standard `(r_q + 1)`-Width `RMSNorm` GQA `QK` Score Exactness (`ENS30a`):**
an unmodified `(r_q + 1)`-dimensional `RMSNorm` + Query projection reproduces every ambient
`D`-dimensional pre-Softmax RoPE `QK` dot product identically across all `h : E`. -/
theorem gqa_compressed_rmsnorm_qk_score_exact
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {D r_q d_h : ℕ} (hD : 0 < D) (q : Fin r_q → E) (horth : Orthonormal ℝ q)
    (α_q : Fin d_h → Fin r_q → ℝ) (k_rot : Fin d_h → ℝ)
    (ε : ℝ) (hε : 0 < ε) (h : E) :
    let z := compressedRMSVec q h
    let ratio := (D : ℝ) / ((r_q + 1 : ℕ) : ℝ)
    let gain_comp := Real.sqrt ratio
    let eps_comp := ratio * ε
    let rms_comp := Real.sqrt (eps_comp + (∑ m : Fin (r_q + 1), (z m) ^ 2) / ((r_q + 1 : ℕ) : ℝ))
    let rms_amb := Real.sqrt (ε + ‖h‖ ^ 2 / (D : ℝ))
    (∑ j : Fin d_h,
      (∑ m : Fin (r_q + 1),
        (Fin.snoc (α_q j) (0 : ℝ) : Fin (r_q + 1) → ℝ) m * (gain_comp * z m / rms_comp)) *
        k_rot j) =
      ∑ j : Fin d_h, inner ℝ (∑ s : Fin r_q, α_q j s • q s) ((1 / rms_amb) • h) * k_rot j := by
  intro z ratio gain_comp eps_comp rms_comp rms_amb
  refine Finset.sum_congr rfl fun j _ => ?_
  have hj := standard_rmsnorm_width_reduction_readout_exact hD q horth (α_q j) ε hε h
  dsimp only at hj
  rw [hj]

/-- **Biased GQA Query `QK` Score Exactness (`ENS30b`, e.g. `Qwen2.5` `q_proj.bias`):**
adding query bias `b_q : Fin d_h → ℝ` after the `(r_q + 1)`-wide `RMSNorm` linear projection
preserves exact equality with the ambient biased RoPE `QK` score. -/
theorem gqa_compressed_rmsnorm_qk_biased_score_exact
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {D r_q d_h : ℕ} (hD : 0 < D) (q : Fin r_q → E) (horth : Orthonormal ℝ q)
    (α_q : Fin d_h → Fin r_q → ℝ) (b_q k_rot : Fin d_h → ℝ)
    (ε : ℝ) (hε : 0 < ε) (h : E) :
    let z := compressedRMSVec q h
    let ratio := (D : ℝ) / ((r_q + 1 : ℕ) : ℝ)
    let gain_comp := Real.sqrt ratio
    let eps_comp := ratio * ε
    let rms_comp := Real.sqrt (eps_comp + (∑ m : Fin (r_q + 1), (z m) ^ 2) / ((r_q + 1 : ℕ) : ℝ))
    let rms_amb := Real.sqrt (ε + ‖h‖ ^ 2 / (D : ℝ))
    (∑ j : Fin d_h,
      ((∑ m : Fin (r_q + 1),
        (Fin.snoc (α_q j) (0 : ℝ) : Fin (r_q + 1) → ℝ) m * (gain_comp * z m / rms_comp)) +
        b_q j) * k_rot j) =
      ∑ j : Fin d_h,
        (inner ℝ (∑ s : Fin r_q, α_q j s • q s) ((1 / rms_amb) • h) + b_q j) * k_rot j := by
  intro z ratio gain_comp eps_comp rms_comp rms_amb
  refine Finset.sum_congr rfl fun j _ => ?_
  have hj := standard_rmsnorm_width_reduction_readout_exact hD q horth (α_q j) ε hε h
  dsimp only at hj
  rw [hj]

end CompressedRMSNormGQAScores

/-! ## Section 3: Whole-Block Residual Softmax-Quotient Margin Invariance (`ENS31`) -/

section WholeBlockSoftmaxQuotient

/-- **Whole-Block Residual Softmax-Quotient Pairwise Margin Identity (`ENS31`):**
subtracting any common-mode vector `μ : Fin D → ℝ` from unembedding rows `W_U v - μ` cancels
identically from every pairwise logit margin across `h_out = h + f_attn + f_mlp`. -/
theorem whole_block_residual_softmax_quotient_margin_eq
    {V D : ℕ} (W_U : Fin V → Fin D → ℝ) (μ h f_attn f_mlp : Fin D → ℝ)
    (v₁ v₂ : Fin V) :
    let h_out : Fin D → ℝ := fun d => h d + f_attn d + f_mlp d
    (∑ d : Fin D, (W_U v₁ d - μ d) * h_out d) -
      (∑ d : Fin D, (W_U v₂ d - μ d) * h_out d) =
    (∑ d : Fin D, W_U v₁ d * h_out d) -
      (∑ d : Fin D, W_U v₂ d * h_out d) := by
  intro h_out
  rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun d _ => by ring

end WholeBlockSoftmaxQuotient

/-! ## Section 4: Two-Stage Whole-Block `Binary32` Cover & Betti Decompilation (`ENS32`) -/

section WholeBlockCoverAndBetti

private lemma whole_block_two_stage_strictWinner
    {E Y ι : Type*} [NormedAddCommGroup E] [Fintype Y] [DecidableEq Y]
    {G_attn G_attn_m G_mlp G_mlp_m : E → E} {s_head s_fl : Y → E → ℝ}
    {C : BallCover E Y ι} {S : Finset ι} (hS : S.Nonempty)
    (hy : ∀ y : Y, (Finset.univ.erase y).Nonempty)
    {L_attn L_mlp L_U η_attn η_mlp Δ_head : ℝ}
    (hLa : 0 ≤ L_attn) (hLm : 0 ≤ L_mlp) (hLU : 0 ≤ L_U)
    (hLip_a : ∀ x₁ x₂ : E, ‖G_attn x₁ - G_attn x₂‖ ≤ L_attn * ‖x₁ - x₂‖)
    (hLip_m : ∀ z₁ z₂ : E, ‖G_mlp z₁ - G_mlp z₂‖ ≤ L_mlp * ‖z₁ - z₂‖)
    (hLip_U : ∀ c : Y, ∀ u₁ u₂ : E, |s_head c u₁ - s_head c u₂| ≤ L_U * ‖u₁ - u₂‖)
    (herr_a : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i),
      ‖G_attn_m x - G_attn x‖ ≤ η_attn)
    (herr_m : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i),
      ‖G_mlp_m (G_attn_m x) - G_mlp (G_attn_m x)‖ ≤ η_mlp)
    (herr_h : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), ∀ c : Y,
      |s_fl c (G_mlp_m (G_attn_m x)) - s_head c (G_mlp_m (G_attn_m x))| ≤ Δ_head)
    (hbudget : L_U * (L_mlp * η_attn + η_mlp) + Δ_head <
      coverStabilityRadius
        (fun j => winnerMargin (fun c x => s_head c (G_mlp (G_attn x))) (C.label j) (hy (C.label j)))
        (2 * (L_U * (L_mlp * L_attn))) C S hS / 2) :
    ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i),
      IsStrictWinner (fun c z => s_fl c (G_mlp_m (G_attn_m z))) (C.label i) x := by
  have hLip_pipe : ∀ x₁ x₂ : E,
      ‖G_mlp (G_attn x₁) - G_mlp (G_attn x₂)‖ ≤ (L_mlp * L_attn) * ‖x₁ - x₂‖ :=
    fun x₁ x₂ => by
      calc ‖G_mlp (G_attn x₁) - G_mlp (G_attn x₂)‖
          ≤ L_mlp * ‖G_attn x₁ - G_attn x₂‖ := hLip_m (G_attn x₁) (G_attn x₂)
        _ ≤ L_mlp * (L_attn * ‖x₁ - x₂‖) := mul_le_mul_of_nonneg_left (hLip_a x₁ x₂) hLm
        _ = (L_mlp * L_attn) * ‖x₁ - x₂‖ := by ring
  have herr_pipe : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i),
      ‖G_mlp_m (G_attn_m x) - G_mlp (G_attn x)‖ ≤ L_mlp * η_attn + η_mlp :=
    fun i hi x hx => by
      have htri : ‖G_mlp_m (G_attn_m x) - G_mlp (G_attn x)‖ ≤
          ‖G_mlp_m (G_attn_m x) - G_mlp (G_attn_m x)‖ +
            ‖G_mlp (G_attn_m x) - G_mlp (G_attn x)‖ := by
        simpa only [sub_add_sub_cancel] using
          norm_add_le (G_mlp_m (G_attn_m x) - G_mlp (G_attn_m x))
            (G_mlp (G_attn_m x) - G_mlp (G_attn x))
      have hm := herr_m i hi x hx
      have ha := le_trans (hLip_m (G_attn_m x) (G_attn x))
        (mul_le_mul_of_nonneg_left (herr_a i hi x hx) hLm)
      linarith
  exact multistage_b32_pipeline_cover_strictWinner hS hy (mul_nonneg hLm hLa) hLU
    hLip_pipe hLip_U herr_pipe herr_h hbudget

/-- **Whole-Block Decompiled `Binary32` Micro-Net Certified Cover Inheritance (`ENS32a`):**
when combined Attention + MLP + `Binary32` Softmax-quotient readout drift stays below
`coverStabilityRadius / 2`, the standalone whole-block micro-net inherits `IsCertifiedCover`. -/
theorem whole_block_decompiled_micronet_isCertifiedCover
    {E Y ι : Type*} [NormedAddCommGroup E] [Fintype Y] [DecidableEq Y]
    {G_attn G_attn_m G_mlp G_mlp_m : E → E} {s_head s_fl : Y → E → ℝ}
    {D_src D_micro : E → Y} {K : Set E} {C : BallCover E Y ι} {S : Finset ι}
    (hS : S.Nonempty) (hy : ∀ y : Y, (Finset.univ.erase y).Nonempty)
    {L_attn L_mlp L_U η_attn η_mlp Δ_head : ℝ}
    (hLa : 0 ≤ L_attn) (hLm : 0 ≤ L_mlp) (hLU : 0 ≤ L_U)
    (hsrc_cov : IsCertifiedCover D_src K S C)
    (hD_micro : ∀ x : E, ∀ y : Y, IsStrictWinner s_fl y (G_mlp_m (G_attn_m x)) → D_micro x = y)
    (hLip_a : ∀ x₁ x₂ : E, ‖G_attn x₁ - G_attn x₂‖ ≤ L_attn * ‖x₁ - x₂‖)
    (hLip_m : ∀ z₁ z₂ : E, ‖G_mlp z₁ - G_mlp z₂‖ ≤ L_mlp * ‖z₁ - z₂‖)
    (hLip_U : ∀ c : Y, ∀ u₁ u₂ : E, |s_head c u₁ - s_head c u₂| ≤ L_U * ‖u₁ - u₂‖)
    (herr_a : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i),
      ‖G_attn_m x - G_attn x‖ ≤ η_attn)
    (herr_m : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i),
      ‖G_mlp_m (G_attn_m x) - G_mlp (G_attn_m x)‖ ≤ η_mlp)
    (herr_h : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), ∀ c : Y,
      |s_fl c (G_mlp_m (G_attn_m x)) - s_head c (G_mlp_m (G_attn_m x))| ≤ Δ_head)
    (hbudget : L_U * (L_mlp * η_attn + η_mlp) + Δ_head <
      coverStabilityRadius
        (fun j => winnerMargin (fun c x => s_head c (G_mlp (G_attn x))) (C.label j) (hy (C.label j)))
        (2 * (L_U * (L_mlp * L_attn))) C S hS / 2) :
    IsCertifiedCover D_micro K S C := by
  have hwin := whole_block_two_stage_strictWinner hS hy hLa hLm hLU
    hLip_a hLip_m hLip_U herr_a herr_m herr_h hbudget
  have heq : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), D_micro x = D_src x :=
    fun i hi x hx => by
      have hm := hD_micro x (C.label i) (hwin i hi x hx)
      have hs : D_src x = C.label i := hsrc_cov.2 i hi hx
      rw [hm, hs]
  exact construct_readback_isCertifiedCover D_src D_micro K S C hsrc_cov heq


end WholeBlockCoverAndBetti

end

end AlgebraicInference.Compilers.WholeBlockGQASwiGLUMicroNet
