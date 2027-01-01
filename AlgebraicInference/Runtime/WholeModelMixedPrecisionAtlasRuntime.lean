import Mathlib.Data.Finset.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
# Whole-Model Mixed-Precision Quantization (`W8`/`W4`), Dunkl–Williams Depth Assignment,
# Coupled Block+Unembed Margin Certification & Closed-Loop Multi-Token Rollouts

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) formalization of the four Round 7 whole-model quantization laws:

1. **Group-Wise Quantization Range Contraction (`Q1`):**
   - `groupwise_quant_error_le_global`: partitioning a weight row/column into `G` local groups with
     group maxima `M_g ≤ M_glob` yields a group-wise quantization error budget
     `∑_g (M_g / (2 * Q)) * L1_g ≤ (M_glob / (2 * Q)) * (∑_g L1_g)`.
   - `groupwise_strictly_beats_global_outlier_witness`: explicit 2-group `INT4` (`Q = 7`) witness
     where a `10×` outlier group causes global quantization error to exceed the margin while
     group-wise quantization strictly preserves the margin.
2. **Dunkl–Williams Depth-Adaptive Mixed-Precision Assignment (`Q2`):**
   - `mixed_precision_early_fine_beats_reverse`: whenever downstream Pre-Norm amplification satisfies
     `M_up = 1 + L / s_high` (`L > 0, s_high > 0`) and `eps_fine < eps_coarse` (e.g., `INT8` vs
     `INT4`), placing fine precision on the earlier layer and coarse precision on the later layer
     strictly beats the reverse assignment by `(L / s_high) * (eps_coarse - eps_fine) > 0`.
   - `mixed_precision_advantage_eq`: exact algebraic identity for the error reduction gap.
3. **Whole-Model Coupled Block + Tied-Unembed Runtime Margin Certificate (`Q3`):**
   - `whole_model_block_and_unembed_margin_cert`: combines pairwise directional error from the
     quantized transformer body (`d_body c`) AND from the quantized tied unembedding `lm_head`
     (`d_head c`); whenever `d_body c + d_head c < scoreFullQ w - scoreFullQ c` for every `c ≠ w`,
     the fully quantized whole-model winner `w` is guaranteed to equal the uncompressed FP64 host
     winner across the entire vocabulary — **without running host**.
4. **Whole-Model Quantized Closed-Loop `T`-Step Rollout Exactness (`Q4`):**
   - `quantized_whole_model_rollout_exact`: lifts `Q3` through `ENS57` discrete argmax reset across
     `T : ℕ` closed-loop autoregressive steps, proving token-for-token exact agreement between the
     fully quantized model and uncompressed host across arbitrarily long certified rollouts.
-/

set_option autoImplicit false

namespace AlgebraicInference.Runtime.WholeModelMixedPrecisionAtlasRuntime

open scoped BigOperators
open Finset

/-! ## Section 1 (`Q1`): Group-Wise Quantization Range Contraction -/

/-- **Group-Wise Quantization Error Dominates Global Per-Column Quantization (`Q1a`):**
If each group `g : Fin G` has local dynamic range `M_g g ≤ M_glob` and nonnegative `ℓ₁` weight
`L1_g g ≥ 0`, then for any quantizer grid `Q > 0`, the group-wise quantization error bound never
exceeds the global bound. -/
theorem groupwise_quant_error_le_global {G : ℕ}
    (M_g L1_g : Fin G → ℝ) (M_glob Q : ℝ)
    (hQ : 0 < Q) (hL1 : ∀ g, 0 ≤ L1_g g) (hM : ∀ g, M_g g ≤ M_glob) :
    (∑ g : Fin G, (M_g g / (2 * Q)) * L1_g g) ≤
      (M_glob / (2 * Q)) * (∑ g : Fin G, L1_g g) := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun g _ => ?_
  have h2Q : 0 < 2 * Q := by linarith
  have hdiv : M_g g / (2 * Q) ≤ M_glob / (2 * Q) :=
    div_le_div_of_nonneg_right (hM g) (le_of_lt h2Q)
  exact mul_le_mul_of_nonneg_right hdiv (hL1 g)

/-- **Strict Outlier Separation Witness for Group-Wise `INT4` (`Q1b`):**
With `Q = 7` (signed 4-bit symmetric grid `[-7, 7]`), group 0 carries an outlier (`M_0 = 14`,
`L1_0 = 1`) and group 1 carries signal (`M_1 = 1`, `L1_1 = 14`). Global `INT4` error is `15`
(breaking margin `m = 3`), whereas group-wise `INT4` error is only `2 < 3`, strictly preserving
the decision. -/
theorem groupwise_strictly_beats_global_outlier_witness :
    ∃ (M_g L1_g : Fin 2 → ℝ) (M_glob Q m : ℝ),
      0 < Q ∧
      (∀ g, 0 ≤ L1_g g) ∧
      (∀ g, M_g g ≤ M_glob) ∧
      ((∑ g : Fin 2, (M_g g / (2 * Q)) * L1_g g) < m) ∧
      (m ≤ (M_glob / (2 * Q)) * (∑ g : Fin 2, L1_g g)) := by
  refine ⟨![14, 1], ![1, 14], 14, 7, 3, by norm_num, ?_, ?_, ?_, ?_⟩
  · intro g; fin_cases g <;> norm_num
  · intro g; fin_cases g <;> norm_num
  · simp [Fin.sum_univ_two]; norm_num
  · simp [Fin.sum_univ_two]; norm_num

/-! ## Section 2 (`Q2`): Dunkl–Williams Depth-Adaptive Mixed-Precision Assignment -/

/-- **Exact Mixed-Precision Depth Assignment Gap Identity (`Q2a`):**
The error saved by placing fine quantization (`eps_fine`, e.g. `INT8`) on an earlier layer and
coarse quantization (`eps_coarse`, e.g. `INT4`) on a later layer (amplified by `1 + L / s_high`)
equals `(L / s_high) * (eps_coarse - eps_fine)`. -/
theorem mixed_precision_advantage_eq (L s_high eps_fine eps_coarse : ℝ) :
    ((1 + L / s_high) * eps_coarse + eps_fine) -
      ((1 + L / s_high) * eps_fine + eps_coarse) =
    (L / s_high) * (eps_coarse - eps_fine) := by
  ring

/-- **Dunkl–Williams `W8`-Early / `W4`-Late Strictly Beats Reverse Assignment (`Q2b`):**
Whenever `L > 0`, `s_high > 0`, and `eps_fine < eps_coarse`, placing fine precision on the early
layer and coarse precision on the late layer yields strictly lower total amplified error. -/
theorem mixed_precision_early_fine_beats_reverse
    (L s_high eps_fine eps_coarse : ℝ)
    (hL : 0 < L) (hs : 0 < s_high) (heps : eps_fine < eps_coarse) :
    (1 + L / s_high) * eps_fine + eps_coarse <
      (1 + L / s_high) * eps_coarse + eps_fine := by
  have hgap := mixed_precision_advantage_eq L s_high eps_fine eps_coarse
  have hpos : 0 < (L / s_high) * (eps_coarse - eps_fine) :=
    mul_pos (div_pos hL hs) (sub_pos.mpr heps)
  linarith

/-! ## Section 3 (`Q3`): Coupled Block + Tied-Unembed Whole-Model Margin Certificate -/

/-- **Coupled Quantized-Body + Quantized-Unembed Directional Certificate (`Q3`):**
Given uncompressed `scoreHost`, quantized-body `scoreBodyQ`, and fully quantized (body + tied
`lm_head`) `scoreFullQ`, if the sum of pairwise directional body drift `d_body c` and head
quantization drift `d_head c` stays strictly below the runtime-observable quantized margin
`scoreFullQ w - scoreFullQ c` for every rival `c ≠ w`, then `w` is guaranteed to be the strict
uncompressed host winner across the entire vocabulary. -/
theorem whole_model_block_and_unembed_margin_cert
    {C : Type*} (scoreHost scoreBodyQ scoreFullQ : C → ℝ) (w : C)
    (d_body d_head : C → ℝ)
    (hbody : ∀ c, c ≠ w → |(scoreBodyQ w - scoreBodyQ c) - (scoreHost w - scoreHost c)| ≤ d_body c)
    (hhead : ∀ c, c ≠ w → |(scoreFullQ w - scoreFullQ c) - (scoreBodyQ w - scoreBodyQ c)| ≤ d_head c)
    (hguard : ∀ c, c ≠ w → d_body c + d_head c < scoreFullQ w - scoreFullQ c) :
    ∀ c, c ≠ w → scoreHost c < scoreHost w := by
  intro c hc
  have hb := abs_le.mp (hbody c hc)
  have hh := abs_le.mp (hhead c hc)
  have hg := hguard c hc
  linarith

/-! ## Section 4 (`Q4`): Whole-Model Quantized Closed-Loop `T`-Step Rollout Exactness -/

/-- **Whole-Model Quantized Closed-Loop `T`-Step Autoregressive Rollout Exactness (`Q4`):**
If at every autoregressive context `ctx`, the fully quantized model's (`scoreFullQ`) own argmax
winner `w = argMax (scoreFullQ ctx)` satisfies the coupled body+unembed directional guard `Q3`
against every rival token `t ≠ w`, then discrete argmax selection resets input error to `0` at
every token boundary and the entire `T`-token closed-loop rollout matches the uncompressed FP64
host **token-for-token identically**. -/
theorem quantized_whole_model_rollout_exact
    {Tok : Type*} (scoreHost scoreBodyQ scoreFullQ : List Tok → Tok → ℝ)
    (argMax : (Tok → ℝ) → Tok)
    (harg : ∀ s w, (∀ t, t ≠ w → s t < s w) → argMax s = w)
    (d_body d_head : List Tok → Tok → ℝ)
    (hbody : ∀ ctx t, t ≠ argMax (scoreFullQ ctx) →
      |(scoreBodyQ ctx (argMax (scoreFullQ ctx)) - scoreBodyQ ctx t) -
       (scoreHost ctx (argMax (scoreFullQ ctx)) - scoreHost ctx t)| ≤ d_body ctx t)
    (hhead : ∀ ctx t, t ≠ argMax (scoreFullQ ctx) →
      |(scoreFullQ ctx (argMax (scoreFullQ ctx)) - scoreFullQ ctx t) -
       (scoreBodyQ ctx (argMax (scoreFullQ ctx)) - scoreBodyQ ctx t)| ≤ d_head ctx t)
    (hguard : ∀ ctx t, t ≠ argMax (scoreFullQ ctx) →
      d_body ctx t + d_head ctx t <
        scoreFullQ ctx (argMax (scoreFullQ ctx)) - scoreFullQ ctx t)
    (init : List Tok) (T : ℕ) :
    Nat.iterate (fun ctx => ctx ++ [argMax (scoreFullQ ctx)]) T init =
      Nat.iterate (fun ctx => ctx ++ [argMax (scoreHost ctx)]) T init := by
  have hstep : ∀ ctx, argMax (scoreFullQ ctx) = argMax (scoreHost ctx) := by
    intro ctx
    symm
    apply harg (scoreHost ctx) (argMax (scoreFullQ ctx))
    exact whole_model_block_and_unembed_margin_cert
      (scoreHost ctx) (scoreBodyQ ctx) (scoreFullQ ctx)
      (argMax (scoreFullQ ctx)) (d_body ctx) (d_head ctx)
      (hbody ctx) (hhead ctx) (hguard ctx)
  induction T with
  | zero => rfl
  | succ n ih =>
    simp only [Function.iterate_succ_apply']
    rw [ih, hstep]

end AlgebraicInference.Runtime.WholeModelMixedPrecisionAtlasRuntime
