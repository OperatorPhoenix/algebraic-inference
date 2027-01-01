import Mathlib

/-!
# Zero-Slab (`δ = 0`) Tropical `Max-Min` Pure-`ReLU` Compiler for Continuous Piecewise-Affine RDTs

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) closing the `(-δ, +δ)` wall-slab gap of
`ChamberwiseAffineAndGLUCompiler.chamberRampPatch` (`ENS3`) whenever a chamberwise-affine RDT is
continuous across walls:

1. **Zero-Skip Pure-`ReLU` Lattice Primitives (`ENS13`):**
   - `reluId t = max t 0 - max (-t) 0 = t` passes scalar signals linearly through a `ReLU` layer
     with zero skip connections (`reluId_eq_id`).
   - `reluMin2 a b = reluId a - max (a - b) 0 = min a b` (`reluMin2_eq_min`) and
     `reluMax2 a b = reluId a + max (b - a) 0 = max a b` (`reluMax2_eq_max`) compile binary
     lattice meets and joins into pure `ReLU` units and satisfy `1`-Lipschitz `ℓ_∞`
     non-expansiveness (`reluMin2_nonexpansive`, `reluMax2_nonexpansive`).
2. **Arbitrary-Depth Pure-`ReLU` Lattice Trees & Depth-Independent `ℓ_∞` Stability (`ENS14`):**
   - Inductive `LatticeTree α` compiles arbitrary nested `min`/`max` expressions node-by-node via
     `evalReLULatticeTree`, matching `evalExactLattice` with **zero slab error (`δ = 0`)**
     everywhere (`evalReLULatticeTree_eq_exactLattice`).
   - Unlike general depth-`d` MLPs whose perturbation gain compounds exponentially as `∏ ‖W_ℓ‖`,
     `evalReLULatticeTree` and two-level `Finset.sup'`-of-`Finset.inf'` (`max-of-mins`) networks
     are **`1`-Lipschitz in `ℓ_∞` across arbitrary tree depth** (`evalReLULatticeTree_nonexpansive`,
     `tropicalMaxMin_finset_nonexpansive`).
3. **Ovchinnikov Global Zero-Slab (`δ = 0`) Chamber Synthesis Theorem (`ENS15`):**
   - Whenever chambers `Ω c` cover `X` (including shared walls, edges, and vertices) and each
     chamber's affine selector family `T c` dominates `f` on `Ω c` while separating `f` globally
     (`∀ x, ∃ j ∈ T c, ℓ j x ≤ f x`), the compiled pure-`ReLU` `max-of-mins` network equals `f x`
     **at every point `x ∈ X` with `δ = 0`** (`ovchinnikov_zero_slab_max_min_exact`,
     `ovchinnikov_zero_slab_reluLatticeTree_exact`).
4. **Sharp Continuity Wall Separating `ENS15` (`δ = 0`) from `ENS3` (`δ > 0` Slab) (`ENS16`):**
   - Every pure-`ReLU` lattice tree over continuous leaf functionals is globally continuous
     (`evalReLULatticeTree_continuous`), so no finite tropical `max-min` `ReLU` network over affine
     leaves can realize the discontinuous threshold step `if 0 ≤ x then 1 else 0` (`step_rdt_not_zero_slab_tropical_max_min`).
-/

set_option autoImplicit false

namespace AlgebraicInference.Compilers.TropicalMaxMinZeroSlabCompiler

open scoped BigOperators
open Finset

noncomputable section

/-! ## Section 1: Zero-Skip Pure-`ReLU` Lattice Primitives (`ENS13`) -/

section ReLULatticePrimitives

/-- Two-unit zero-skip `ReLU` linear pass-through `max(t, 0) - max(-t, 0)`. -/
def reluId (t : ℝ) : ℝ :=
  max t 0 - max (-t) 0

/-- Three-`ReLU` zero-skip binary meet `reluId(a) - max(a - b, 0)`. -/
def reluMin2 (a b : ℝ) : ℝ :=
  reluId a - max (a - b) 0

/-- Three-`ReLU` zero-skip binary join `reluId(a) + max(b - a, 0)`. -/
def reluMax2 (a b : ℝ) : ℝ :=
  reluId a + max (b - a) 0

/-- Exact identity realization without skip connections. -/
theorem reluId_eq_id (t : ℝ) : reluId t = t := by
  unfold reluId
  rcases le_total 0 t with ht | ht
  · rw [max_eq_left ht, max_eq_right (by linarith)]
    ring
  · rw [max_eq_right ht, max_eq_left (by linarith)]
    ring

/-- **Exact Pure-`ReLU` Binary `min` Synthesis (`ENS13a`):**
`reluMin2 a b = min a b` everywhere on `ℝ²` (`δ = 0` on the diagonal crease `a = b`). -/
theorem reluMin2_eq_min (a b : ℝ) : reluMin2 a b = min a b := by
  unfold reluMin2
  rw [reluId_eq_id]
  rcases le_total a b with hab | hab
  · rw [max_eq_right (by linarith : a - b ≤ 0), min_eq_left hab]
    ring
  · rw [max_eq_left (by linarith : 0 ≤ a - b), min_eq_right hab]
    ring

/-- **Exact Pure-`ReLU` Binary `max` Synthesis (`ENS13b`):**
`reluMax2 a b = max a b` everywhere on `ℝ²` (`δ = 0` on the diagonal crease `a = b`). -/
theorem reluMax2_eq_max (a b : ℝ) : reluMax2 a b = max a b := by
  unfold reluMax2
  rw [reluId_eq_id]
  rcases le_total a b with hab | hab
  · rw [max_eq_left (by linarith : 0 ≤ b - a), max_eq_right hab]
    ring
  · rw [max_eq_right (by linarith : b - a ≤ 0), max_eq_left hab]
    ring

/-- **`ℓ_∞` Non-Expansiveness of `reluMin2` (`ENS13c`):**
leaf errors bounded by `ε` never amplify across a compiled `ReLU` meet gate. -/
theorem reluMin2_nonexpansive {a₁ b₁ a₂ b₂ ε : ℝ}
    (ha : |a₁ - a₂| ≤ ε) (hb : |b₁ - b₂| ≤ ε) :
    |reluMin2 a₁ b₁ - reluMin2 a₂ b₂| ≤ ε := by
  rw [reluMin2_eq_min, reluMin2_eq_min, abs_le]
  have ha' := abs_le.mp ha
  have hb' := abs_le.mp hb
  constructor
  · rcases le_total a₁ b₁ with h1 | h1
    · rw [min_eq_left h1]
      linarith [min_le_left a₂ b₂]
    · rw [min_eq_right h1]
      linarith [min_le_right a₂ b₂]
  · rcases le_total a₂ b₂ with h2 | h2
    · rw [min_eq_left h2]
      linarith [min_le_left a₁ b₁]
    · rw [min_eq_right h2]
      linarith [min_le_right a₁ b₁]

/-- **`ℓ_∞` Non-Expansiveness of `reluMax2` (`ENS13d`):**
leaf errors bounded by `ε` never amplify across a compiled `ReLU` join gate. -/
theorem reluMax2_nonexpansive {a₁ b₁ a₂ b₂ ε : ℝ}
    (ha : |a₁ - a₂| ≤ ε) (hb : |b₁ - b₂| ≤ ε) :
    |reluMax2 a₁ b₁ - reluMax2 a₂ b₂| ≤ ε := by
  rw [reluMax2_eq_max, reluMax2_eq_max, abs_le]
  have ha' := abs_le.mp ha
  have hb' := abs_le.mp hb
  constructor
  · rcases le_total a₂ b₂ with h2 | h2
    · rw [max_eq_right h2]
      linarith [le_max_right a₁ b₁]
    · rw [max_eq_left h2]
      linarith [le_max_left a₁ b₁]
  · rcases le_total a₁ b₁ with h1 | h1
    · rw [max_eq_right h1]
      linarith [le_max_right a₂ b₂]
    · rw [max_eq_left h1]
      linarith [le_max_left a₂ b₂]

end ReLULatticePrimitives

/-! ## Section 2: Arbitrary-Depth Pure-`ReLU` Lattice Trees & `ℓ_∞` Stability (`ENS14`) -/

section LatticeTrees

/-- Binary tropical lattice expression tree over leaf index type `α`. -/
inductive LatticeTree (α : Type*)
  | leaf : α → LatticeTree α
  | minNode : LatticeTree α → LatticeTree α → LatticeTree α
  | maxNode : LatticeTree α → LatticeTree α → LatticeTree α

/-- Ideal exact lattice evaluation of `t : LatticeTree α` on leaf values `u : α → ℝ`. -/
def evalExactLattice {α : Type*} (u : α → ℝ) : LatticeTree α → ℝ
  | .leaf a => u a
  | .minNode l r => min (evalExactLattice u l) (evalExactLattice u r)
  | .maxNode l r => max (evalExactLattice u l) (evalExactLattice u r)

/-- Compiled zero-skip pure-`ReLU` network evaluation of `t : LatticeTree α`. -/
def evalReLULatticeTree {α : Type*} (u : α → ℝ) : LatticeTree α → ℝ
  | .leaf a => reluId (u a)
  | .minNode l r => reluMin2 (evalReLULatticeTree u l) (evalReLULatticeTree u r)
  | .maxNode l r => reluMax2 (evalReLULatticeTree u l) (evalReLULatticeTree u r)

/-- **Global Zero-Slab (`δ = 0`) Equivalence for Arbitrary-Depth `ReLU` Lattice Trees (`ENS14a`):**
every compiled `LatticeTree` agrees identically with its exact tropical lattice semantics. -/
theorem evalReLULatticeTree_eq_exactLattice {α : Type*} (t : LatticeTree α) (u : α → ℝ) :
    evalReLULatticeTree u t = evalExactLattice u t := by
  induction t with
  | leaf a => exact reluId_eq_id (u a)
  | minNode l r ihl ihr =>
    simp only [evalReLULatticeTree, evalExactLattice, ihl, ihr, reluMin2_eq_min]
  | maxNode l r ihl ihr =>
    simp only [evalReLULatticeTree, evalExactLattice, ihl, ihr, reluMax2_eq_max]

/-- **Depth-Independent `1`-Lipschitz `ℓ_∞` Stability of Compiled `ReLU` Lattice Trees (`ENS14b`):**
uniform leaf quantization/rounding errors `|u a - v a| ≤ ε` never compound with tree depth. -/
theorem evalReLULatticeTree_nonexpansive {α : Type*} (t : LatticeTree α)
    {u v : α → ℝ} {ε : ℝ} (huv : ∀ a : α, |u a - v a| ≤ ε) :
    |evalReLULatticeTree u t - evalReLULatticeTree v t| ≤ ε := by
  induction t with
  | leaf a =>
    simpa only [evalReLULatticeTree, reluId_eq_id] using huv a
  | minNode l r ihl ihr =>
    exact reluMin2_nonexpansive ihl ihr
  | maxNode l r ihl ihr =>
    exact reluMax2_nonexpansive ihl ihr

private lemma finset_inf'_nonexpansive {J : Type*} (A : Finset J) (hA : A.Nonempty)
    {u v : J → ℝ} {ε : ℝ} (huv : ∀ j : J, |u j - v j| ≤ ε) :
    |A.inf' hA u - A.inf' hA v| ≤ ε := by
  have hstep : ∀ (f g : J → ℝ), (∀ j : J, f j - g j ≤ ε) → A.inf' hA f - A.inf' hA g ≤ ε := by
    intro f g hfg
    obtain ⟨j₀, hj₀, hmin⟩ := Finset.exists_mem_eq_inf' hA g
    have hle : A.inf' hA f ≤ f j₀ := Finset.inf'_le f hj₀
    linarith [hfg j₀]
  rw [abs_sub_le_iff]
  exact ⟨hstep u v (fun j => (abs_le.mp (huv j)).2),
    hstep v u (fun j => by linarith [(abs_le.mp (huv j)).1])⟩

private lemma finset_sup'_nonexpansive {I : Type*} (S : Finset I) (hS : S.Nonempty)
    {f g : I → ℝ} {ε : ℝ} (hfg : ∀ i ∈ S, |f i - g i| ≤ ε) :
    |S.sup' hS f - S.sup' hS g| ≤ ε := by
  have hstep : ∀ (p q : I → ℝ), (∀ i ∈ S, p i - q i ≤ ε) → S.sup' hS p - S.sup' hS q ≤ ε := by
    intro p q hpq
    obtain ⟨i₀, hi₀, hmax⟩ := Finset.exists_mem_eq_sup' hS p
    have hle : q i₀ ≤ S.sup' hS q := Finset.le_sup' q hi₀
    linarith [hpq i₀ hi₀]
  rw [abs_sub_le_iff]
  exact ⟨hstep f g (fun i hi => (abs_le.mp (hfg i hi)).2),
    hstep g f (fun i hi => by linarith [(abs_le.mp (hfg i hi)).1])⟩

/-- **Two-Level Tropical `Max-of-Mins` `ℓ_∞` Non-Expansiveness (`ENS14c`):**
perturbing every affine leaf by at most `ε` perturbs `max_{i ∈ S} min_{j ∈ T_i} u_j` by at most `ε`. -/
theorem tropicalMaxMin_finset_nonexpansive {I J : Type*}
    (S : Finset I) (hS : S.Nonempty) (T : I → Finset J) (hT : ∀ i : I, (T i).Nonempty)
    {u v : J → ℝ} {ε : ℝ} (huv : ∀ j : J, |u j - v j| ≤ ε) :
    |S.sup' hS (fun i => (T i).inf' (hT i) u) -
      S.sup' hS (fun i => (T i).inf' (hT i) v)| ≤ ε :=
  finset_sup'_nonexpansive S hS fun i _ => finset_inf'_nonexpansive (T i) (hT i) huv

end LatticeTrees

/-! ## Section 3: Ovchinnikov Global Zero-Slab (`δ = 0`) Chamber Synthesis (`ENS15`) -/

section OvchinnikovZeroSlab

private lemma exists_minTree {α : Type*} (A : Finset α) (hA : A.Nonempty) :
    ∃ t : LatticeTree α, ∀ u : α → ℝ, evalExactLattice u t = A.inf' hA u := by
  classical
  induction hA using Finset.Nonempty.cons_induction with
  | singleton a =>
    exact ⟨.leaf a, fun u => by simp [evalExactLattice]⟩
  | cons a B _haB hBne ih =>
    obtain ⟨tB, htB⟩ := ih
    refine ⟨.minNode (.leaf a) tB, fun u => ?_⟩
    rw [Finset.inf'_cons hBne]
    simp only [evalExactLattice, htB u]

private lemma exists_maxOfTrees {I α : Type*} (S : Finset I) (hS : S.Nonempty)
    (sub : I → LatticeTree α) :
    ∃ t : LatticeTree α, ∀ u : α → ℝ,
      evalExactLattice u t = S.sup' hS (fun i => evalExactLattice u (sub i)) := by
  classical
  induction hS using Finset.Nonempty.cons_induction with
  | singleton i =>
    exact ⟨sub i, fun u => by simp⟩
  | cons i B _hiB hBne ih =>
    obtain ⟨tB, htB⟩ := ih
    refine ⟨.maxNode (sub i) tB, fun u => ?_⟩
    rw [Finset.sup'_cons hBne]
    simp only [evalExactLattice, htB u]

/-- **Ovchinnikov Global Zero-Slab (`δ = 0`) Synthesis Theorem (`ENS15a`):**
given chambers `Ω : C → Set X` covering `X` and affine leaf pieces `ℓ : J → X → ℝ` such that on
each chamber `Ω c` every selector `j ∈ T c` dominates `f x` while globally at least one `j ∈ T c`
lies at or below `f x`, the tropical `max-of-mins` expression equals `f x` **at every `x ∈ X`
(including on all shared hyperplane walls, creases, and vertices)**. -/
theorem ovchinnikov_zero_slab_max_min_exact {X C J : Type*}
    (Ω : C → Set X) (S_all : Finset C) (hS : S_all.Nonempty)
    (T : C → Finset J) (hT : ∀ c : C, (T c).Nonempty)
    (f : X → ℝ) (ℓ : J → X → ℝ)
    (hcov : ∀ x : X, ∃ c ∈ S_all, x ∈ Ω c)
    (hdom : ∀ c ∈ S_all, ∀ x ∈ Ω c, ∀ j ∈ T c, f x ≤ ℓ j x)
    (hsep : ∀ c ∈ S_all, ∀ x : X, ∃ j ∈ T c, ℓ j x ≤ f x) (x : X) :
    S_all.sup' hS (fun c => (T c).inf' (hT c) (fun j => ℓ j x)) = f x := by
  apply le_antisymm
  · rw [Finset.sup'_le_iff]
    intro c hc
    obtain ⟨j₀, hj₀, hle⟩ := hsep c hc x
    exact le_trans (Finset.inf'_le (fun j => ℓ j x) hj₀) hle
  · obtain ⟨c₀, hc₀, hx₀⟩ := hcov x
    have hge : f x ≤ (T c₀).inf' (hT c₀) (fun j => ℓ j x) := by
      rw [Finset.le_inf'_iff]
      intro j hj
      exact hdom c₀ hc₀ x hx₀ j hj
    exact le_trans hge (Finset.le_sup' (fun c => (T c).inf' (hT c) (fun j => ℓ j x)) hc₀)

/-- **Concrete Pure-`ReLU` `LatticeTree` Realization of Ovchinnikov Synthesis (`ENS15b`):**
compiles any Ovchinnikov-admissible continuous RDT datasheet into a single zero-skip `LatticeTree J`
satisfying `evalReLULatticeTree (fun j => ℓ j x) tree = f x` globally with `δ = 0`. -/
theorem ovchinnikov_zero_slab_reluLatticeTree_exact {X C J : Type*}
    (Ω : C → Set X) (S_all : Finset C) (hS : S_all.Nonempty)
    (T : C → Finset J) (hT : ∀ c : C, (T c).Nonempty)
    (f : X → ℝ) (ℓ : J → X → ℝ)
    (hcov : ∀ x : X, ∃ c ∈ S_all, x ∈ Ω c)
    (hdom : ∀ c ∈ S_all, ∀ x ∈ Ω c, ∀ j ∈ T c, f x ≤ ℓ j x)
    (hsep : ∀ c ∈ S_all, ∀ x : X, ∃ j ∈ T c, ℓ j x ≤ f x) :
    ∃ tree : LatticeTree J, ∀ x : X, evalReLULatticeTree (fun j => ℓ j x) tree = f x := by
  let sub : C → LatticeTree J := fun c => Classical.choose (exists_minTree (T c) (hT c))
  have hsub_spec : ∀ (c : C) (u : J → ℝ), evalExactLattice u (sub c) = (T c).inf' (hT c) u :=
    fun c => Classical.choose_spec (exists_minTree (T c) (hT c))
  obtain ⟨maxTree, hmaxTree⟩ := exists_maxOfTrees S_all hS sub
  refine ⟨maxTree, fun x => ?_⟩
  rw [evalReLULatticeTree_eq_exactLattice, hmaxTree]
  have hsub : (fun i => evalExactLattice (fun j => ℓ j x) (sub i)) =
      (fun i => (T i).inf' (hT i) (fun j => ℓ j x)) :=
    funext fun i => hsub_spec i (fun j => ℓ j x)
  rw [hsub]
  exact ovchinnikov_zero_slab_max_min_exact Ω S_all hS T hT f ℓ hcov hdom hsep x

end OvchinnikovZeroSlab

/-! ## Section 4: Continuity of Tropical `ReLU` Lattices & Discontinuous Step Obstruction (`ENS16`) -/

section ContinuityWall

private lemma evalExactLattice_continuous {X α : Type*} [TopologicalSpace X]
    (t : LatticeTree α) (ℓ : α → X → ℝ) (hcont : ∀ a : α, Continuous (ℓ a)) :
    Continuous (fun x => evalExactLattice (fun a => ℓ a x) t) := by
  induction t with
  | leaf a => exact hcont a
  | minNode l r ihl ihr => exact ihl.min ihr
  | maxNode l r ihl ihr => exact ihl.max ihr

/-- Every compiled pure-`ReLU` lattice tree over continuous leaf functionals is continuous. -/
theorem evalReLULatticeTree_continuous {X α : Type*} [TopologicalSpace X]
    (t : LatticeTree α) (ℓ : α → X → ℝ) (hcont : ∀ a : α, Continuous (ℓ a)) :
    Continuous (fun x => evalReLULatticeTree (fun a => ℓ a x) t) := by
  have heq : (fun x => evalReLULatticeTree (fun a => ℓ a x) t) =
      (fun x => evalExactLattice (fun a => ℓ a x) t) :=
    funext fun x => evalReLULatticeTree_eq_exactLattice t (fun a => ℓ a x)
  rw [heq]
  exact evalExactLattice_continuous t ℓ hcont

/-- **Discontinuous Step-Wall Obstruction (`ENS16`):**
no finite tropical `max-of-mins` network over affine leaves realizes the discontinuous threshold RDT
`if 0 ≤ x then 1 else 0` globally with `δ = 0`, proving why `ENS3` (`δ > 0` ramp slab) is strictly
required for discontinuous datasheets whereas `ENS15` (`δ = 0`) closes continuous datasheets. -/
theorem step_rdt_not_zero_slab_tropical_max_min :
    ¬ ∃ (I J : ℕ) (S : Finset (Fin I)) (hS : S.Nonempty)
        (T : Fin I → Finset (Fin J)) (hT : ∀ i : Fin I, (T i).Nonempty)
        (a b : Fin J → ℝ),
      ∀ x : ℝ,
        S.sup' hS (fun i => (T i).inf' (hT i) (fun j => a j * x + b j)) =
          (if 0 ≤ x then (1 : ℝ) else 0) := by
  rintro ⟨I, J, S, hS, T, hT, a, b, hEq⟩
  let sub : Fin I → LatticeTree (Fin J) := fun i => Classical.choose (exists_minTree (T i) (hT i))
  have hsub_spec : ∀ (i : Fin I) (u : Fin J → ℝ), evalExactLattice u (sub i) = (T i).inf' (hT i) u :=
    fun i => Classical.choose_spec (exists_minTree (T i) (hT i))
  obtain ⟨maxTree, hmaxTree⟩ := exists_maxOfTrees S hS sub
  have htree_eq : ∀ x : ℝ,
      evalReLULatticeTree (fun j => a j * x + b j) maxTree =
        (if 0 ≤ x then (1 : ℝ) else 0) := fun x => by
    rw [evalReLULatticeTree_eq_exactLattice, hmaxTree]
    have hsub : (fun i => evalExactLattice (fun j => a j * x + b j) (sub i)) =
        (fun i => (T i).inf' (hT i) (fun j => a j * x + b j)) :=
      funext fun i => hsub_spec i (fun j => a j * x + b j)
    rw [hsub, hEq x]
  have hleaf_cont : ∀ j : Fin J, Continuous (fun x : ℝ => a j * x + b j) :=
    fun j => (continuous_const.mul continuous_id).add continuous_const
  have hcont_tree := evalReLULatticeTree_continuous maxTree (fun j x => a j * x + b j) hleaf_cont
  have hcont_step : Continuous (fun x : ℝ => if 0 ≤ x then (1 : ℝ) else 0) := by
    have hfun : (fun x : ℝ => evalReLULatticeTree (fun j => a j * x + b j) maxTree) =
        (fun x : ℝ => if 0 ≤ x then (1 : ℝ) else 0) := funext htree_eq
    rwa [hfun] at hcont_tree
  obtain ⟨δ, hδ_pos, hδ⟩ := (Metric.continuous_iff.mp hcont_step) 0 (1 / 2) (by norm_num)
  have hdist_in : dist (-(δ / 2)) (0 : ℝ) < δ := by
    rw [Real.dist_eq, sub_zero, abs_neg, abs_of_pos (half_pos hδ_pos)]
    linarith
  have hout := hδ (-(δ / 2)) hdist_in
  have hneg : ¬ (0 ≤ -(δ / 2)) := by linarith
  simp only [le_refl, ↓reduceIte, hneg, Real.dist_eq] at hout
  norm_num at hout

end ContinuityWall

end

end AlgebraicInference.Compilers.TropicalMaxMinZeroSlabCompiler
