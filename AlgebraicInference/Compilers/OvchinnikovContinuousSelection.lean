import Mathlib
import AlgebraicInference.Compilers.TropicalMaxMinZeroSlabCompiler
import AlgebraicInference.Compilers.ChamberwiseAffineAndGLUCompiler

/-!
# Continuous selections of affine maps: crossing lemma, max-min form, ReLU lattice trees

## Setting

`E` is a real normed space, `ι` a finite index type, `g : ι → E →ᴬ[ℝ] ℝ` a family of continuous
affine maps (the pieces), `D ⊆ E` a set and `f : E → ℝ`. The function `f` is a continuous selection
of the pieces on `D` (`IsContinuousAffineSelection D f g`) when `f` is continuous on `D` and
`f x = g j x` for some `j` at every `x ∈ D`. The selector set at `y` is
`ovSel f g y = {j | f y ≤ g j y}`. Trees are the package's `LatticeTree ι`, evaluated by the
zero-skip pure-ReLU compiler `evalReLULatticeTree` with leaf values `g j x`.

## Results

- `crossing_unitInterval`: if `φ` is continuous on `[0, 1]` and, at every `s ∈ [0, 1]`,
  `φ s = a j * s + b j` for some `j` of a finite family, then some `j` has `b j ≤ φ 0` and
  `φ 1 ≤ a j + b j`. The proof is a continuous induction
  (`IsClosed.Icc_subset_of_forall_mem_nhdsWithin`) on the set of `s` at which some piece lying
  weakly below `φ` at `0` lies weakly above `φ` at `s`.
  `crossing_unitInterval_fails_for_infinite_family` and `crossing_unitInterval_fails_for_step`
  show that finiteness and continuity cannot be dropped.
- `exists_piece_crossing`, `ovchinnikov_crossing`: for convex `D` and `x, y ∈ D`, some
  `j ∈ ovSel f g y` has `g j x ≤ f x` (the one-dimensional lemma along the segment from `x` to
  `y`).
- `lipschitzOnWith_of_isContinuousAffineSelection`: `f` is `K`-Lipschitz on convex `D` when
  `‖(g j).contLinear‖₊ ≤ K` for every `j`.
- `ovchinnikov_max_min_representation`: on a nonempty convex `D`,
  `f = max_{i ≤ k} min_{j ∈ T i} g j`, where `T 0, ..., T k` enumerate exactly the selector sets
  `ovSel f g y` (`y ∈ D`), all nonempty, and `k + 1 ≤ 2 ^ card ι - 1`.
  `ovchinnikov_min_max_representation` is the dual form `f = min_i max_{j ∈ T i} g j`.
- `ovchinnikov_canonical_hdom` and `ovchinnikov_canonical_hypotheses`: the hypotheses `hcov`,
  `hdom` and `hsep` of the package theorems
  `TropicalMaxMinZeroSlabCompiler.ovchinnikov_zero_slab_max_min_exact` and
  `TropicalMaxMinZeroSlabCompiler.ovchinnikov_zero_slab_reluLatticeTree_exact` hold on the subtype
  `D` for the chambers `{x | ovSel f g x = T i}` and the selector sets `T i`.
- `isContinuousAffineSelection_iff_exists_reluLatticeTree`: on a nonempty convex `D`, `f` is a
  continuous selection of the `g j` if and only if some tree computes `f` exactly on `D`. The
  forward direction is `ovchinnikov_zero_slab_exact_of_continuousSelection` (through the package
  theorem); the converse is `isContinuousAffineSelection_of_reluLatticeTree`, which needs neither
  convexity nor nonemptiness. Consequences: `IsContinuousAffineSelection.exists_extension` (such an
  `f` agrees on `D` with a continuous selection of the same pieces on all of `E`),
  `IsContinuousAffineSelection.exists_lipschitz_extension` (the extension is `K`-Lipschitz on `E`
  when every linear part has norm at most `K`) and
  `glued_reluLatticeTree_uniform_approx_of_continuousSelection`.
- `exists_reluLatticeTree_of_closed_affine_cover`: if closed sets `C k` cover the nonempty convex
  `D` and `f = A k` on `D ∩ C k`, a tree over the `A k` computes `f` on `D`. Continuity is not
  assumed; `continuousOn_of_closed_affine_cover` derives it. Instances in a real inner product
  space: `exists_reluLatticeTree_of_closedSignCell_affine` for the closed sign cells
  `ClosedSignCell w b σ` (`isClosed_closedSignCell`, `mem_closedSignCell_signs`), and
  `relu1Layer_exists_reluLatticeTree`: every `relu1Layer c u a b w` equals on all of `E` a tree
  over its `2 ^ m` chamber pieces
  `relu1LayerEffectiveBias c a b σ + ⟪relu1LayerEffectiveSlope u a w σ, x⟫`.
- `exists_reluLatticeTree_of_continuous_chamberwiseAffine`: a continuous `f : E → ℝ` whose
  restriction to `HyperplaneComplement w b` lies in the package's `ChamberwiseAffineSubmodule w b`
  is computed on all of `E` by a tree whose leaves agree with `f` on the open sign cells
  `OpenSignCell w b σ`, provided `w i ≠ 0 ∨ b i ≠ 0` for every `i` (then the complement is dense,
  `dense_hyperplaneComplement`). `degenerate_arrangement_square_not_reluLatticeTree` shows the
  proviso is needed: for `w = 0`, `b = 0` on `ℝ` the complement is empty, `x ↦ x ^ 2` meets the
  membership hypothesis, and no tree over affine leaves computes it.
- Witnesses for the hypotheses of the characterization: `nonconvex_selection_not_reluLatticeTree`
  (`{0, 2}` is not convex, `x ↦ x / 2` is a continuous selection of the constants `0`, `1` on it,
  and no tree computes it), `step_selection_not_reluLatticeTree` (the step
  `if 0 ≤ x then 1 else 0` selects `0`, `1` on `ℝ`, is not continuous, and no tree computes it),
  and `clamp_not_maxAffine_not_minAffine` (`max 0 (min x 1)` is a continuous selection of `0`, `x`,
  `1` and is neither a finite max nor a finite min of affine maps, so both levels are needed).

## Relation to the package

`TropicalMaxMinZeroSlabCompiler` proves the max-min identity and its tree form under `hdom` and
`hsep`, which together are the two inequalities of the conclusion. This module proves that every
continuous selection of finitely many affine maps on a nonempty convex domain supplies that data,
so the compiler's statement about continuous chamberwise-affine specifications holds on convex
domains; `nonconvex_selection_not_reluLatticeTree` shows that it can fail on a non-convex domain.

## Literature

- S. Ovchinnikov, Max-min representation of piecewise linear functions, Beiträge zur Algebra und
  Geometrie 43 (2002) 297-302: the crossing argument and the max-min form on convex domains.
- S. G. Bartels, L. Kuntz, S. Scholtes, Continuous selections of linear functions and nonsmooth
  critical point theory, Nonlinear Analysis 24 (1995) 385-407: continuous selections.
- J. M. Tarela, M. V. Martínez, Region configurations for realizability of lattice piecewise-linear
  models, Mathematical and Computer Modelling 30 (1999) 17-27.
- R. Arora, A. Basu, P. Mianjy, A. Mukherjee, Understanding deep neural networks with rectified
  linear units, ICLR 2018, Theorem 2.1: continuous piecewise-linear functions are ReLU networks.

## Limits

- The statements give no size bound on the tree. The construction (through
  `ovchinnikov_max_min_representation`) uses at most `2 ^ card ι - 1` min-terms of at most `card ι`
  leaves each, as linear chains; no minimality of size or depth is claimed.
- Convexity of `D`, finiteness of the family and continuity cannot be dropped (the witnesses
  above). Otherwise `D` need not be open or closed, and `E` need not be complete or
  finite-dimensional.
- In the open-chamber bridge the leaf attached to a sign pattern whose open cell is empty is
  unconstrained, and `f` must be continuous on all of `E`.
-/

set_option autoImplicit false

namespace AlgebraicInference.Compilers.OvchinnikovContinuousSelection

open scoped Topology
open AlgebraicInference.Compilers.TropicalMaxMinZeroSlabCompiler

noncomputable section

/-! ## The one-dimensional crossing lemma -/

section Crossing1D

/-- One-dimensional crossing lemma. Let `φ` be continuous on `[0, 1]` and suppose that at every
`s ∈ [0, 1]` it equals one of finitely many affine functions `s ↦ a j * s + b j`. Then some `j`
satisfies `b j ≤ φ 0` and `φ 1 ≤ a j + b j`: the piece lies weakly below `φ` at `0` and weakly
above `φ` at `1`. -/
theorem crossing_unitInterval {ι : Type*} [Finite ι] {φ : ℝ → ℝ} {a b : ι → ℝ}
    (hφ : ContinuousOn φ (Set.Icc 0 1))
    (hsel : ∀ s ∈ Set.Icc (0 : ℝ) 1, ∃ j, φ s = a j * s + b j) :
    ∃ j, b j ≤ φ 0 ∧ φ 1 ≤ a j + b j := by
  set T : Set ℝ := {s | ∃ j, b j ≤ φ 0 ∧ φ s ≤ a j * s + b j} with hT
  have hpiece : ∀ j, ContinuousOn (fun t : ℝ => φ t - (a j * t + b j)) (Set.Icc 0 1) :=
    fun j => hφ.sub ((continuousOn_const.mul continuousOn_id).add continuousOn_const)
  have hclosed : IsClosed (T ∩ Set.Icc 0 1) := by
    have hEq : T ∩ Set.Icc 0 1 =
        ⋃ j, (Set.Icc (0 : ℝ) 1 ∩ {s | b j ≤ φ 0 ∧ φ s ≤ a j * s + b j}) := by
      ext s
      simp only [hT, Set.mem_inter_iff, Set.mem_setOf_eq, Set.mem_iUnion]
      constructor
      · rintro ⟨⟨j, hj⟩, hs⟩
        exact ⟨j, hs, hj⟩
      · rintro ⟨j, hs, hj⟩
        exact ⟨⟨j, hj⟩, hs⟩
    rw [hEq]
    refine isClosed_iUnion_of_finite fun j => ?_
    by_cases hj : b j ≤ φ 0
    · have hc := (hpiece j).preimage_isClosed_of_isClosed isClosed_Icc (isClosed_Iic (a := (0 : ℝ)))
      convert hc using 1
      ext s
      simp only [Set.mem_inter_iff, Set.mem_setOf_eq, Set.mem_preimage, Set.mem_Iic, sub_nonpos]
      exact ⟨fun h => ⟨h.1, h.2.2⟩, fun h => ⟨h.1, hj, h.2⟩⟩
    · convert isClosed_empty
      ext s
      simp only [Set.mem_inter_iff, Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false, not_and]
      intro _ h
      exact absurd h hj
  have h0 : (0 : ℝ) ∈ T := by
    obtain ⟨j, hj⟩ := hsel 0 ⟨le_rfl, zero_le_one⟩
    refine ⟨j, ?_, ?_⟩
    · rw [hj]; simp
    · rw [hj]
  have hstep : ∀ s ∈ T ∩ Set.Ico (0 : ℝ) 1, T ∈ 𝓝[>] s := by
    rintro s ⟨⟨q, hq0, hqs⟩, hs0, hs1⟩
    by_contra hnot
    have hfreq : ∃ᶠ u in 𝓝[>] s, u ∉ T := Filter.not_eventually.mp hnot
    have hIoo : ∀ᶠ u in 𝓝[>] s, u ∈ Set.Ioo s 1 := Ioo_mem_nhdsGT hs1
    have hfreq2 : ∃ᶠ u in 𝓝[>] s, ∃ p, u ∉ T ∧ u ∈ Set.Ioo s 1 ∧ φ u = a p * u + b p := by
      refine (hfreq.and_eventually hIoo).mono ?_
      rintro u ⟨huT, hu⟩
      obtain ⟨p, hp⟩ := hsel u ⟨by linarith [hu.1], hu.2.le⟩
      exact ⟨p, huT, hu, hp⟩
    obtain ⟨p, hp⟩ := Filter.frequently_exists.mp hfreq2
    have hps : φ s = a p * s + b p := by
      have hcl : IsClosed (Set.Icc (0 : ℝ) 1 ∩ (fun t => φ t - (a p * t + b p)) ⁻¹' {0}) :=
        (hpiece p).preimage_isClosed_of_isClosed isClosed_Icc isClosed_singleton
      have hfr : ∃ᶠ u in 𝓝[>] s,
          u ∈ Set.Icc (0 : ℝ) 1 ∩ (fun t => φ t - (a p * t + b p)) ⁻¹' {0} := by
        refine hp.mono ?_
        rintro u ⟨_, hu, hpu⟩
        refine ⟨⟨by linarith [hu.1], hu.2.le⟩, ?_⟩
        simp only [Set.mem_preimage, Set.mem_singleton_iff]
        rw [hpu]; ring
      have hmem := hcl.mem_of_frequently_of_tendsto hfr
        (Filter.tendsto_id.mono_left nhdsWithin_le_nhds)
      have h2 := hmem.2
      simp only [Set.mem_preimage, Set.mem_singleton_iff] at h2
      linarith
    obtain ⟨u, huT, hu, hpu⟩ := hp.exists
    have hbp : φ 0 < b p := not_le.mp fun hle => huT ⟨p, hle, hpu.le⟩
    have hqu : a q * u + b q < φ u := not_le.mp fun hle => huT ⟨q, hq0, hle⟩
    have hsu : s < u := hu.1
    have hapq : a q < a p := by
      refine not_le.mp fun hle => ?_
      have hm : (a p - a q) * (u - s) ≤ 0 :=
        mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith)
      nlinarith
    have hm : 0 ≤ (a p - a q) * s := mul_nonneg (by linarith) hs0
    nlinarith
  have hsub := IsClosed.Icc_subset_of_forall_mem_nhdsWithin hclosed h0 hstep
  obtain ⟨j, hj0, hj1⟩ := hsub ⟨zero_le_one, le_rfl⟩
  exact ⟨j, hj0, by simpa using hj1⟩

/-- Finiteness is needed in `crossing_unitInterval`: with the infinite family `a c = 0`, `b c = c`
(`c ∈ ℝ`) the identity `φ s = s` is continuous and selects a piece at every `s`, but no `c` has
`c ≤ φ 0 = 0` and `φ 1 = 1 ≤ c`. -/
theorem crossing_unitInterval_fails_for_infinite_family :
    ∃ (φ : ℝ → ℝ) (a b : ℝ → ℝ), ContinuousOn φ (Set.Icc 0 1) ∧
      (∀ s ∈ Set.Icc (0 : ℝ) 1, ∃ j, φ s = a j * s + b j) ∧
      ¬ ∃ j, b j ≤ φ 0 ∧ φ 1 ≤ a j + b j := by
  refine ⟨fun s => s, fun _ => 0, fun c => c, continuousOn_id, fun s _ => ⟨s, by ring⟩, ?_⟩
  rintro ⟨j, hj0, hj1⟩
  simp only at hj0 hj1
  linarith

/-- Continuity is needed in `crossing_unitInterval`: the step `φ s = if 1 / 2 < s then 1 else 0`
selects one of the constants `0`, `1` (indexed by `Fin 2`) at every `s`, the conclusion fails,
and consequently `φ` is not continuous on `[0, 1]`. -/
theorem crossing_unitInterval_fails_for_step :
    ∃ (φ : ℝ → ℝ) (a b : Fin 2 → ℝ),
      (∀ s ∈ Set.Icc (0 : ℝ) 1, ∃ j, φ s = a j * s + b j) ∧
      ¬ ContinuousOn φ (Set.Icc 0 1) ∧
      ¬ ∃ j, b j ≤ φ 0 ∧ φ 1 ≤ a j + b j := by
  have hsel : ∀ s ∈ Set.Icc (0 : ℝ) 1, ∃ j, (fun s : ℝ => if 1 / 2 < s then (1 : ℝ) else 0) s =
      (fun _ : Fin 2 => (0 : ℝ)) j * s + (![0, 1] : Fin 2 → ℝ) j := by
    intro s _
    by_cases hs : 1 / 2 < s
    · refine ⟨1, ?_⟩
      show (if 1 / 2 < s then (1 : ℝ) else 0) = 0 * s + (![0, 1] : Fin 2 → ℝ) 1
      rw [if_pos hs]
      simp
    · refine ⟨0, ?_⟩
      show (if 1 / 2 < s then (1 : ℝ) else 0) = 0 * s + (![0, 1] : Fin 2 → ℝ) 0
      rw [if_neg hs]
      simp
  have hfail : ¬ ∃ j, (![0, 1] : Fin 2 → ℝ) j ≤
      (fun s : ℝ => if 1 / 2 < s then (1 : ℝ) else 0) 0 ∧
      (fun s : ℝ => if 1 / 2 < s then (1 : ℝ) else 0) 1 ≤
        (fun _ : Fin 2 => (0 : ℝ)) j + (![0, 1] : Fin 2 → ℝ) j := by
    rintro ⟨j, hj0, hj1⟩
    norm_num at hj0 hj1
    linarith
  exact ⟨_, _, _, hsel, fun hc => hfail (crossing_unitInterval hc hsel), hfail⟩

end Crossing1D

/-! ## Continuous selections: crossing, Lipschitz bound, max-min and min-max forms -/

section Selection

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- `f` is a continuous selection of the affine pieces `g j` on `D`: `f` is continuous on `D`
and at every point of `D` it equals one of the pieces. -/
def IsContinuousAffineSelection {ι : Type*} (D : Set E) (f : E → ℝ) (g : ι → E →ᴬ[ℝ] ℝ) :
    Prop :=
  ContinuousOn f D ∧ ∀ x ∈ D, ∃ j, f x = g j x

/-- The selector set at `y`: the pieces lying weakly above `f` at `y`. -/
def ovSel {ι : Type*} [Fintype ι] (f : E → ℝ) (g : ι → E →ᴬ[ℝ] ℝ) (y : E) : Finset ι :=
  Finset.univ.filter fun j => f y ≤ g j y

/-- Membership in the selector set. -/
theorem mem_ovSel {ι : Type*} [Fintype ι] {f : E → ℝ} {g : ι → E →ᴬ[ℝ] ℝ} {y : E} {j : ι} :
    j ∈ ovSel f g y ↔ f y ≤ g j y := by
  simp [ovSel]

/-- Every piece of the selector set at `y` lies weakly above `f` at `y` (the package hypothesis
`hdom` for the canonical data, by definition). -/
theorem ovchinnikov_canonical_hdom {ι : Type*} [Fintype ι] (f : E → ℝ) (g : ι → E →ᴬ[ℝ] ℝ)
    (y : E) : ∀ j ∈ ovSel f g y, f y ≤ g j y :=
  fun _ hj => mem_ovSel.1 hj

/-- Crossing lemma for a continuous selection on a convex set, for any finite family of pieces:
for `x, y ∈ D` some piece satisfies `f y ≤ g j y` and `g j x ≤ f x`. -/
theorem exists_piece_crossing {ι : Type*} [Finite ι] {D : Set E} (hD : Convex ℝ D)
    {f : E → ℝ} {g : ι → E →ᴬ[ℝ] ℝ} (hsel : IsContinuousAffineSelection D f g)
    {x y : E} (hx : x ∈ D) (hy : y ∈ D) :
    ∃ j, f y ≤ g j y ∧ g j x ≤ f x := by
  have hmaps : Set.MapsTo (fun s : ℝ => AffineMap.lineMap x y s) (Set.Icc 0 1) D :=
    fun s hs => hD.lineMap_mem hx hy hs
  have hφ : ContinuousOn (fun s : ℝ => f (AffineMap.lineMap x y s)) (Set.Icc 0 1) :=
    hsel.1.comp AffineMap.lineMap_continuous.continuousOn hmaps
  have hsel1 : ∀ s ∈ Set.Icc (0 : ℝ) 1, ∃ j, f (AffineMap.lineMap x y s) =
      (fun j => g j y - g j x) j * s + (fun j => g j x) j := by
    intro s hs
    obtain ⟨j, hj⟩ := hsel.2 _ (hmaps hs)
    refine ⟨j, ?_⟩
    rw [hj, ContinuousAffineMap.apply_lineMap, AffineMap.lineMap_apply_ring']
    ring
  obtain ⟨j, hj0, hj1⟩ := crossing_unitInterval hφ hsel1
  refine ⟨j, ?_, ?_⟩
  · simp only [AffineMap.lineMap_apply_one] at hj1
    linarith
  · simpa only [AffineMap.lineMap_apply_zero] using hj0

/-- Crossing lemma (the package hypothesis `hsep` for the canonical data): for `x, y ∈ D` some
piece of the selector set at `y` lies weakly below `f` at `x`. -/
theorem ovchinnikov_crossing {ι : Type*} [Fintype ι] {D : Set E} (hD : Convex ℝ D)
    {f : E → ℝ} {g : ι → E →ᴬ[ℝ] ℝ} (hsel : IsContinuousAffineSelection D f g)
    {x y : E} (hx : x ∈ D) (hy : y ∈ D) :
    ∃ j ∈ ovSel f g y, g j x ≤ f x := by
  obtain ⟨j, hjy, hjx⟩ := exists_piece_crossing hD hsel hx hy
  exact ⟨j, mem_ovSel.2 hjy, hjx⟩

/-- A continuous selection of affine pieces on a convex set is `K`-Lipschitz there whenever every
piece has linear part of operator norm at most `K`. -/
theorem lipschitzOnWith_of_isContinuousAffineSelection {ι : Type*} [Fintype ι]
    {D : Set E} (hD : Convex ℝ D) {f : E → ℝ} {g : ι → E →ᴬ[ℝ] ℝ}
    (hsel : IsContinuousAffineSelection D f g)
    {K : NNReal} (hK : ∀ j, ‖(g j).contLinear‖₊ ≤ K) :
    LipschitzOnWith K f D := by
  refine LipschitzOnWith.of_le_add_mul K fun x hx y hy => ?_
  obtain ⟨j, hjx, hjy⟩ := exists_piece_crossing hD hsel hy hx
  have hlin : g j x - g j y = (g j).contLinear (x - y) := by
    simpa only [vsub_eq_sub] using ((g j).contLinear_map_vsub x y).symm
  have hKj : ‖(g j).contLinear‖ ≤ (K : ℝ) := by exact_mod_cast hK j
  have hbound : (g j).contLinear (x - y) ≤ K * dist x y := by
    calc (g j).contLinear (x - y) ≤ ‖(g j).contLinear (x - y)‖ := Real.le_norm_self _
      _ ≤ ‖(g j).contLinear‖ * ‖x - y‖ := (g j).contLinear.le_opNorm _
      _ ≤ K * ‖x - y‖ := by gcongr
      _ = K * dist x y := by rw [dist_eq_norm]
  linarith

/-- Ovchinnikov's max-min representation without selector hypotheses. On a nonempty convex `D`, a
continuous selection `f` of finitely many affine pieces equals `max_{i ≤ k} min_{j ∈ T i} g j`,
where the nonempty sets `T 0, ..., T k` are exactly the selector sets `ovSel f g y` with
`y ∈ D`, and `k + 1 ≤ 2 ^ card ι - 1`. -/
theorem ovchinnikov_max_min_representation {ι : Type*} [Fintype ι]
    {D : Set E} (hD : Convex ℝ D) (hne : D.Nonempty) {f : E → ℝ} {g : ι → E →ᴬ[ℝ] ℝ}
    (hsel : IsContinuousAffineSelection D f g) :
    ∃ (k : ℕ) (T : Fin (k + 1) → Finset ι) (hT : ∀ i, (T i).Nonempty),
      (∀ i, ∃ y ∈ D, T i = ovSel f g y) ∧
      (∀ y ∈ D, ∃ i, T i = ovSel f g y) ∧
      k + 1 ≤ 2 ^ Fintype.card ι - 1 ∧
      ∀ x ∈ D, f x = (Finset.univ : Finset (Fin (k + 1))).sup' Finset.univ_nonempty
        (fun i => (T i).inf' (hT i) (fun j => g j x)) := by
  classical
  set S : Finset (Finset ι) := Finset.univ.filter (fun U => ∃ y ∈ D, ovSel f g y = U) with hS
  have hmem : ∀ y ∈ D, ovSel f g y ∈ S := fun y hy => by
    simp only [hS, Finset.mem_filter, Finset.mem_univ, true_and]
    exact ⟨y, hy, rfl⟩
  have hsel_ne : ∀ y ∈ D, (ovSel f g y).Nonempty := fun y hy => by
    obtain ⟨j, hj⟩ := hsel.2 y hy
    exact ⟨j, mem_ovSel.2 hj.le⟩
  have hmem_ne : ∀ U ∈ S, U.Nonempty := by
    intro U hU
    simp only [hS, Finset.mem_filter, Finset.mem_univ, true_and] at hU
    obtain ⟨y, hy, rfl⟩ := hU
    exact hsel_ne y hy
  obtain ⟨y₀, hy₀⟩ := hne
  have hcard_pos : S.card ≠ 0 := Finset.card_ne_zero.2 ⟨_, hmem y₀ hy₀⟩
  obtain ⟨k, hk⟩ := Nat.exists_eq_add_one_of_ne_zero hcard_pos
  let e : S ≃ Fin (k + 1) := S.equivFin.trans (finCongr hk)
  let T : Fin (k + 1) → Finset ι := fun i => (e.symm i).1
  have hTmem : ∀ i, T i ∈ S := fun i => (e.symm i).2
  have hT : ∀ i, (T i).Nonempty := fun i => hmem_ne _ (hTmem i)
  have hTsel : ∀ i, ∃ y ∈ D, T i = ovSel f g y := by
    intro i
    have h := hTmem i
    simp only [hS, Finset.mem_filter, Finset.mem_univ, true_and] at h
    obtain ⟨y, hy, hyT⟩ := h
    exact ⟨y, hy, hyT.symm⟩
  have hTsurj : ∀ y ∈ D, ∃ i, T i = ovSel f g y := by
    intro y hy
    refine ⟨e ⟨ovSel f g y, hmem y hy⟩, ?_⟩
    simp [T]
  refine ⟨k, T, hT, hTsel, hTsurj, ?_, ?_⟩
  · have hsub : S ⊆ (Finset.univ : Finset (Finset ι)).erase ∅ := by
      intro U hU
      rw [Finset.mem_erase]
      exact ⟨(hmem_ne U hU).ne_empty, Finset.mem_univ _⟩
    have h1 := Finset.card_le_card hsub
    rw [Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ,
      Fintype.card_finset] at h1
    omega
  · intro x hx
    apply le_antisymm
    · obtain ⟨i, hi⟩ := hTsurj x hx
      refine le_trans ?_
        (Finset.le_sup' (fun i => (T i).inf' (hT i) (fun j => g j x)) (Finset.mem_univ i))
      rw [Finset.le_inf'_iff]
      intro j hj
      rw [hi] at hj
      exact mem_ovSel.1 hj
    · rw [Finset.sup'_le_iff]
      intro i _
      obtain ⟨y, hy, hTy⟩ := hTsel i
      obtain ⟨j, hj, hjx⟩ := ovchinnikov_crossing hD hsel hx hy
      rw [← hTy] at hj
      exact le_trans (Finset.inf'_le _ hj) hjx

/-- `inf'` of the negatives is the negative of `sup'`. -/
private lemma inf'_neg_eq {α : Type*} (s : Finset α) (H : s.Nonempty) (u : α → ℝ) :
    s.inf' H (fun a => -u a) = -s.sup' H u := by
  apply le_antisymm
  · rw [le_neg, Finset.sup'_le_iff]
    intro a ha
    rw [le_neg]
    exact Finset.inf'_le (fun a => -u a) ha
  · rw [Finset.le_inf'_iff]
    intro a ha
    rw [neg_le_neg_iff]
    exact Finset.le_sup' u ha

/-- `sup'` of the negatives is the negative of `inf'`. -/
private lemma sup'_neg_eq {α : Type*} (s : Finset α) (H : s.Nonempty) (u : α → ℝ) :
    s.sup' H (fun a => -u a) = -s.inf' H u := by
  apply le_antisymm
  · rw [Finset.sup'_le_iff]
    intro a ha
    rw [neg_le_neg_iff]
    exact Finset.inf'_le u ha
  · rw [neg_le, Finset.le_inf'_iff]
    intro a ha
    rw [neg_le]
    exact Finset.le_sup' (fun a => -u a) ha

/-- Negating `f` and every piece preserves the selection property. -/
theorem IsContinuousAffineSelection.neg {ι : Type*} {D : Set E} {f : E → ℝ}
    {g : ι → E →ᴬ[ℝ] ℝ} (hsel : IsContinuousAffineSelection D f g) :
    IsContinuousAffineSelection D (fun x => -f x) (fun j => -g j) := by
  refine ⟨hsel.1.neg, fun x hx => ?_⟩
  obtain ⟨j, hj⟩ := hsel.2 x hx
  exact ⟨j, by simp only [ContinuousAffineMap.neg_apply, hj]⟩

/-- Dual min-max representation: on a nonempty convex `D`, a continuous selection `f` of finitely
many affine pieces equals `min_{i ≤ k} max_{j ∈ T i} g j` for nonempty sets `T i`, with
`k + 1 ≤ 2 ^ card ι - 1`. -/
theorem ovchinnikov_min_max_representation {ι : Type*} [Fintype ι]
    {D : Set E} (hD : Convex ℝ D) (hne : D.Nonempty) {f : E → ℝ} {g : ι → E →ᴬ[ℝ] ℝ}
    (hsel : IsContinuousAffineSelection D f g) :
    ∃ (k : ℕ) (T : Fin (k + 1) → Finset ι) (hT : ∀ i, (T i).Nonempty),
      k + 1 ≤ 2 ^ Fintype.card ι - 1 ∧
      ∀ x ∈ D, f x = (Finset.univ : Finset (Fin (k + 1))).inf' Finset.univ_nonempty
        (fun i => (T i).sup' (hT i) (fun j => g j x)) := by
  obtain ⟨k, T, hT, -, -, hcard, hrep⟩ := ovchinnikov_max_min_representation hD hne hsel.neg
  refine ⟨k, T, hT, hcard, fun x hx => ?_⟩
  have h := hrep x hx
  simp only [ContinuousAffineMap.neg_apply, inf'_neg_eq, sup'_neg_eq] at h
  linarith

end Selection

/-! ## Pure-ReLU lattice trees: characterization, extension, closed covers -/

section Trees

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- An exact lattice expression evaluates to the value of one of its leaves. -/
theorem evalExactLattice_exists_leaf {α : Type*} (u : α → ℝ) (t : LatticeTree α) :
    ∃ a, evalExactLattice u t = u a := by
  induction t with
  | leaf a => exact ⟨a, rfl⟩
  | minNode l r ihl ihr =>
    rcases min_choice (evalExactLattice u l) (evalExactLattice u r) with h | h
    · obtain ⟨a, ha⟩ := ihl
      exact ⟨a, by simp only [evalExactLattice]; rw [h, ha]⟩
    · obtain ⟨a, ha⟩ := ihr
      exact ⟨a, by simp only [evalExactLattice]; rw [h, ha]⟩
  | maxNode l r ihl ihr =>
    rcases max_choice (evalExactLattice u l) (evalExactLattice u r) with h | h
    · obtain ⟨a, ha⟩ := ihl
      exact ⟨a, by simp only [evalExactLattice]; rw [h, ha]⟩
    · obtain ⟨a, ha⟩ := ihr
      exact ⟨a, by simp only [evalExactLattice]; rw [h, ha]⟩

/-- Converse direction: if a tree over the pieces computes `f` on `D`, then `f` is a continuous
selection of the pieces on `D`. Neither convexity nor nonemptiness of `D` is used. -/
theorem isContinuousAffineSelection_of_reluLatticeTree {ι : Type*} {D : Set E} {f : E → ℝ}
    {g : ι → E →ᴬ[ℝ] ℝ} (tree : LatticeTree ι)
    (htree : ∀ x ∈ D, evalReLULatticeTree (fun j => g j x) tree = f x) :
    IsContinuousAffineSelection D f g := by
  refine ⟨?_, fun x hx => ?_⟩
  · exact (evalReLULatticeTree_continuous tree (fun j x => g j x)
      (fun j => (g j).continuous)).continuousOn.congr (fun x hx => (htree x hx).symm)
  · obtain ⟨j, hj⟩ := evalExactLattice_exists_leaf (fun j => g j x) tree
    refine ⟨j, ?_⟩
    rw [← htree x hx, evalReLULatticeTree_eq_exactLattice, hj]

/-- The canonical data meets the hypotheses `hcov`, `hdom` and `hsep` of the package theorems
`ovchinnikov_zero_slab_max_min_exact` and `ovchinnikov_zero_slab_reluLatticeTree_exact` on the
subtype `D`: the index type is `Fin (k + 1)`, the selector sets `T c` are nonempty, and the
chamber of `c` is `{y : D | ovSel f g y = T c}`. -/
theorem ovchinnikov_canonical_hypotheses {ι : Type*} [Fintype ι]
    {D : Set E} (hD : Convex ℝ D) (hne : D.Nonempty) {f : E → ℝ} {g : ι → E →ᴬ[ℝ] ℝ}
    (hsel : IsContinuousAffineSelection D f g) :
    ∃ (k : ℕ) (T : Fin (k + 1) → Finset ι), (∀ i, (T i).Nonempty) ∧
      (∀ x : D, ∃ c ∈ (Finset.univ : Finset (Fin (k + 1))),
        x ∈ {y : D | ovSel f g y = T c}) ∧
      (∀ c ∈ (Finset.univ : Finset (Fin (k + 1))), ∀ x ∈ {y : D | ovSel f g y = T c},
        ∀ j ∈ T c, f x ≤ g j x) ∧
      (∀ c ∈ (Finset.univ : Finset (Fin (k + 1))), ∀ x : D, ∃ j ∈ T c, g j x ≤ f x) := by
  obtain ⟨k, T, hT, hTsel, hTsurj, -, -⟩ := ovchinnikov_max_min_representation hD hne hsel
  refine ⟨k, T, hT, fun x => ?_, fun c _ x hx j hj => ?_, fun c _ x => ?_⟩
  · obtain ⟨i, hi⟩ := hTsurj x x.2
    exact ⟨i, Finset.mem_univ _, hi.symm⟩
  · simp only [Set.mem_setOf_eq] at hx
    rw [← hx] at hj
    exact mem_ovSel.1 hj
  · obtain ⟨y, hy, hTy⟩ := hTsel c
    obtain ⟨j, hj, hjx⟩ := ovchinnikov_crossing hD hsel x.2 hy
    exact ⟨j, by rw [hTy]; exact hj, hjx⟩

/-- Forward direction: every continuous selection of finitely many affine pieces on a nonempty
convex `D` is computed exactly on `D` by a pure-ReLU lattice tree over the pieces. Proved through
`ovchinnikov_zero_slab_reluLatticeTree_exact` with `ovchinnikov_canonical_hypotheses`. -/
theorem ovchinnikov_zero_slab_exact_of_continuousSelection {ι : Type*} [Fintype ι]
    {D : Set E} (hD : Convex ℝ D) (hne : D.Nonempty) {f : E → ℝ} {g : ι → E →ᴬ[ℝ] ℝ}
    (hsel : IsContinuousAffineSelection D f g) :
    ∃ tree : LatticeTree ι, ∀ x ∈ D, evalReLULatticeTree (fun j => g j x) tree = f x := by
  obtain ⟨k, T, hT, hcov, hdom, hsep⟩ := ovchinnikov_canonical_hypotheses hD hne hsel
  obtain ⟨tree, htree⟩ := ovchinnikov_zero_slab_reluLatticeTree_exact
    (fun c => {y : D | ovSel f g y = T c}) Finset.univ Finset.univ_nonempty T hT
    (fun x : D => f x) (fun j x => g j x) hcov hdom hsep
  exact ⟨tree, fun x hx => htree ⟨x, hx⟩⟩

/-- Characterization: on a nonempty convex `D`, `f` is a continuous selection of the affine pieces
`g j` if and only if some pure-ReLU lattice tree over the leaves `g j` computes `f` on `D`. -/
theorem isContinuousAffineSelection_iff_exists_reluLatticeTree {ι : Type*} [Fintype ι]
    {D : Set E} (hD : Convex ℝ D) (hne : D.Nonempty) (f : E → ℝ) (g : ι → E →ᴬ[ℝ] ℝ) :
    IsContinuousAffineSelection D f g ↔
      ∃ tree : LatticeTree ι, ∀ x ∈ D, evalReLULatticeTree (fun j => g j x) tree = f x :=
  ⟨ovchinnikov_zero_slab_exact_of_continuousSelection hD hne,
    fun ⟨tree, htree⟩ => isContinuousAffineSelection_of_reluLatticeTree tree htree⟩

/-- A continuous selection of finitely many affine pieces on a nonempty convex `D` agrees on `D`
with a continuous selection of the same pieces on all of `E` (the tree evaluation). -/
theorem IsContinuousAffineSelection.exists_extension {ι : Type*} [Fintype ι]
    {D : Set E} (hD : Convex ℝ D) (hne : D.Nonempty) {f : E → ℝ} {g : ι → E →ᴬ[ℝ] ℝ}
    (hsel : IsContinuousAffineSelection D f g) :
    ∃ F : E → ℝ, IsContinuousAffineSelection Set.univ F g ∧ Set.EqOn F f D := by
  obtain ⟨tree, htree⟩ := ovchinnikov_zero_slab_exact_of_continuousSelection hD hne hsel
  exact ⟨fun x => evalReLULatticeTree (fun j => g j x) tree,
    isContinuousAffineSelection_of_reluLatticeTree tree (fun x _ => rfl), htree⟩

/-- A continuous selection of finitely many affine pieces on a nonempty convex `D` agrees on `D`
with a continuous selection of the same pieces on all of `E` that is `K`-Lipschitz on `E`, whenever
every piece has linear part of operator norm at most `K`. -/
theorem IsContinuousAffineSelection.exists_lipschitz_extension {ι : Type*} [Fintype ι]
    {D : Set E} (hD : Convex ℝ D) (hne : D.Nonempty) {f : E → ℝ} {g : ι → E →ᴬ[ℝ] ℝ}
    (hsel : IsContinuousAffineSelection D f g)
    {K : NNReal} (hK : ∀ j, ‖(g j).contLinear‖₊ ≤ K) :
    ∃ F : E → ℝ, IsContinuousAffineSelection Set.univ F g ∧ Set.EqOn F f D ∧
      LipschitzWith K F := by
  obtain ⟨F, hF, hEq⟩ := hsel.exists_extension hD hne
  exact ⟨F, hF, hEq,
    lipschitzOnWith_univ.mp (lipschitzOnWith_of_isContinuousAffineSelection convex_univ hF hK)⟩

/-- Uniform approximation without selector hypotheses: if a continuous selection `f₀` of the pieces
is within `ε` of `f` on a nonempty convex `D`, some tree over the pieces is within `ε` of `f` on
`D`. -/
theorem glued_reluLatticeTree_uniform_approx_of_continuousSelection {ι : Type*} [Fintype ι]
    {D : Set E} (hD : Convex ℝ D) (hne : D.Nonempty) {f₀ f : E → ℝ} {g : ι → E →ᴬ[ℝ] ℝ}
    (hsel : IsContinuousAffineSelection D f₀ g) {ε : ℝ} (hε : ∀ x ∈ D, |f₀ x - f x| ≤ ε) :
    ∃ tree : LatticeTree ι, ∀ x ∈ D,
      |evalReLULatticeTree (fun j => g j x) tree - f x| ≤ ε := by
  obtain ⟨tree, htree⟩ := ovchinnikov_zero_slab_exact_of_continuousSelection hD hne hsel
  exact ⟨tree, fun x hx => by rw [htree x hx]; exact hε x hx⟩

/-- A function that agrees with a continuous affine map on each of finitely many closed sets
covering `D` is continuous on `D`. -/
theorem continuousOn_of_closed_affine_cover {ι : Type*} [Finite ι]
    (C : ι → Set E) (hC : ∀ k, IsClosed (C k)) (A : ι → E →ᴬ[ℝ] ℝ)
    {D : Set E} (hcov : D ⊆ ⋃ k, C k)
    {f : E → ℝ} (haff : ∀ k, ∀ x ∈ D, x ∈ C k → f x = A k x) :
    ContinuousOn f D := by
  intro x hx
  rw [ContinuousWithinAt, tendsto_nhds]
  intro U hU hfx
  have h1 : ∀ᶠ y in 𝓝 x, ∀ k, x ∈ C k → A k y ∈ U := by
    refine Filter.eventually_all.2 fun k => ?_
    by_cases hk : x ∈ C k
    · have hAk : A k x ∈ U := by rw [← haff k x hx hk]; exact hfx
      exact Filter.mem_of_superset
        ((A k).continuous.continuousAt.preimage_mem_nhds (hU.mem_nhds hAk)) fun y hy _ => hy
    · exact Filter.Eventually.of_forall fun y h => absurd h hk
  have h2 : ∀ᶠ y in 𝓝 x, ∀ k, x ∉ C k → y ∉ C k := by
    refine Filter.eventually_all.2 fun k => ?_
    by_cases hk : x ∈ C k
    · exact Filter.Eventually.of_forall fun y h => absurd hk h
    · exact Filter.mem_of_superset ((hC k).isOpen_compl.mem_nhds hk) fun y hy _ => hy
  have h3 : ∀ᶠ y in 𝓝[D] x, y ∈ D := self_mem_nhdsWithin
  filter_upwards [nhdsWithin_le_nhds h1, nhdsWithin_le_nhds h2, h3] with y hy1 hy2 hy3
  obtain ⟨k, hk⟩ := Set.mem_iUnion.1 (hcov hy3)
  have hxk : x ∈ C k := by
    by_contra hxk
    exact hy2 k hxk hk
  show f y ∈ U
  rw [haff k y hy3 hk]
  exact hy1 k hxk

/-- A function that agrees with `A k` on `D ∩ C k`, for finitely many closed sets `C k` covering
`D`, is a continuous selection of the `A k` on `D`. -/
theorem isContinuousAffineSelection_of_closed_affine_cover {ι : Type*} [Finite ι]
    (C : ι → Set E) (hC : ∀ k, IsClosed (C k)) (A : ι → E →ᴬ[ℝ] ℝ)
    {D : Set E} (hcov : D ⊆ ⋃ k, C k)
    {f : E → ℝ} (haff : ∀ k, ∀ x ∈ D, x ∈ C k → f x = A k x) :
    IsContinuousAffineSelection D f A := by
  refine ⟨continuousOn_of_closed_affine_cover C hC A hcov haff, fun x hx => ?_⟩
  obtain ⟨k, hk⟩ := Set.mem_iUnion.1 (hcov hx)
  exact ⟨k, haff k x hx hk⟩

/-- Closed-cover form: if finitely many closed sets `C k` cover the nonempty convex `D` and
`f = A k` on `D ∩ C k`, then some pure-ReLU lattice tree over the `A k` computes `f` on `D`. -/
theorem exists_reluLatticeTree_of_closed_affine_cover {ι : Type*} [Fintype ι]
    (C : ι → Set E) (hC : ∀ k, IsClosed (C k)) (A : ι → E →ᴬ[ℝ] ℝ)
    {D : Set E} (hD : Convex ℝ D) (hne : D.Nonempty) (hcov : D ⊆ ⋃ k, C k)
    {f : E → ℝ} (haff : ∀ k, ∀ x ∈ D, x ∈ C k → f x = A k x) :
    ∃ tree : LatticeTree ι, ∀ x ∈ D, evalReLULatticeTree (fun k => A k x) tree = f x :=
  ovchinnikov_zero_slab_exact_of_continuousSelection hD hne
    (isContinuousAffineSelection_of_closed_affine_cover C hC A hcov haff)

end Trees

/-! ## Closed sign cells and one-hidden-layer ReLU networks -/

section SignCells

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

open AlgebraicInference.Foundations.ReLUArbitraryDimWall (ClosedSignCell relu1Layer)
open AlgebraicInference.Foundations.ZaslavskyAndDepthL
open AlgebraicInference.Foundations.Sharpness2D
open AlgebraicInference.Foundations.ReLUArbitraryDimWall
open AlgebraicInference.Foundations.FiniteStoneZaslavskyCore
open AlgebraicInference.Compilers.ChamberwiseAffineAndGLUCompiler
  (relu1LayerEffectiveBias relu1LayerEffectiveSlope relu1Layer_eq_effective_on_closedSignCell)

/-- Closed sign cells are closed. -/
theorem isClosed_closedSignCell {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ) (σ : Fin m → Bool) :
    IsClosed (ClosedSignCell w b σ) := by
  have hEq : ClosedSignCell w b σ = ⋂ i, {x : E | if σ i then 0 ≤ inner ℝ (w i) x + b i
      else inner ℝ (w i) x + b i ≤ 0} := by
    ext x
    simp only [ClosedSignCell, Set.mem_setOf_eq, Set.mem_iInter]
  rw [hEq]
  refine isClosed_iInter fun i => ?_
  have hc : Continuous fun x : E => inner ℝ (w i) x + b i :=
    (continuous_const.inner continuous_id).add continuous_const
  by_cases h : σ i = true
  · simp only [h, ↓reduceIte]
    exact isClosed_le continuous_const hc
  · simp only [h, Bool.false_eq_true, ↓reduceIte]
    exact isClosed_le hc continuous_const

/-- Every point lies in the closed sign cell of its own sign pattern
`i ↦ decide (0 ≤ ⟪w i, x⟫ + b i)`. -/
theorem mem_closedSignCell_signs {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ) (x : E) :
    x ∈ ClosedSignCell w b (fun i => decide (0 ≤ inner ℝ (w i) x + b i)) := by
  simp only [ClosedSignCell, Set.mem_setOf_eq]
  intro i
  by_cases h : 0 ≤ inner ℝ (w i) x + b i
  · simp [h]
  · simp only [h, decide_false, Bool.false_eq_true, ↓reduceIte]
    exact (not_le.mp h).le

/-- Sign-cell form: if `f = A σ` on `D ∩ ClosedSignCell w b σ` for every sign pattern `σ`, with `D`
nonempty and convex, then some pure-ReLU lattice tree over the `A σ` computes `f` on `D`. -/
theorem exists_reluLatticeTree_of_closedSignCell_affine {m : ℕ} (w : Fin m → E)
    (b : Fin m → ℝ) (A : (Fin m → Bool) → E →ᴬ[ℝ] ℝ) {D : Set E} (hD : Convex ℝ D)
    (hne : D.Nonempty) {f : E → ℝ}
    (haff : ∀ σ, ∀ x ∈ D, x ∈ ClosedSignCell w b σ → f x = A σ x) :
    ∃ tree : LatticeTree (Fin m → Bool), ∀ x ∈ D,
      evalReLULatticeTree (fun σ => A σ x) tree = f x :=
  exists_reluLatticeTree_of_closed_affine_cover (ClosedSignCell w b)
    (isClosed_closedSignCell w b) A hD hne
    (fun x _ => Set.mem_iUnion.2 ⟨_, mem_closedSignCell_signs w b x⟩) haff

/-- The affine functional `x ↦ c + ⟪v, x⟫` as a continuous affine map. -/
def innerAffine (c : ℝ) (v : E) : E →ᴬ[ℝ] ℝ :=
  ContinuousAffineMap.const ℝ E c + (innerSL ℝ v).toContinuousAffineMap

/-- Evaluation of `innerAffine`. -/
theorem innerAffine_apply (c : ℝ) (v x : E) : innerAffine c v x = c + inner ℝ v x := by
  simp [innerAffine]

/-- Every one-hidden-layer network `relu1Layer c u a b w` equals, on all of `E`, a pure-ReLU lattice
tree (with no skip connection) over its chamber pieces
`relu1LayerEffectiveBias c a b σ + ⟪relu1LayerEffectiveSlope u a w σ, x⟫`, `σ : Fin m → Bool`. -/
theorem relu1Layer_exists_reluLatticeTree {m : ℕ}
    (c : ℝ) (u : E) (a b : Fin m → ℝ) (w : Fin m → E) :
    ∃ tree : LatticeTree (Fin m → Bool), ∀ x : E,
      evalReLULatticeTree
        (fun σ => relu1LayerEffectiveBias c a b σ + inner ℝ (relu1LayerEffectiveSlope u a w σ) x)
        tree = relu1Layer c u a b w x := by
  obtain ⟨tree, htree⟩ := exists_reluLatticeTree_of_closedSignCell_affine w b
    (fun σ => innerAffine (relu1LayerEffectiveBias c a b σ) (relu1LayerEffectiveSlope u a w σ))
    convex_univ Set.univ_nonempty
    (fun σ x _ hx => by
      rw [innerAffine_apply]
      exact relu1Layer_eq_effective_on_closedSignCell c u a b w σ hx)
  refine ⟨tree, fun x => ?_⟩
  simpa only [innerAffine_apply] using htree x (Set.mem_univ x)

end SignCells

/-! ## Open chambers: the package's chamberwise-affine functions -/

section OpenChambers

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

open AlgebraicInference.Foundations.FiniteStoneZaslavskyCore
  (HyperplaneComplement ChamberwiseAffineSubmodule signProfile hyperplaneGuardAlgebra
    signProfile_strict_ineq mem_classCell_hyperplaneGuard_iff_strict_signs)
open VerificationKernel.Mechanics.Topology (guardQuotientMap)

/-- The open sign cell of the arrangement `{⟪w i, x⟫ + b i = 0}` with strict signs `σ`. -/
def OpenSignCell {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ) (σ : Fin m → Bool) : Set E :=
  {x : E | ∀ i : Fin m, if σ i then 0 < inner ℝ (w i) x + b i else inner ℝ (w i) x + b i < 0}

/-- Points of an open sign cell lie off every hyperplane of the arrangement. -/
theorem ne_zero_of_mem_openSignCell {m : ℕ} {w : Fin m → E} {b : Fin m → ℝ}
    {σ : Fin m → Bool} {x : E} (hx : x ∈ OpenSignCell w b σ) (i : Fin m) :
    inner ℝ (w i) x + b i ≠ 0 := by
  have h := hx i
  cases hσ : σ i
  · simp only [hσ, Bool.false_eq_true, ↓reduceIte] at h
    exact h.ne
  · simp only [hσ, ↓reduceIte] at h
    exact h.ne'

/-- If the restriction of `f` to `HyperplaneComplement w b` lies in
`ChamberwiseAffineSubmodule w b`, then on each open sign cell `f` agrees with a continuous affine
map. -/
theorem exists_affine_on_openSignCell_of_mem_chamberwiseAffine {m : ℕ} (w : Fin m → E)
    (b : Fin m → ℝ) {f : E → ℝ}
    (hcw : (fun x : HyperplaneComplement w b => f x.1) ∈ ChamberwiseAffineSubmodule w b)
    (σ : Fin m → Bool) :
    ∃ A : E →ᴬ[ℝ] ℝ, ∀ x ∈ OpenSignCell w b σ, f x = A x := by
  by_cases hne : (OpenSignCell w b σ).Nonempty
  · obtain ⟨x₀, hx₀⟩ := hne
    let p₀ : HyperplaneComplement w b := ⟨x₀, ne_zero_of_mem_openSignCell hx₀⟩
    have hsig : signProfile w b p₀ = σ := by
      funext i
      have h1 := signProfile_strict_ineq w b p₀ i
      have h2 := hx₀ i
      cases hs : signProfile w b p₀ i <;> cases hσ : σ i <;>
        simp only [hs, hσ, Bool.false_eq_true, ↓reduceIte] at h1 h2 ⊢ <;> linarith
    obtain ⟨c, u, hcu⟩ := hcw (guardQuotientMap (hyperplaneGuardAlgebra w b) p₀)
    refine ⟨innerAffine c u, fun x hx => ?_⟩
    have hmem := (mem_classCell_hyperplaneGuard_iff_strict_signs w b p₀
      ⟨x, ne_zero_of_mem_openSignCell hx⟩).2 (by rw [hsig]; exact hx)
    rw [innerAffine_apply]
    exact hcu ⟨x, ne_zero_of_mem_openSignCell hx⟩ hmem
  · exact ⟨0, fun x hx => absurd ⟨x, hx⟩ hne⟩

/-- The complement of `{x | ⟪v, x⟫ + c = 0}` is dense unless `v = 0` and `c = 0`. -/
private lemma dense_ne_hyperplane (v : E) (c : ℝ) (h : v ≠ 0 ∨ c ≠ 0) :
    Dense {x : E | inner ℝ v x + c ≠ 0} := by
  rcases eq_or_ne v 0 with hv | hv
  · have hc : c ≠ 0 := h.resolve_left (not_not.mpr hv)
    have hU : {x : E | inner ℝ v x + c ≠ 0} = Set.univ := by
      ext x
      simp [hv, hc]
    rw [hU]
    exact dense_univ
  · rw [← compl_compl {x : E | inner ℝ v x + c ≠ 0}, ← interior_eq_empty_iff_dense_compl,
      Set.eq_empty_iff_forall_notMem]
    intro x hx
    rw [mem_interior_iff_mem_nhds, Metric.mem_nhds_iff] at hx
    obtain ⟨ε, hε, hball⟩ := hx
    have hvpos : 0 < ‖v‖ := norm_pos_iff.mpr hv
    have htpos : 0 < ε / (2 * ‖v‖) := by positivity
    have hmem_x := hball (Metric.mem_ball_self hε)
    have hmem_y : x + (ε / (2 * ‖v‖)) • v ∈ {x : E | inner ℝ v x + c ≠ 0}ᶜ := by
      apply hball
      rw [Metric.mem_ball, dist_eq_norm, add_sub_cancel_left, norm_smul,
        Real.norm_of_nonneg htpos.le]
      have hcalc : ε / (2 * ‖v‖) * ‖v‖ = ε / 2 := by
        field_simp
      rw [hcalc]
      linarith
    simp only [Set.mem_compl_iff, Set.mem_setOf_eq, not_not] at hmem_x hmem_y
    rw [inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq] at hmem_y
    have hzero : ε / (2 * ‖v‖) * ‖v‖ ^ 2 = 0 := by linarith
    have hpos : 0 < ε / (2 * ‖v‖) * ‖v‖ ^ 2 := by positivity
    linarith

/-- The complement of a finite hyperplane arrangement is dense when no hyperplane is degenerate
(`w i ≠ 0 ∨ b i ≠ 0`). -/
theorem dense_hyperplaneComplement {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ)
    (hw : ∀ i, w i ≠ 0 ∨ b i ≠ 0) :
    Dense {x : E | ∀ i, inner ℝ (w i) x + b i ≠ 0} := by
  have key : ∀ s : Finset (Fin m),
      Dense (⋂ i ∈ s, {x : E | inner ℝ (w i) x + b i ≠ 0}) := by
    intro s
    induction s using Finset.induction_on with
    | empty => simp [dense_univ]
    | insert a s _ ih =>
      rw [Finset.set_biInter_insert]
      exact (dense_ne_hyperplane (w a) (b a) (hw a)).inter_of_isOpen_left ih
        (isOpen_ne_fun ((continuous_const.inner continuous_id).add continuous_const)
          continuous_const)
  have h := key Finset.univ
  convert h using 1
  ext x
  simp

/-- Open-chamber form. Let `f : E → ℝ` be continuous, let its restriction to
`HyperplaneComplement w b` lie in `ChamberwiseAffineSubmodule w b`, and let no hyperplane be
degenerate. Then there are continuous affine maps `A σ` agreeing with `f` on the open sign cells
and a pure-ReLU lattice tree over them that computes `f` on all of `E`. -/
theorem exists_reluLatticeTree_of_continuous_chamberwiseAffine {m : ℕ} (w : Fin m → E)
    (b : Fin m → ℝ) (hw : ∀ i, w i ≠ 0 ∨ b i ≠ 0) {f : E → ℝ} (hf : Continuous f)
    (hcw : (fun x : HyperplaneComplement w b => f x.1) ∈ ChamberwiseAffineSubmodule w b) :
    ∃ (A : (Fin m → Bool) → E →ᴬ[ℝ] ℝ) (tree : LatticeTree (Fin m → Bool)),
      (∀ σ, ∀ x ∈ OpenSignCell w b σ, f x = A σ x) ∧
      ∀ x : E, evalReLULatticeTree (fun σ => A σ x) tree = f x := by
  choose A hA using exists_affine_on_openSignCell_of_mem_chamberwiseAffine w b hcw
  have hclosure : ∀ σ, ∀ x ∈ closure (OpenSignCell w b σ), f x = A σ x := fun σ =>
    Set.EqOn.closure (hA σ) hf (A σ).continuous
  have hcov : (Set.univ : Set E) ⊆ ⋃ σ, closure (OpenSignCell w b σ) := by
    intro x _
    rw [← closure_iUnion_of_finite]
    have hsub : {x : E | ∀ i, inner ℝ (w i) x + b i ≠ 0} ⊆ ⋃ σ, OpenSignCell w b σ := by
      intro y hy
      refine Set.mem_iUnion.2 ⟨fun i => decide (0 < inner ℝ (w i) y + b i), fun i => ?_⟩
      by_cases h : 0 < inner ℝ (w i) y + b i
      · simp [h]
      · simp only [h, decide_false, Bool.false_eq_true, ↓reduceIte]
        exact lt_of_le_of_ne (not_lt.mp h) (hy i)
    exact closure_mono hsub (dense_hyperplaneComplement w b hw x)
  obtain ⟨tree, htree⟩ := exists_reluLatticeTree_of_closed_affine_cover
    (fun σ => closure (OpenSignCell w b σ)) (fun _ => isClosed_closure) A convex_univ
    Set.univ_nonempty hcov (fun σ x _ hx => hclosure σ x hx)
  exact ⟨A, tree, hA, fun x => htree x (Set.mem_univ x)⟩

/-- The non-degeneracy proviso of `exists_reluLatticeTree_of_continuous_chamberwiseAffine` is
needed: for the arrangement `w = 0`, `b = 0` (one hyperplane) on `ℝ` the complement is empty, so
`x ↦ x ^ 2` lies in `ChamberwiseAffineSubmodule` vacuously, yet for no continuous affine maps
`A σ` (`σ : Fin 1 → Bool`) does a tree over them compute `x ↦ x ^ 2` on `ℝ`. -/
theorem degenerate_arrangement_square_not_reluLatticeTree :
    (fun x : HyperplaneComplement (fun _ : Fin 1 => (0 : ℝ)) (fun _ => (0 : ℝ)) => x.1 ^ 2) ∈
        ChamberwiseAffineSubmodule (fun _ : Fin 1 => (0 : ℝ)) (fun _ => (0 : ℝ)) ∧
      ¬ ∃ (A : (Fin 1 → Bool) → ℝ →ᴬ[ℝ] ℝ) (tree : LatticeTree (Fin 1 → Bool)),
        ∀ x : ℝ, evalReLULatticeTree (fun σ => A σ x) tree = x ^ 2 := by
  refine ⟨?_, ?_⟩
  · intro q
    exact ⟨0, 0, fun x _ => (x.2 0 (by simp)).elim⟩
  rintro ⟨A, tree, htree⟩
  have hpick : ∀ x : ℝ, ∃ σ, x ^ 2 = A σ x := fun x => by
    obtain ⟨σ, hσ⟩ := evalExactLattice_exists_leaf (fun σ => A σ x) tree
    exact ⟨σ, by rw [← htree x, evalReLULatticeTree_eq_exactLattice, hσ]⟩
  choose s hs using hpick
  have haff : ∀ σ (x : ℝ), A σ x = A σ 0 + (A σ 1 - A σ 0) * x := by
    intro σ x
    have h := (A σ).apply_lineMap (0 : ℝ) 1 x
    rw [AffineMap.lineMap_apply_ring', AffineMap.lineMap_apply_ring'] at h
    simp only [sub_zero, mul_one, add_zero] at h
    rw [h]
    ring
  have hcard : Fintype.card (Fin 1 → Bool) * 2 < Fintype.card (Fin 5) := by simp
  obtain ⟨y, hy⟩ := Fintype.exists_lt_card_fiber_of_mul_lt_card
    (f := fun k : Fin 5 => s ((k : ℕ) : ℝ)) hcard
  obtain ⟨a, ha, b, hb, c, hc, hab, hac, hbc⟩ := Finset.two_lt_card.1 hy
  simp only [Finset.mem_filter, Finset.mem_univ, true_and] at ha hb hc
  have hroot : ∀ k : Fin 5, s ((k : ℕ) : ℝ) = y →
      ((k : ℕ) : ℝ) ^ 2 = A y 0 + (A y 1 - A y 0) * ((k : ℕ) : ℝ) := by
    intro k hk
    rw [hs ((k : ℕ) : ℝ), hk, haff y ((k : ℕ) : ℝ)]
  have hinj : ∀ k l : Fin 5, k ≠ l → ((k : ℕ) : ℝ) ≠ ((l : ℕ) : ℝ) := fun k l hkl h =>
    hkl (Fin.ext (by exact_mod_cast h))
  have ra := hroot a ha
  have rb := hroot b hb
  have rc := hroot c hc
  have h1 : (((a : ℕ) : ℝ) - ((b : ℕ) : ℝ)) *
      (((a : ℕ) : ℝ) + ((b : ℕ) : ℝ) - (A y 1 - A y 0)) = 0 := by
    linear_combination ra - rb
  have h2 : (((a : ℕ) : ℝ) - ((c : ℕ) : ℝ)) *
      (((a : ℕ) : ℝ) + ((c : ℕ) : ℝ) - (A y 1 - A y 0)) = 0 := by
    linear_combination ra - rc
  rcases mul_eq_zero.1 h1 with h1 | h1
  · exact hinj a b hab (sub_eq_zero.1 h1)
  rcases mul_eq_zero.1 h2 with h2 | h2
  · exact hinj a c hac (sub_eq_zero.1 h2)
  exact hinj b c hbc (by linarith)

end OpenChambers

/-! ## Witnesses: convexity, continuity and both lattice levels are needed -/

section Witnesses

/-- Convexity cannot be dropped: `{0, 2}` is not convex, `x ↦ x / 2` is a continuous selection of
the constants `0` and `1` on it, and no tree over these two pieces computes it on `{0, 2}`. -/
theorem nonconvex_selection_not_reluLatticeTree :
    ¬ Convex ℝ ({0, 2} : Set ℝ) ∧
    IsContinuousAffineSelection ({0, 2} : Set ℝ) (fun x : ℝ => x / 2)
      (![ContinuousAffineMap.const ℝ ℝ (0 : ℝ), ContinuousAffineMap.const ℝ ℝ (1 : ℝ)] :
        Fin 2 → ℝ →ᴬ[ℝ] ℝ) ∧
    ¬ ∃ tree : LatticeTree (Fin 2), ∀ x ∈ ({0, 2} : Set ℝ),
      evalReLULatticeTree (fun j => (![ContinuousAffineMap.const ℝ ℝ (0 : ℝ),
        ContinuousAffineMap.const ℝ ℝ (1 : ℝ)] : Fin 2 → ℝ →ᴬ[ℝ] ℝ) j x) tree = x / 2 := by
  refine ⟨fun hconv => ?_, ⟨(continuous_id.div_const 2).continuousOn, fun x hx => ?_⟩, ?_⟩
  · have h := hconv (by simp : (0 : ℝ) ∈ ({0, 2} : Set ℝ)) (by simp : (2 : ℝ) ∈ ({0, 2} : Set ℝ))
      (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
    norm_num at h
  · rcases hx with rfl | rfl
    · exact ⟨0, by simp⟩
    · exact ⟨1, by norm_num⟩
  · rintro ⟨tree, htree⟩
    have hconst : (fun j => (![ContinuousAffineMap.const ℝ ℝ (0 : ℝ),
        ContinuousAffineMap.const ℝ ℝ (1 : ℝ)] : Fin 2 → ℝ →ᴬ[ℝ] ℝ) j (0 : ℝ)) =
        (fun j => (![ContinuousAffineMap.const ℝ ℝ (0 : ℝ),
        ContinuousAffineMap.const ℝ ℝ (1 : ℝ)] : Fin 2 → ℝ →ᴬ[ℝ] ℝ) j (2 : ℝ)) := by
      funext j
      fin_cases j <;> simp
    have h0 := htree 0 (by simp)
    have h2 := htree 2 (by simp)
    rw [hconst] at h0
    rw [h0] at h2
    norm_num at h2

/-- Continuity cannot be dropped: the step `if 0 ≤ x then 1 else 0` equals one of the constants `0`,
`1` at every real `x`, is not continuous, and no tree over these two pieces computes it. -/
theorem step_selection_not_reluLatticeTree :
    (∀ x ∈ (Set.univ : Set ℝ), ∃ j, (if 0 ≤ x then (1 : ℝ) else 0) =
      (![ContinuousAffineMap.const ℝ ℝ (0 : ℝ), ContinuousAffineMap.const ℝ ℝ (1 : ℝ)] :
        Fin 2 → ℝ →ᴬ[ℝ] ℝ) j x) ∧
    ¬ ContinuousOn (fun x : ℝ => if 0 ≤ x then (1 : ℝ) else 0) Set.univ ∧
    ¬ ∃ tree : LatticeTree (Fin 2), ∀ x ∈ (Set.univ : Set ℝ),
      evalReLULatticeTree (fun j => (![ContinuousAffineMap.const ℝ ℝ (0 : ℝ),
        ContinuousAffineMap.const ℝ ℝ (1 : ℝ)] : Fin 2 → ℝ →ᴬ[ℝ] ℝ) j x) tree =
        if 0 ≤ x then 1 else 0 := by
  refine ⟨fun x _ => ?_, fun hcont => ?_, ?_⟩
  · by_cases hx : 0 ≤ x
    · exact ⟨1, by simp [hx]⟩
    · exact ⟨0, by simp [hx]⟩
  · have hc : Continuous (fun x : ℝ => if 0 ≤ x then (1 : ℝ) else 0) :=
      continuousOn_univ.mp hcont
    have hhalf : (1 / 2 : ℝ) ∈ Set.Icc ((fun x : ℝ => if 0 ≤ x then (1 : ℝ) else 0) (-1))
        ((fun x : ℝ => if 0 ≤ x then (1 : ℝ) else 0) 0) := by
      norm_num
    obtain ⟨y, hy⟩ := intermediate_value_univ (-1 : ℝ) 0 hc hhalf
    simp only at hy
    split_ifs at hy <;> norm_num at hy
  · rintro ⟨tree, htree⟩
    have hconst : (fun j => (![ContinuousAffineMap.const ℝ ℝ (0 : ℝ),
        ContinuousAffineMap.const ℝ ℝ (1 : ℝ)] : Fin 2 → ℝ →ᴬ[ℝ] ℝ) j (-1 : ℝ)) =
        (fun j => (![ContinuousAffineMap.const ℝ ℝ (0 : ℝ),
        ContinuousAffineMap.const ℝ ℝ (1 : ℝ)] : Fin 2 → ℝ →ᴬ[ℝ] ℝ) j (0 : ℝ)) := by
      funext j
      fin_cases j <;> simp
    have hm := htree (-1) (Set.mem_univ _)
    have h0 := htree 0 (Set.mem_univ _)
    rw [hconst, h0] at hm
    norm_num at hm

/-- Both levels of the max-min form are needed: `max 0 (min x 1)` is a continuous selection of
`0`, `x` and `1` on `ℝ`, and it is neither a finite max nor a finite min of affine functions
`a i * x + b i`. -/
theorem clamp_not_maxAffine_not_minAffine :
    IsContinuousAffineSelection (Set.univ : Set ℝ) (fun x : ℝ => max 0 (min x 1))
      ![ContinuousAffineMap.const ℝ ℝ (0 : ℝ), ContinuousAffineMap.id ℝ ℝ,
        ContinuousAffineMap.const ℝ ℝ (1 : ℝ)] ∧
    (¬ ∃ (m : ℕ) (a b : Fin (m + 1) → ℝ), ∀ x : ℝ, max 0 (min x 1) =
      (Finset.univ : Finset (Fin (m + 1))).sup' Finset.univ_nonempty (fun i => a i * x + b i)) ∧
    (¬ ∃ (m : ℕ) (a b : Fin (m + 1) → ℝ), ∀ x : ℝ, max 0 (min x 1) =
      (Finset.univ : Finset (Fin (m + 1))).inf' Finset.univ_nonempty (fun i => a i * x + b i)) := by
  refine ⟨⟨(continuous_const.max (continuous_id.min continuous_const)).continuousOn,
    fun x _ => ?_⟩, ?_, ?_⟩
  · rcases le_total x 0 with hx | hx
    · exact ⟨0, by
        show max 0 (min x 1) = _
        rw [min_eq_left (by linarith), max_eq_left hx]; simp⟩
    · rcases le_total x 1 with hx1 | hx1
      · exact ⟨1, by
          show max 0 (min x 1) = _
          rw [min_eq_left hx1, max_eq_right hx]; simp⟩
      · exact ⟨2, by
          show max 0 (min x 1) = _
          rw [min_eq_right hx1, max_eq_right zero_le_one]; simp⟩
  · rintro ⟨m, a, b, h⟩
    obtain ⟨i, -, hi⟩ :=
      Finset.exists_mem_eq_sup' Finset.univ_nonempty (fun i => a i * (1 : ℝ) + b i)
    have h1 := h 1
    rw [hi] at h1
    have hle : ∀ x : ℝ, a i * x + b i ≤ max 0 (min x 1) := fun x => by
      rw [h x]
      exact Finset.le_sup' (fun i => a i * x + b i) (Finset.mem_univ i)
    have h0 := hle 0
    have h2 := hle 2
    norm_num at h1 h0 h2
    linarith
  · rintro ⟨m, a, b, h⟩
    obtain ⟨i, -, hi⟩ :=
      Finset.exists_mem_eq_inf' Finset.univ_nonempty (fun i => a i * (0 : ℝ) + b i)
    have h0 := h 0
    rw [hi] at h0
    have hge : ∀ x : ℝ, max 0 (min x 1) ≤ a i * x + b i := fun x => by
      rw [h x]
      exact Finset.inf'_le (fun i => a i * x + b i) (Finset.mem_univ i)
    have hm1 := hge (-1)
    have hp1 := hge 1
    norm_num at h0 hm1 hp1
    linarith

end Witnesses

end

end AlgebraicInference.Compilers.OvchinnikovContinuousSelection
