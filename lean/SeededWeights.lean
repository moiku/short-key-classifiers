import Mathlib

/-!
# Nested bound (not in the final paper; kept as a supplement) for "Predicting the Error of Classifiers Generated from Short Keys"

`n` columns, `M` candidates per column. A candidate of column `j` has law `P j` on a measurable
space `W` (in the paper `W = ℝ^k`). All candidates are independent. A table of all candidates is
`C : Fin n → Fin M → W`, and a key `x : Fin n → Fin M` selects the weights `fun j => C j (x j)`.
-/

open MeasureTheory Set
open scoped ENNReal

namespace SeededWeights

universe u

variable {W : Type u} [MeasurableSpace W]

/-- Law of all tables: independent columns with independent candidates. -/
noncomputable def tableLaw {n : ℕ} (M : ℕ) (P : Fin n → Measure W) :
    Measure (Fin n → Fin M → W) :=
  Measure.pi fun j => Measure.pi fun _ : Fin M => P j

/-- The weights selected by the key `x` from the tables `C`. -/
def select {n M : ℕ} (C : Fin n → Fin M → W) (x : Fin n → Fin M) : Fin n → W :=
  fun j => C j (x j)

/-- `h(s) = 1 - (1 - s)^M`. -/
noncomputable def h (M : ℕ) (s : ℝ≥0∞) : ℝ≥0∞ := 1 - (1 - s) ^ M

open Classical in
/-- The recursion of the paper for a success set `S` (there `S = {w | ℓ w ≤ t}`):
`f_{n+1} = 1[w ∈ S]`, `f_j(w_1, …, w_{j-1}) = h (E_{w_j ∼ P_j} f_{j+1}(w_1, …, w_j))`.
The value is `f_1`. Fixing the first weight `a` turns the problem into one with a column less. -/
noncomputable def nested (M : ℕ) : (n : ℕ) → (Fin n → Measure W) → Set (Fin n → W) → ℝ≥0∞
  | 0, _, S => if Fin.elim0 ∈ S then 1 else 0
  | n + 1, P, S =>
      h M (∫⁻ a, nested M n (fun j => P j.succ) {v | Fin.cons a v ∈ S} ∂(P 0))

/-! ### Auxiliary: the same recursion for the probability of failure -/

open Classical in
noncomputable def nestedFail (M : ℕ) : (n : ℕ) → (Fin n → Measure W) → Set (Fin n → W) → ℝ≥0∞
  | 0, _, B => if Fin.elim0 ∈ B then 1 else 0
  | n + 1, P, B =>
      (∫⁻ a, nestedFail M n (fun j => P j.succ) {v | Fin.cons a v ∈ B} ∂(P 0)) ^ M

lemma measurable_cons {n : ℕ} :
    Measurable fun p : W × (Fin n → W) => (Fin.cons p.1 p.2 : Fin (n + 1) → W) := by
  refine Measurable.of_eval fun j => ?_
  refine Fin.cases ?_ (fun i => ?_) j
  · simpa using measurable_fst
  · simpa [Function.comp_def] using (measurable_pi_apply i).comp (measurable_snd (α := W))

lemma measurableSet_cons {n : ℕ} {B : Set (Fin (n + 1) → W)} (hB : MeasurableSet B) (a : W) :
    MeasurableSet {v : Fin n → W | (Fin.cons a v : Fin (n + 1) → W) ∈ B} :=
  (measurable_cons.comp measurable_prodMk_left) hB

lemma measurable_nestedFail (M : ℕ) : ∀ (n : ℕ) {α : Type u} [MeasurableSpace α]
    (P : Fin n → Measure W) [∀ j, IsProbabilityMeasure (P j)] (B : Set (α × (Fin n → W))),
    MeasurableSet B → Measurable fun a => nestedFail M n P {v | (a, v) ∈ B}
  | 0, α, _, P, _, B, hB => by
      classical
      simp only [nestedFail, mem_ofPred_eq]
      exact Measurable.ite (measurable_prodMk_right hB) measurable_const measurable_const
  | n + 1, α, _, P, _, B, hB => by
      let B' : Set ((α × W) × (Fin n → W)) := {q | (q.1.1, (Fin.cons q.1.2 q.2 : Fin (n + 1) → W)) ∈ B}
      have hB' : MeasurableSet B' := by
        have : Measurable fun q : (α × W) × (Fin n → W) =>
            (q.1.1, (Fin.cons q.1.2 q.2 : Fin (n + 1) → W)) :=
          (measurable_fst.comp measurable_fst).prodMk
            (measurable_cons.comp ((measurable_snd.comp measurable_fst).prodMk measurable_snd))
        exact this hB
      have ih := measurable_nestedFail M n (fun j => P j.succ) B' hB'
      exact (Measurable.lintegral_prod_right' (ν := P 0) ih).pow_const M

lemma nestedFail_le_one (M : ℕ) : ∀ (n : ℕ) (P : Fin n → Measure W)
    [∀ j, IsProbabilityMeasure (P j)] (B : Set (Fin n → W)), nestedFail M n P B ≤ 1
  | 0, P, _, B => by classical simp only [nestedFail]; split_ifs <;> simp
  | n + 1, P, _, B => by
      simp only [nestedFail]
      refine pow_le_one₀ zero_le ?_
      calc _ ≤ ∫⁻ _, 1 ∂(P 0) := lintegral_mono fun a => nestedFail_le_one M n _ _
        _ = 1 := by simp

/-- Jensen's inequality for `s ↦ s^M`. -/
lemma pow_lintegral_le {α : Type*} [MeasurableSpace α] (μ : Measure α) [IsProbabilityMeasure μ]
    (M : ℕ) {g : α → ℝ≥0∞} (hg : AEMeasurable g μ) : (∫⁻ a, g a ∂μ) ^ M ≤ ∫⁻ a, g a ^ M ∂μ := by
  rcases Nat.lt_or_ge M 2 with hM | hM
  · interval_cases M <;> simp
  have hM' : (1 : ℝ) < M := by exact_mod_cast hM
  have hc := Real.HolderConjugate.conjExponent hM'
  have key := ENNReal.lintegral_mul_le_Lp_mul_Lq μ hc hg (aemeasurable_const (b := (1 : ℝ≥0∞)))
  simp only [Pi.mul_apply, mul_one, ENNReal.one_rpow, lintegral_one, measure_univ,
    ENNReal.rpow_natCast] at key
  calc (∫⁻ a, g a ∂μ) ^ M ≤ ((∫⁻ a, g a ^ M ∂μ) ^ (1 / (M : ℝ))) ^ M := by gcongr
    _ = ∫⁻ a, g a ^ M ∂μ := by
        rw [← ENNReal.rpow_natCast, ← ENNReal.rpow_mul, one_div,
          inv_mul_cancel₀ (by positivity), ENNReal.rpow_one]

/-- All keys fail: the weights of every key lie in `B`. -/
def allBad {n : ℕ} (M : ℕ) (B : Set (Fin n → W)) : Set (Fin n → Fin M → W) :=
  {C | ∀ x, select C x ∈ B}

lemma measurableSet_allBad {n M : ℕ} {B : Set (Fin n → W)} (hB : MeasurableSet B) :
    MeasurableSet (allBad M B) := by
  rw [allBad, ofPred_forall]
  refine MeasurableSet.iInter fun x => ?_
  have : Measurable fun C : Fin n → Fin M → W => select C x :=
    Measurable.of_eval fun j => (measurable_pi_apply (x j)).comp (measurable_pi_apply j)
  exact this hB

instance {n M : ℕ} (P : Fin n → Measure W) [∀ j, IsProbabilityMeasure (P j)] :
    IsProbabilityMeasure (tableLaw M P) := by unfold tableLaw; infer_instance

/-- Step (2) of the proof, an equality: conditionally on the later tables `D`, the `M` candidates
of the first column are independent trials. -/
lemma tableLaw_allBad_succ {n M : ℕ} (P : Fin (n + 1) → Measure W)
    [∀ j, IsProbabilityMeasure (P j)] {B : Set (Fin (n + 1) → W)} (hB : MeasurableSet B) :
    tableLaw M P (allBad M B) =
      ∫⁻ D, (P 0 {a | D ∈ allBad M {v | Fin.cons a v ∈ B}}) ^ M ∂(tableLaw M fun j => P j.succ) := by
  have mp := (measurePreserving_piFinSuccAbove
    (fun j : Fin (n + 1) => Measure.pi fun _ : Fin M => P j) 0).symm
  have hm := measurableSet_allBad (M := M) hB
  rw [tableLaw, ← mp.measure_preimage hm.nullMeasurableSet,
    Measure.prod_apply_symm (mp.measurable hm)]
  refine lintegral_congr fun D => ?_
  have : (fun c : Fin M → W => (c, D)) ⁻¹'
      ((MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => Fin M → W) 0).symm ⁻¹' allBad M B)
      = univ.pi fun _ : Fin M => {a | D ∈ allBad M {v | Fin.cons a v ∈ B}} := by
    ext c
    have e : ∀ x : Fin (n + 1) → Fin M,
        select ((MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => Fin M → W) 0).symm (c, D)) x
          = Fin.cons (c (x 0)) (select D fun j => x j.succ) := by
      intro x; funext j
      refine Fin.cases ?_ (fun i => ?_) j <;>
        simp [select, MeasurableEquiv.piFinSuccAbove]
    simp only [mem_preimage, allBad, mem_ofPred_eq, e, mem_pi, mem_univ, true_implies]
    constructor
    · intro H m y; simpa using H (Fin.cons m y)
    · intro H x; exact H (x 0) _
  rw [this, Measure.pi_pi]; simp

/-- For the first weight and the later tables: every key fails. -/
def laterBad {n : ℕ} (M : ℕ) (B : Set (Fin (n + 1) → W)) : Set (W × (Fin n → Fin M → W)) :=
  {p | p.2 ∈ allBad M {v | (Fin.cons p.1 v : Fin (n + 1) → W) ∈ B}}

lemma measurableSet_laterBad {n M : ℕ} {B : Set (Fin (n + 1) → W)} (hB : MeasurableSet B) :
    MeasurableSet (laterBad M B) := by
  have : laterBad M B = ⋂ y : Fin n → Fin M,
      (fun p : W × (Fin n → Fin M → W) => (Fin.cons p.1 (select p.2 y) : Fin (n + 1) → W)) ⁻¹' B := by
    ext p; simp [laterBad, allBad]
  rw [this]
  refine MeasurableSet.iInter fun y => (measurable_cons.comp (measurable_fst.prodMk ?_)) hB
  exact Measurable.of_eval fun i =>
    (measurable_pi_apply (y i)).comp ((measurable_pi_apply i).comp measurable_snd)

/-- Step (3) of the proof, an equality: Fubini's theorem. -/
lemma fubini {n M : ℕ} (μ : Measure W) [IsProbabilityMeasure μ] (P : Fin n → Measure W)
    [∀ j, IsProbabilityMeasure (P j)] {B : Set (Fin (n + 1) → W)} (hB : MeasurableSet B) :
    ∫⁻ a, tableLaw M P (allBad M {v | (Fin.cons a v : Fin (n + 1) → W) ∈ B}) ∂μ =
      ∫⁻ D, μ {a | D ∈ allBad M {v | (Fin.cons a v : Fin (n + 1) → W) ∈ B}} ∂(tableLaw M P) := by
  have hE := measurableSet_laterBad (M := M) hB
  exact (Measure.prod_apply hE).symm.trans (Measure.prod_apply_symm hE)

lemma nestedFail_zero (M : ℕ) (P : Fin 0 → Measure W) [∀ j, IsProbabilityMeasure (P j)]
    (B : Set (Fin 0 → W)) : nestedFail M 0 P B = tableLaw M P (allBad M B) := by
  classical
  simp only [nestedFail]
  split_ifs with hb
  · have : allBad M B = univ := by
      ext C; simp only [allBad, mem_ofPred_eq, mem_univ, iff_true]
      intro x; convert hb
    rw [this, measure_univ]
  · have : allBad M B = ∅ := by
      ext C; simp only [allBad, mem_ofPred_eq, mem_empty_iff_false, iff_false, not_forall]
      exact ⟨Fin.elim0, fun hh => hb (by convert hh)⟩
    rw [this, measure_empty]

/-- The induction. -/
theorem nestedFail_le (M : ℕ) : ∀ (n : ℕ) (P : Fin n → Measure W)
    [∀ j, IsProbabilityMeasure (P j)] (B : Set (Fin n → W)), MeasurableSet B →
    nestedFail M n P B ≤ tableLaw M P (allBad M B)
  | 0, P, _, B, _ => (nestedFail_zero M P B).le
  | n + 1, P, _, B, hB => by
      rw [tableLaw_allBad_succ P hB]
      simp only [nestedFail]
      calc (∫⁻ a, nestedFail M n (fun j => P j.succ) {v | Fin.cons a v ∈ B} ∂(P 0)) ^ M
          ≤ (∫⁻ a, tableLaw M (fun j => P j.succ) (allBad M {v | Fin.cons a v ∈ B}) ∂(P 0)) ^ M := by
            gcongr with a
            exact nestedFail_le M n _ _ (measurableSet_cons hB a)
        _ = (∫⁻ D, P 0 {a | D ∈ allBad M {v | Fin.cons a v ∈ B}}
              ∂(tableLaw M fun j => P j.succ)) ^ M := by rw [fubini (P 0) _ hB]
        _ ≤ _ := pow_lintegral_le _ M   -- step (4), Jensen
            (measurable_measure_prodMk_right (measurableSet_laterBad (M := M) hB)).aemeasurable

/-- `f = 1 - (failure recursion)`. -/
lemma nested_eq (M : ℕ) : ∀ (n : ℕ) (P : Fin n → Measure W) [∀ j, IsProbabilityMeasure (P j)]
    (S : Set (Fin n → W)), MeasurableSet S → nested M n P S = 1 - nestedFail M n P Sᶜ
  | 0, P, _, S, hS => by
      classical
      by_cases hs : Fin.elim0 ∈ S <;> simp [nested, nestedFail, hs]
  | n + 1, P, _, S, hS => by
      have hm : Measurable fun a => nestedFail M n (fun j => P j.succ)
          {v | (Fin.cons a v : Fin (n + 1) → W) ∈ Sᶜ} :=
        measurable_nestedFail M n (fun j => P j.succ)
          {p : W × (Fin n → W) | (Fin.cons p.1 p.2 : Fin (n + 1) → W) ∈ Sᶜ}
          (measurable_cons hS.compl)
      have hle : ∫⁻ a, nestedFail M n (fun j => P j.succ)
          {v | (Fin.cons a v : Fin (n + 1) → W) ∈ Sᶜ} ∂(P 0) ≤ 1 := by
        calc _ ≤ ∫⁻ _, 1 ∂(P 0) := lintegral_mono fun a => nestedFail_le_one M n _ _
          _ = 1 := by simp
      have e : ∫⁻ a, nested M n (fun j => P j.succ) {v | (Fin.cons a v : Fin (n + 1) → W) ∈ S} ∂(P 0)
          = 1 - ∫⁻ a, nestedFail M n (fun j => P j.succ)
              {v | (Fin.cons a v : Fin (n + 1) → W) ∈ Sᶜ} ∂(P 0) := by
        simp_rw [fun a => nested_eq M n (fun j => P j.succ) _ (measurableSet_cons hS a)]
        have key := lintegral_sub (f := fun _ => (1 : ℝ≥0∞)) hm
          (ne_top_of_le_ne_top ENNReal.one_ne_top hle)
          (Filter.Eventually.of_forall fun a => nestedFail_le_one M n _ _)
        rw [lintegral_one, measure_univ] at key
        exact key
      simp only [nested, h, nestedFail]
      rw [e, ENNReal.sub_sub_cancel ENNReal.one_ne_top hle]

/-- **Nested bound, probability form** for a general success set. -/
theorem nested_bound_set {n : ℕ} (M : ℕ) (P : Fin n → Measure W)
    [∀ j, IsProbabilityMeasure (P j)] {S : Set (Fin n → W)} (hS : MeasurableSet S) :
    tableLaw M P {C | ∃ x, select C x ∈ S} ≤ nested M n P S := by
  have hc : {C : Fin n → Fin M → W | ∃ x, select C x ∈ S} = (allBad M Sᶜ)ᶜ := by
    ext C; simp [allBad]
  rw [hc, prob_compl_eq_one_sub (measurableSet_allBad hS.compl), nested_eq M n P S hS]
  exact tsub_le_tsub_left (nestedFail_le M n P _ hS.compl) 1

section Loss

variable {n M : ℕ} [NeZero M] (P : Fin n → Measure W) [∀ j, IsProbabilityMeasure (P j)]
  {ℓ : (Fin n → W) → ℝ}

/-- The smallest loss over all keys. -/
noncomputable def minLoss (ℓ : (Fin n → W) → ℝ) (C : Fin n → Fin M → W) : ℝ :=
  Finset.univ.inf' Finset.univ_nonempty fun x => ℓ (select C x)

/-- `f_1(t)`. -/
noncomputable def f₁ (M : ℕ) (ℓ : (Fin n → W) → ℝ) (t : ℝ) : ℝ≥0∞ := nested M n P {w | ℓ w ≤ t}

/-- **Nested bound, first claim**: `P(min_x ℓ ≤ t) ≤ f_1(t)`. -/
theorem nested_bound (hℓ : Measurable ℓ) (t : ℝ) :
    tableLaw M P {C | minLoss ℓ C ≤ t} ≤ f₁ P M ℓ t := by
  have : {C : Fin n → Fin M → W | minLoss ℓ C ≤ t} = {C | ∃ x, select C x ∈ {w | ℓ w ≤ t}} := by
    ext C; simp [minLoss, Finset.inf'_le_iff]
  rw [this]
  exact nested_bound_set M P (measurableSet_le hℓ measurable_const)

lemma measurable_minLoss (hℓ : Measurable ℓ) :
    Measurable (minLoss ℓ : (Fin n → Fin M → W) → ℝ) := by
  refine measurable_of_Iic fun t => ?_
  have : (minLoss ℓ : (Fin n → Fin M → W) → ℝ) ⁻¹' Iic t
      = ⋃ x : Fin n → Fin M, (fun C => ℓ (select C x)) ⁻¹' Iic t := by
    ext C; simp [minLoss, Finset.inf'_le_iff]
  rw [this]
  refine MeasurableSet.iUnion fun x => (hℓ.comp ?_) measurableSet_Iic
  exact Measurable.of_eval fun j => (measurable_pi_apply (x j)).comp (measurable_pi_apply j)

/-- **Nested bound, second claim**: `E min_x ℓ ≥ ∫_0^∞ (1 - f_1(t)) dt`. -/
theorem nested_bound_mean (hℓ : Measurable ℓ) (h0 : ∀ w, 0 ≤ ℓ w) :
    ∫⁻ t in Ioi (0 : ℝ), (1 - f₁ P M ℓ t)
      ≤ ∫⁻ C, ENNReal.ofReal (minLoss ℓ C) ∂(tableLaw M P) := by
  have hm := measurable_minLoss (M := M) hℓ
  rw [lintegral_eq_lintegral_meas_lt _ (Filter.Eventually.of_forall fun C => by
    simpa [minLoss] using fun x => h0 _) hm.aemeasurable]
  refine lintegral_mono fun t => ?_
  have : {C : Fin n → Fin M → W | t < minLoss ℓ C} = {C | minLoss ℓ C ≤ t}ᶜ := by ext C; simp
  rw [this, prob_compl_eq_one_sub (measurableSet_le hm measurable_const)]
  exact tsub_le_tsub_left (nested_bound P hℓ t) 1

/-- The bound holds for **every selection rule**, also a randomised one: on any probability space
with tables `T` of the right law, the key `κ` may depend on everything. -/
theorem nested_bound_rule {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    {T : Ω → Fin n → Fin M → W} (hT : MeasurePreserving T μ (tableLaw M P))
    (κ : Ω → Fin n → Fin M) (hℓ : Measurable ℓ) (h0 : ∀ w, 0 ≤ ℓ w) :
    ∫⁻ t in Ioi (0 : ℝ), (1 - f₁ P M ℓ t)
      ≤ ∫⁻ ω, ENNReal.ofReal (ℓ (select (T ω) (κ ω))) ∂μ := by
  refine (nested_bound_mean P hℓ h0).trans ?_
  rw [← hT.lintegral_comp (measurable_minLoss hℓ).ennreal_ofReal]
  exact lintegral_mono fun ω => ENNReal.ofReal_le_ofReal
    (Finset.inf'_le _ (Finset.mem_univ (κ ω)))

end Loss

/-! ### Equality for one column and for one candidate -/

lemma nestedFail_eq_one_candidate : ∀ (n : ℕ) (P : Fin n → Measure W)
    [∀ j, IsProbabilityMeasure (P j)] (B : Set (Fin n → W)), MeasurableSet B →
    nestedFail 1 n P B = tableLaw 1 P (allBad 1 B)
  | 0, P, _, B, _ => nestedFail_zero 1 P B
  | n + 1, P, _, B, hB => by
      rw [tableLaw_allBad_succ P hB]
      simp only [nestedFail, pow_one]
      rw [← fubini (P 0) _ hB]
      exact lintegral_congr fun a => nestedFail_eq_one_candidate n _ _ (measurableSet_cons hB a)

lemma nestedFail_eq_one_column (M : ℕ) (P : Fin 1 → Measure W) [∀ j, IsProbabilityMeasure (P j)]
    {B : Set (Fin 1 → W)} (hB : MeasurableSet B) :
    nestedFail M 1 P B = tableLaw M P (allBad M B) := by
  rw [tableLaw_allBad_succ P hB, nestedFail]
  simp_rw [nestedFail_zero]
  rw [fubini (P 0) _ hB]
  have : ∀ D : Fin 0 → Fin M → W, D = Fin.elim0 := fun D => Subsingleton.elim _ _
  simp_rw [fun D => this D, lintegral_const, measure_univ, mul_one]

private lemma eq_of_fail {n M : ℕ} (P : Fin n → Measure W) [∀ j, IsProbabilityMeasure (P j)]
    {S : Set (Fin n → W)} (hS : MeasurableSet S)
    (hf : nestedFail M n P Sᶜ = tableLaw M P (allBad M Sᶜ)) :
    tableLaw M P {C | ∃ x, select C x ∈ S} = nested M n P S := by
  have hc : {C : Fin n → Fin M → W | ∃ x, select C x ∈ S} = (allBad M Sᶜ)ᶜ := by
    ext C; simp [allBad]
  rw [hc, prob_compl_eq_one_sub (measurableSet_allBad hS.compl), nested_eq M n P S hS, hf]

/-- Equality for `M = 1`. -/
theorem nested_eq_one_candidate {n : ℕ} (P : Fin n → Measure W) [∀ j, IsProbabilityMeasure (P j)]
    {S : Set (Fin n → W)} (hS : MeasurableSet S) :
    tableLaw 1 P {C | ∃ x, select C x ∈ S} = nested 1 n P S :=
  eq_of_fail P hS (nestedFail_eq_one_candidate n P _ hS.compl)

/-- Equality for `n = 1`. -/
theorem nested_eq_one_column (M : ℕ) (P : Fin 1 → Measure W) [∀ j, IsProbabilityMeasure (P j)]
    {S : Set (Fin 1 → W)} (hS : MeasurableSet S) :
    tableLaw M P {C | ∃ x, select C x ∈ S} = nested M 1 P S :=
  eq_of_fail P hS (nestedFail_eq_one_column M P hS.compl)

/-! ### Any order of the columns -/

/-- The recursion may process the columns in any order `σ`. -/
theorem nested_bound_order {n : ℕ} (M : ℕ) (P : Fin n → Measure W)
    [∀ j, IsProbabilityMeasure (P j)] {S : Set (Fin n → W)} (hS : MeasurableSet S)
    (σ : Equiv.Perm (Fin n)) :
    tableLaw M P {C | ∃ x, select C x ∈ S} ≤
      nested M n (fun j => P (σ j)) {v | (fun j => v (σ.symm j)) ∈ S} := by
  have hr : Measurable fun v : Fin n → W => fun j => v (σ.symm j) :=
    Measurable.of_eval fun j => measurable_pi_apply _
  refine le_trans (le_of_eq ?_) (nested_bound_set M (fun j => P (σ j)) (hr hS))
  have mp := measurePreserving_piCongrLeft
    (fun j => Measure.pi fun _ : Fin M => P j) σ
  have hc : {C : Fin n → Fin M → W | ∃ x, select C x ∈ S} = (allBad M Sᶜ)ᶜ := by
    ext C; simp [allBad]
  have hm : MeasurableSet {C : Fin n → Fin M → W | ∃ x, select C x ∈ S} := by
    rw [hc]; exact (measurableSet_allBad hS.compl).compl
  rw [tableLaw, ← mp.measure_preimage hm.nullMeasurableSet]
  congr 1
  ext C
  have e : ∀ j, (MeasurableEquiv.piCongrLeft (fun _ : Fin n => Fin M → W) σ) C j = C (σ.symm j) := by
    intro j
    obtain ⟨i, rfl⟩ := σ.surjective j
    simp [MeasurableEquiv.coe_piCongrLeft]
  have e' : ∀ x, select ((MeasurableEquiv.piCongrLeft (fun _ : Fin n => Fin M → W) σ) C) x
      = fun j => C (σ.symm j) (x j) := fun x => funext fun j => congrFun (e j) (x j)
  change (∃ x, select ((MeasurableEquiv.piCongrLeft (fun _ : Fin n => Fin M → W) σ) C) x ∈ S) ↔
    ∃ x : Fin n → Fin M, (fun j => C (σ.symm j) (x (σ.symm j))) ∈ S
  simp_rw [e']
  constructor
  · rintro ⟨x, hx⟩; exact ⟨fun j => x (σ j), by simpa using hx⟩
  · rintro ⟨x, hx⟩; exact ⟨fun j => x (σ.symm j), hx⟩

end SeededWeights
