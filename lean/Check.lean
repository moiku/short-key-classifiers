import SetBound
/-! Checks: axioms used of the theorems, and a worked example of the nested bound. -/
open MeasureTheory SeededWeights
open scoped ENNReal

#print axioms nested_bound
#print axioms nested_bound_mean
#print axioms nested_bound_rule
#print axioms nested_bound_order
#print axioms nested_eq_one_candidate
#print axioms nested_eq_one_column
#print axioms set_bound_measure
#print axioms set_bound_klDiv
#print axioms set_bound

/-- A fair coin; `true` and `false` stand for the candidates `+1` and `-1`. -/
noncomputable def coin : Measure Bool := (2⁻¹ : ℝ≥0∞) • (Measure.dirac true + Measure.dirac false)

/-- Two columns, two candidates, success = opposite signs: the recursion gives `15/16`. -/
example : nested 2 2 (fun _ => coin) {v | v 0 ≠ v 1} = 15 / 16 := by
  have a : (1 : ℝ≥0∞) - (1 - 2⁻¹) ^ 2 = 3 / 4 := by
    rw [← ENNReal.toReal_eq_toReal_iff' (by simp) (by finiteness)]
    rw [ENNReal.toReal_sub_of_le (by rw [ENNReal.one_sub_inv_two]; exact pow_le_one₀ zero_le (by simp)) (by simp)]
    rw [ENNReal.one_sub_inv_two]; norm_num
  have b : (1 : ℝ≥0∞) - (1 - 3 / 4) ^ 2 = 15 / 16 := by
    have c : (1 : ℝ≥0∞) - 3 / 4 = 4⁻¹ := by
      rw [← ENNReal.toReal_eq_toReal_iff' (by simp) (by simp)]
      rw [ENNReal.toReal_sub_of_le (ENNReal.div_le_of_le_mul (by norm_num)) (by simp)]
      norm_num
    rw [c, ← ENNReal.toReal_eq_toReal_iff' (by simp) (by finiteness)]
    rw [ENNReal.toReal_sub_of_le (pow_le_one₀ zero_le (by simp)) (by simp)]
    norm_num
  have d : (2⁻¹ : ℝ≥0∞) * (3 / 4 + 3 / 4) = 3 / 4 := by
    rw [← two_mul, ← mul_assoc, ENNReal.inv_mul_cancel (by simp) (by simp), one_mul]
  rw [ENNReal.one_sub_inv_two] at a
  simp [nested, h, coin, lintegral_smul_measure, lintegral_add_measure]
  rw [a, ← mul_add, d, b]
