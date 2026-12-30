# Lean 4 proof of the bit budget (Proposition 1)

```bash
cd lean && lake exe cache get && lake build && lake env lean Check.lean
```

Mathlib `v4.37.0-rc1`. No `sorry` and no axioms beyond `propext`, `Classical.choice` and `Quot.sound` (`Check.lean` prints them).

| paper | `SetBound.lean` |
|---|---|
| tables independent between columns; candidates within a column may depend on each other | the table of column `j` has any law `τ j` for which every candidate has law `P j` (`hτ`) |
| any selection rule, possibly randomised | a measurable `κ` on a probability space `Ω` |
| law Q of the selected weights, restriction to the columns A | `selectedLaw`, `restr A` |
| P_A | `prodLaw P A` |
| dQ_A/dP_A ≤ M^\|A\| | `set_bound_measure` |
| KL(Q_A‖P_A) ≤ \|A\| log M | `set_bound_klDiv` |
| V | `V`, `Feasible` |
| E ℓ(w) ≥ V | `set_bound` |

`Feasible` also contains the empty set, whose limit reads 0 ≤ 0. The loss enters as `ENNReal.ofReal (ℓ …)`, which equals ℓ for the nonnegative losses of the paper.

`SeededWeights.lean` holds the shared definitions and a second lower bound (the nested bound) that is not in the paper. Propositions 2 and 3 are not formalised.
