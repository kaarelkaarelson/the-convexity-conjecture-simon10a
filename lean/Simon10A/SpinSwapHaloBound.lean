import Mathlib

/-!
# SU(2)-Averaged Spatial Spin-Swap Halo Lower Bound (Theorem 7)

Proves `1/2 - (2/3) s_dot ≥ 1/3` across every two-electron spin state (`s_dot ∈ [-3/4, 1/4]`),
yielding a strictly positive spatial exchange weight in the large-`R` dianion halo reduction
and curing the triplet-core cancellation trap.
-/

namespace Simon10A.SpinSwapHaloBound

/-- Exact `SU(2)`-averaged spin-swap coefficient: for every two-electron spin expectation
    `s_dot ∈ [-3/4, 1/4]` (spanning singlet `-3/4` to triplet `+1/4`),
    `1/2 - (2/3) s_dot ≥ 1/3`, with exact values `1` (singlet) and `1/3` (triplet). -/
theorem su2_spin_swap_ge_one_third {s_dot : ℝ} (hs_lo : -(3 / 4 : ℝ) ≤ s_dot)
    (hs_hi : s_dot ≤ 1 / 4) :
    (1 / 3 : ℝ) ≤ 1 / 2 - (2 / 3 : ℝ) * s_dot ∧
    1 / 2 - (2 / 3 : ℝ) * s_dot ≤ 1 := by
  constructor <;> linarith

end Simon10A.SpinSwapHaloBound
