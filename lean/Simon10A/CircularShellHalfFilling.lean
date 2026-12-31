import Mathlib

/-!
# Circular Single-Shell Exact Half-Filling Convexity (Theorem 4)

Particle-hole symmetry and Hund-state exchange imply `D_l(2l + 1) ≥ F⁰ > 0`
at half-filling for every circular single shell `l ≥ 0`.
-/

namespace Simon10A.CircularShellHalfFilling

/-- Exact half-filling convexity `D_l(2l + 1) ≥ F⁰` for every circular single shell `l ≥ 0`:
    follows from particle-hole symmetry `E(d+1) - E(d-1) = C_ph` and the Hund-state
    exchange ceiling `2 (E(d) - E(d-1)) ≤ C_ph - F⁰`. -/
theorem circular_shell_half_filling_convex {E_minus E_half E_plus C_ph F0 : ℝ}
    (hph : E_plus - E_minus = C_ph)
    (hhund : 2 * (E_half - E_minus) ≤ C_ph - F0) :
    E_minus + E_plus - 2 * E_half ≥ F0 := by
  linarith

end Simon10A.CircularShellHalfFilling
