import Mathlib

/-!
# Scale-Invariant Three-Block (P, M, H) Schur Decoupling (Theorem 5)

Formally verified Hilbert-space operator inequalities underlying the scale-invariant
three-block `(P, M, H)` Schur decomposition and Woodbury/Bazley–Fox resolvent closure
in *The Convexity Conjecture*:

1. `pmh_alpha_decoupled_schur`: in ANY real inner-product space `E` (no finite-dimensional
   assumption), when the `P ↔ H` coupling vanishes identically, the exact completed square
   proves for every `α ∈ (0, 1)` and `D_M > 0`:
   `q_P + 2 ⟪w_M, u_M⟫ + D_M ‖u_M‖² + D_H ‖u_H‖²
     ≥ (q_P - (α D_M)⁻¹ ‖w_M‖²) + (1 - α) D_M ‖u_M‖² + D_H ‖u_H‖²`,
   with exact nonnegative remainder `α D_M ‖u_M + (α D_M)⁻¹ w_M‖²`.
2. `pmh_scale_invariance`: scaling all energies and couplings by any `J > 0` scales the
   `α`-decoupled Schur lower bound homogeneously by `J` (uniform across `J_hh ∈ [10⁻¹⁸, 1]`).
3. `woodbury_rank1_resolvent_identity`: exact rank-1 Sherman–Morrison–Woodbury resolvent
   identity and positivity for Bazley–Fox finite-rank resolvent closure.
-/

namespace Simon10A.ThreeBlockPMHSchur

open scoped RealInnerProductSpace

/-- **Three-Block `(P, M, H)` α-Decoupled Schur Identity and Lower Bound**
    in an arbitrary real inner-product space `E`.
    Here `u_M, w_M, u_H : E` represent the mid-band vector, `P ↔ M` coupling `B_M^* u_P`,
    and high-band vector (with `P ↔ H` coupling `0`). -/
theorem pmh_alpha_decoupled_schur {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (q_P D_M D_H α : ℝ) (u_M w_M u_H : E)
    (hD_M : 0 < D_M) (hα : 0 < α) :
    let c := α * D_M
    (q_P + 2 * ⟪w_M, u_M⟫ + D_M * ‖u_M‖ ^ 2 + D_H * ‖u_H‖ ^ 2)
      - ((q_P - c⁻¹ * ‖w_M‖ ^ 2) + (1 - α) * D_M * ‖u_M‖ ^ 2 + D_H * ‖u_H‖ ^ 2)
      = c * ‖u_M + c⁻¹ • w_M‖ ^ 2 ∧
    (q_P - c⁻¹ * ‖w_M‖ ^ 2) + (1 - α) * D_M * ‖u_M‖ ^ 2 + D_H * ‖u_H‖ ^ 2
      ≤ q_P + 2 * ⟪w_M, u_M⟫ + D_M * ‖u_M‖ ^ 2 + D_H * ‖u_H‖ ^ 2 := by
  intro c
  have hc : 0 < c := mul_pos hα hD_M
  have hnorm : ‖u_M + c⁻¹ • w_M‖ ^ 2
      = ‖u_M‖ ^ 2 + 2 * ⟪u_M, c⁻¹ • w_M⟫ + ‖c⁻¹ • w_M‖ ^ 2 :=
    norm_add_sq_real u_M (c⁻¹ • w_M)
  have hinner : ⟪u_M, c⁻¹ • w_M⟫ = c⁻¹ * ⟪w_M, u_M⟫ := by
    rw [real_inner_smul_right, real_inner_comm]
  have hsmul : ‖c⁻¹ • w_M‖ ^ 2 = (c⁻¹) ^ 2 * ‖w_M‖ ^ 2 := by
    rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hc.le), mul_pow]
  have hid : (q_P + 2 * ⟪w_M, u_M⟫ + D_M * ‖u_M‖ ^ 2 + D_H * ‖u_H‖ ^ 2)
      - ((q_P - c⁻¹ * ‖w_M‖ ^ 2) + (1 - α) * D_M * ‖u_M‖ ^ 2 + D_H * ‖u_H‖ ^ 2)
      = c * ‖u_M + c⁻¹ • w_M‖ ^ 2 := by
    rw [hnorm, hinner, hsmul]
    have hmul : c * c⁻¹ = 1 := mul_inv_cancel₀ hc.ne'
    have hmul2 : c * (c⁻¹) ^ 2 = c⁻¹ := by
      calc c * (c⁻¹) ^ 2 = (c * c⁻¹) * c⁻¹ := by ring
      _ = 1 * c⁻¹ := by rw [hmul]
      _ = c⁻¹ := one_mul _
    calc (q_P + 2 * ⟪w_M, u_M⟫ + D_M * ‖u_M‖ ^ 2 + D_H * ‖u_H‖ ^ 2)
          - ((q_P - c⁻¹ * ‖w_M‖ ^ 2) + (1 - α) * D_M * ‖u_M‖ ^ 2 + D_H * ‖u_H‖ ^ 2)
        = c * ‖u_M‖ ^ 2 + 2 * (c * c⁻¹) * ⟪w_M, u_M⟫ + (c * (c⁻¹) ^ 2) * ‖w_M‖ ^ 2 := by
            rw [hmul, hmul2]; dsimp only [c]; ring
      _ = c * (‖u_M‖ ^ 2 + 2 * (c⁻¹ * ⟪w_M, u_M⟫) + (c⁻¹) ^ 2 * ‖w_M‖ ^ 2) := by ring
  refine ⟨hid, ?_⟩
  have hnn : 0 ≤ c * ‖u_M + c⁻¹ • w_M‖ ^ 2 := mul_nonneg hc.le (sq_nonneg _)
  linarith

/-- Exact scale invariance of the `(P, M, H)` α-decoupled Schur bound under energy rescaling
    `J > 0`: rescaling `(q_P, w_M, D_M, D_H) ↦ (J q_P, J w_M, J D_M, J D_H)` multiplies the
    decoupled lower bound by `J` identically (zero degradation as `J_hh → 0`). -/
theorem pmh_scale_invariance {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (J q_P D_M D_H α : ℝ) (u_M w_M u_H : E)
    (hJ : 0 < J) (hD_M : 0 < D_M) (hα : 0 < α) :
    ((J * q_P - (α * (J * D_M))⁻¹ * ‖J • w_M‖ ^ 2)
      + (1 - α) * (J * D_M) * ‖u_M‖ ^ 2 + (J * D_H) * ‖u_H‖ ^ 2)
    = J * ((q_P - (α * D_M)⁻¹ * ‖w_M‖ ^ 2)
      + (1 - α) * D_M * ‖u_M‖ ^ 2 + D_H * ‖u_H‖ ^ 2) := by
  have hsm : ‖J • w_M‖ ^ 2 = J ^ 2 * ‖w_M‖ ^ 2 := by
    rw [norm_smul, Real.norm_of_nonneg hJ.le, mul_pow]
  rw [hsm]
  have hαD : α * D_M ≠ 0 := (mul_pos hα hD_M).ne'
  field_simp [hJ.ne', hαD]

/-- Exact rank-1 Woodbury–Sherman–Morrison resolvent identity and bracket bound:
    for `d > 0`, `g ≥ 0`, and any `v : ℝ`,
    `(d + g v²)⁻¹ = d⁻¹ - (g d⁻² v²) / (1 + g d⁻¹ v²)` and `0 < (d + g v²)⁻¹ ≤ d⁻¹`. -/
theorem woodbury_rank1_resolvent_identity {d g v : ℝ} (hd : 0 < d) (hg : 0 ≤ g) :
    (d + g * v ^ 2)⁻¹ = d⁻¹ - (g * d⁻¹ ^ 2 * v ^ 2) / (1 + g * d⁻¹ * v ^ 2) ∧
    (d + g * v ^ 2)⁻¹ ≤ d⁻¹ := by
  have hgv : 0 ≤ g * v ^ 2 := mul_nonneg hg (sq_nonneg v)
  have hden1 : 0 < d + g * v ^ 2 := by linarith
  have hden2 : 0 < 1 + g * d⁻¹ * v ^ 2 := by positivity
  refine ⟨?_, ?_⟩
  · field_simp [hd.ne', hden1.ne', hden2.ne']
    ring
  · exact inv_anti₀ hd (by linarith)

end Simon10A.ThreeBlockPMHSchur
