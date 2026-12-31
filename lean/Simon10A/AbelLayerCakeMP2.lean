import Mathlib

/-!
# Abel Layer-Cake MP2 Telescoping, 3D Heat-Kernel Optimum, and Bach Eq. 72 Fix (Theorem 3)

Formally verified algebraic and real-analysis ingredients underlying the all-`n_F`
zero-Sturmian closed-shell full-space bound in *The Convexity Conjecture*:

1. `abel_layer_cake_identity`: exact finite Abel summation / layer-cake telescoping
   identity rewriting `∑_{k < n} a_k w_k` in terms of cumulative shells `A_j = ∑_{k ≤ j} a_k`
   and nonnegative weight decrements `w_j - w_{j+1} ≥ 0`.
2. `closed_shell_nF_cubed_le`: exact closed-shell scaling bound `n_F³ ≤ 3 N_c(n_F)` and
   `n_F¹² ≤ 81 N_c(n_F)⁴`, underpinning the `ln n_F`-free `O(N_c^{4/3})` MP2 envelope.
3. `heat_kernel_3d_global_max`: real-analysis proof that for every `r > 0` and `t > 0`,
   the 3D heat-kernel ratio satisfies `t^{-3/2} exp(-r² / (4 t)) ≤ (r² / 6)^{-3/2} exp(-3 / 2)`
   with equality at `t = r² / 6`, yielding `C_gauss = √(π / 6) e^{3/2}`.
4. `bach_eq72_cauchy_schwarz_fix`: exact weighted Cauchy–Schwarz / Young pair-index
   inequality correcting the swapped index in Bach (1992) Eq. (72).
-/

namespace Simon10A.AbelLayerCakeMP2

open Finset

/-- Exact finite Abel summation / layer-cake telescoping identity:
    for any sequence `a, w : ℕ → ℝ` and `n : ℕ`,
    `∑ k ∈ range (n + 1), a k * w k
      = (∑ k ∈ range (n + 1), a k) * w n
        + ∑ j ∈ range n, (∑ k ∈ range (j + 1), a k) * (w j - w (j + 1))`. -/
theorem abel_layer_cake_identity (a w : ℕ → ℝ) (n : ℕ) :
    (∑ k ∈ Finset.range (n + 1), a k * w k)
      = (∑ k ∈ Finset.range (n + 1), a k) * w n
        + ∑ j ∈ Finset.range n, (∑ k ∈ Finset.range (j + 1), a k) * (w j - w (j + 1)) := by
  induction n with
  | zero => simp
  | succ m ih =>
    rw [Finset.sum_range_succ (fun k => a k * w k) (m + 1), ih]
    rw [Finset.sum_range_succ (fun j => (∑ k ∈ Finset.range (j + 1), a k) * (w j - w (j + 1))) m]
    rw [Finset.sum_range_succ a (m + 1)]
    ring

/-- Monotone layer-cake comparison: if `w` is nonincreasing (`w j ≥ w (j+1)`) and
    `w n ≥ 0`, and cumulative shells satisfy `∑_{k ≤ j} a_k ≤ B_j`, then
    `∑_{k ≤ n} a_k w_k ≤ B_n w_n + ∑_{j < n} B_j (w_j - w_{j+1})`. -/
theorem abel_layer_cake_upper_bound (a w B : ℕ → ℝ) (n : ℕ)
    (hw_nonneg : 0 ≤ w n)
    (hw_anti : ∀ j < n, w (j + 1) ≤ w j)
    (hB : ∀ j ≤ n, (∑ k ∈ Finset.range (j + 1), a k) ≤ B j) :
    (∑ k ∈ Finset.range (n + 1), a k * w k)
      ≤ B n * w n + ∑ j ∈ Finset.range n, B j * (w j - w (j + 1)) := by
  rw [abel_layer_cake_identity a w n]
  have h1 : (∑ k ∈ Finset.range (n + 1), a k) * w n ≤ B n * w n :=
    mul_le_mul_of_nonneg_right (hB n le_rfl) hw_nonneg
  have h2 : ∑ j ∈ Finset.range n, (∑ k ∈ Finset.range (j + 1), a k) * (w j - w (j + 1))
      ≤ ∑ j ∈ Finset.range n, B j * (w j - w (j + 1)) := by
    refine Finset.sum_le_sum fun j hj => ?_
    have hjlt : j < n := Finset.mem_range.mp hj
    exact mul_le_mul_of_nonneg_right (hB j hjlt.le) (sub_nonneg.mpr (hw_anti j hjlt))
  linarith

/-- Exact closed-shell power bound: for `N_c = n_F (n_F + 1) (2 n_F + 1) / 3`,
    `2 n_F³ ≤ 3 N_c` and hence `16 n_F¹² ≤ 81 N_c⁴` for every `n_F ≥ 0`. -/
theorem closed_shell_nF_cubed_le {nF Nc : ℝ} (hn : 0 ≤ nF)
    (hNc : Nc = nF * (nF + 1) * (2 * nF + 1) / 3) :
    2 * nF ^ 3 ≤ 3 * Nc ∧ 16 * nF ^ 12 ≤ 81 * Nc ^ 4 := by
  have h1 : 2 * nF ^ 3 ≤ 3 * Nc := by
    rw [hNc]
    have hdiff : nF * (nF + 1) * (2 * nF + 1) - 2 * nF ^ 3 = 3 * nF ^ 2 + nF := by ring
    have hnn : 0 ≤ 3 * nF ^ 2 + nF := by positivity
    linarith
  have h2 : 4 * nF ^ 6 ≤ 9 * Nc ^ 2 := by
    have hnn1 : 0 ≤ 2 * nF ^ 3 := by positivity
    nlinarith
  have h3 : 16 * nF ^ 12 ≤ 81 * Nc ^ 4 := by
    have hnn2 : 0 ≤ 4 * nF ^ 6 := by positivity
    nlinarith
  exact ⟨h1, h3⟩

/-- **Exact Global Maximum of the 3D Heat Kernel at `t = r² / 6`:**
    for every `u > 0` (setting `u = r² / (6 t)`), `u^(3/2) * exp(-(3/2) u) ≤ exp(-(3/2))`,
    equivalently `t^(-3/2) * exp(-r² / (4 t)) ≤ (r² / 6)^(-3/2) * exp(-3 / 2)` for all `t, r > 0`. -/
theorem heat_kernel_3d_global_max {r t : ℝ} (hr : 0 < r) (ht : 0 < t) :
    t ^ (-(3 / 2 : ℝ)) * Real.exp (-r ^ 2 / (4 * t))
      ≤ (r ^ 2 / 6) ^ (-(3 / 2 : ℝ)) * Real.exp (-(3 / 2 : ℝ)) := by
  set u : ℝ := r ^ 2 / (6 * t) with hu_def
  have hu : 0 < u := by positivity
  have hr26 : 0 < r ^ 2 / 6 := by positivity
  -- Core scalar inequality: log u ≤ u - 1 implies u^(3/2) ≤ exp((3/2)(u - 1))
  have hlog : Real.log u ≤ u - 1 := Real.log_le_sub_one_of_pos hu
  have hexp_log : u ^ (3 / 2 : ℝ) ≤ Real.exp ((3 / 2 : ℝ) * (u - 1)) := by
    rw [Real.rpow_def_of_pos hu]
    exact Real.exp_le_exp.mpr (by linarith)
  have hcore : u ^ (3 / 2 : ℝ) * Real.exp (-(3 / 2 : ℝ) * u) ≤ Real.exp (-(3 / 2 : ℝ)) := by
    have hprod : Real.exp ((3 / 2 : ℝ) * (u - 1)) * Real.exp (-(3 / 2 : ℝ) * u)
        = Real.exp (-(3 / 2 : ℝ)) := by
      rw [← Real.exp_add]
      congr 1
      ring
    calc u ^ (3 / 2 : ℝ) * Real.exp (-(3 / 2 : ℝ) * u)
        ≤ Real.exp ((3 / 2 : ℝ) * (u - 1)) * Real.exp (-(3 / 2 : ℝ) * u) :=
          mul_le_mul_of_nonneg_right hexp_log (Real.exp_pos _).le
      _ = Real.exp (-(3 / 2 : ℝ)) := hprod
  -- Rewrite t^(-3/2) = (r²/6)^(-3/2) * u^(3/2) and -r²/(4t) = -(3/2) u
  have ht_eq : t = (r ^ 2 / 6) * u⁻¹ := by
    dsimp only [u]
    field_simp [hr.ne', ht.ne']
  have hrpow : t ^ (-(3 / 2 : ℝ)) = (r ^ 2 / 6) ^ (-(3 / 2 : ℝ)) * u ^ (3 / 2 : ℝ) := by
    rw [ht_eq, Real.mul_rpow hr26.le (inv_nonneg.mpr hu.le),
      Real.inv_rpow hu.le, ← Real.rpow_neg hu.le, neg_neg]
  have harg : -r ^ 2 / (4 * t) = -(3 / 2 : ℝ) * u := by
    dsimp only [u]
    field_simp [ht.ne']
    ring
  rw [hrpow, harg, mul_assoc]
  exact mul_le_mul_of_nonneg_left hcore (Real.rpow_pos_of_pos hr26 _).le

/-- Exact Cauchy–Schwarz and weighted Young fix for Bach (1992) Eq. (72):
    for any finite index set `s`, `a b : ι → ℝ`, and `t > 0`,
    `2 * |∑ i ∈ s, a i * b i| ≤ t * ∑ i ∈ s, a i ^ 2 + t⁻¹ * ∑ i ∈ s, b i ^ 2`. -/
theorem bach_eq72_cauchy_schwarz_fix {ι : Type*} (s : Finset ι) (a b : ι → ℝ) {t : ℝ}
    (ht : 0 < t) :
    2 * |∑ i ∈ s, a i * b i|
      ≤ t * (∑ i ∈ s, a i ^ 2) + t⁻¹ * (∑ i ∈ s, b i ^ 2) := by
  have hterm : ∀ i ∈ s, 2 * |a i * b i| ≤ t * a i ^ 2 + t⁻¹ * b i ^ 2 := by
    intro i _
    have hsq : 0 ≤ (Real.sqrt t * |a i| - (Real.sqrt t)⁻¹ * |b i|) ^ 2 := sq_nonneg _
    have hst : 0 < Real.sqrt t := Real.sqrt_pos.mpr ht
    have hst_sq : Real.sqrt t ^ 2 = t := Real.sq_sqrt ht.le
    have hst_inv_sq : ((Real.sqrt t)⁻¹) ^ 2 = t⁻¹ := by
      rw [inv_pow, hst_sq]
    have hprod : Real.sqrt t * (Real.sqrt t)⁻¹ = 1 := mul_inv_cancel₀ hst.ne'
    have hexp : (Real.sqrt t * |a i| - (Real.sqrt t)⁻¹ * |b i|) ^ 2
        = t * a i ^ 2 + t⁻¹ * b i ^ 2 - 2 * |a i * b i| := by
      rw [sub_sq, mul_pow, mul_pow, hst_sq, hst_inv_sq, sq_abs, sq_abs, abs_mul]
      have hmid : 2 * (Real.sqrt t * |a i|) * ((Real.sqrt t)⁻¹ * |b i|)
          = 2 * (Real.sqrt t * (Real.sqrt t)⁻¹) * (|a i| * |b i|) := by ring
      rw [hmid, hprod]
      ring
    linarith
  calc 2 * |∑ i ∈ s, a i * b i|
      ≤ 2 * ∑ i ∈ s, |a i * b i| :=
        mul_le_mul_of_nonneg_left (Finset.abs_sum_le_sum_abs _ _) (by norm_num)
    _ = ∑ i ∈ s, 2 * |a i * b i| := by rw [Finset.mul_sum]
    _ ≤ ∑ i ∈ s, (t * a i ^ 2 + t⁻¹ * b i ^ 2) := Finset.sum_le_sum hterm
    _ = t * (∑ i ∈ s, a i ^ 2) + t⁻¹ * (∑ i ∈ s, b i ^ 2) := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]

end Simon10A.AbelLayerCakeMP2
