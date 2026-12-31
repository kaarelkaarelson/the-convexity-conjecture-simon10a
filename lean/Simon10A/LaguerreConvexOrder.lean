import Mathlib
open Filter Topology Set

/-!
# LEANCX / CXAlgebra: the algebraic core of the CX telescoping identity (R7)

Setting (hand proof of HKPROOF H1, Steps A-F).  beta = 2l+2, m = n-l-2, M = m+beta,
a = 2m+beta+1, c = c_{m+1} = sqrt((m+1)(M+1)).  phi_j = sqrt(e^{-t} t^beta j!/(j+beta)!) L_j^beta.

NOT formalised (taken as hypotheses on abstract functions / numbers):
* that phi_j are the normalised Laguerre functions (we only use the relations F1, F3 in
  orthonormal form, and F1-F4 for Step E);
* the reduction of the hydrogenic radial law to the Laguerre-squared law and the put-call parity
  step (Steps 1-2 of CXPROOF); here only the ODE/uniqueness part is formalised.
-/

section Convex
open Finset
namespace LeanCX

/-! ## (2) positivity of the sum of squares -/

theorem sos_pos (m : ℕ) (N L : ℕ → ℝ) (pref : ℝ) (hpref : 0 < pref)
    (hN : ∀ j, 0 ≤ N j) (hN0 : 0 < N 0) (hL0 : L 0 = 1) :
    0 < pref * ∑ j ∈ range (m + 1), N j * L j ^ 2 := by
  apply mul_pos hpref
  rw [Finset.sum_range_succ']
  have h0 : 0 < N 0 * L 0 ^ 2 := by rw [hL0]; simpa using hN0
  have : 0 ≤ ∑ j ∈ range m, N (j + 1) * L (j + 1) ^ 2 :=
    Finset.sum_nonneg (fun j _ => mul_nonneg (hN _) (sq_nonneg _))
  linarith

/-- The CX formula for Xi_l(s): any function equal to a positive prefactor times the
Laguerre sum of squares is strictly positive. (The formula itself is the unformalised
analytic input; CXAlgebra proves the telescoping behind it.) -/
theorem Xi_pos (m : ℕ) (N : ℕ → ℝ) (L : ℝ → ℕ → ℝ) (Xi : ℝ → ℝ) (pref : ℝ → ℝ)
    (hpref : ∀ s > 0, 0 < pref s) (hN : ∀ j, 0 ≤ N j) (hN0 : 0 < N 0)
    (hL0 : ∀ s, L s 0 = 1)
    (hXi : ∀ s > 0, Xi s = pref s * ∑ j ∈ range (m + 1), N j * L s j ^ 2) :
    ∀ s > 0, 0 < Xi s := by
  intro s hs
  rw [hXi s hs]
  exact sos_pos m N (L s) (pref s) (hpref s hs) hN hN0 (hL0 s)

/-! ## (3) convex order, finite support -/

/-- Convexity chord extension to the left: `r < a < b ⇒ line(a,b)(r) ≤ φ r`. -/
theorem convex_left_ext (φ : ℝ → ℝ) (hφ : ConvexOn ℝ Set.univ φ) {r a b : ℝ}
    (hra : r < a) (hab : a < b) :
    φ a + (φ b - φ a) / (b - a) * (r - a) ≤ φ r := by
  have hbr : 0 < b - r := by linarith
  have hba : 0 < b - a := by linarith
  have hp : 0 ≤ (b - a) / (b - r) := by positivity
  have hq : 0 ≤ (a - r) / (b - r) := div_nonneg (by linarith) hbr.le
  have hs : (b - a) / (b - r) + (a - r) / (b - r) = 1 := by field_simp; ring
  have h := hφ.2 (Set.mem_univ r) (Set.mem_univ b) hp hq hs
  simp only [smul_eq_mul] at h
  have hbr' : b - r ≠ 0 := hbr.ne'
  have he : (b - a) / (b - r) * r + (a - r) / (b - r) * b = a := by
    field_simp; ring
  rw [he] at h
  have h2 : (b - r) * φ a ≤ (b - a) * φ r + (a - r) * φ b := by
    have := mul_le_mul_of_nonneg_left h hbr.le
    have e : (b - r) * ((b - a) / (b - r) * φ r + (a - r) / (b - r) * φ b)
        = (b - a) * φ r + (a - r) * φ b := by field_simp
    linarith
  rw [← sub_nonneg]
  have e2 : φ r - (φ a + (φ b - φ a) / (b - a) * (r - a))
      = ((b - a) * φ r + (a - r) * φ b - (b - r) * φ a) / (b - a) := by
    field_simp; ring
  rw [e2]; exact div_nonneg (by linarith) hba.le

/-- Finite representation of a convex function by stop-loss functions. -/
theorem rep_exists (φ : ℝ → ℝ) (hφ : ConvexOn ℝ Set.univ φ) (T : Finset ℝ) :
    ∀ S : Finset ℝ, S ⊆ T → S.Nonempty →
    ∃ (α β : ℝ) (κ : ℝ → ℝ), (∀ s ∈ S, 0 ≤ κ s) ∧
      (∀ r ∈ S, φ r = α + β * r + ∑ s ∈ S, κ s * max (r - s) 0) ∧
      (∀ r ∈ T, (∀ s ∈ S, r ≤ s) → α + β * r ≤ φ r) := by
  intro S
  induction S using Finset.induction_on_min with
  | empty => intro _ h; exact absurd h (by simp)
  | insert a S hlt ih =>
    intro hsub _
    have haS : a ∉ S := fun h => lt_irrefl _ (hlt a h)
    have haT : a ∈ T := hsub (Finset.mem_insert_self _ _)
    by_cases hne : S.Nonempty
    · obtain ⟨α, β, κ, hκ, heq, hinv⟩ := ih (fun x hx => hsub (Finset.mem_insert_of_mem hx)) hne
      set b := S.min' hne with hb
      have hbS : b ∈ S := Finset.min'_mem S hne
      have hab : a < b := hlt b hbS
      have hbmin : ∀ s ∈ S, b ≤ s := fun s hs => Finset.min'_le S s hs
      have hsa : ∀ s ∈ S, max (a - s) 0 = 0 := fun s hs =>
        max_eq_right (by linarith [hlt s hs])
      have hrepa : α + β * a ≤ φ a := hinv a haT (fun s hs => (hlt s hs).le)
      have hsb : ∑ s ∈ S, κ s * max (b - s) 0 = 0 := by
        apply Finset.sum_eq_zero
        intro s hs
        rw [max_eq_right (by linarith [hbmin s hs]), mul_zero]
      have hφb : φ b = α + β * b := by rw [heq b hbS, hsb]; ring
      set lam := (φ a - (α + β * a)) / (b - a) with hlam
      have hlam0 : 0 ≤ lam := div_nonneg (by linarith) (by linarith)
      have hlamdef : lam * (b - a) = φ a - (α + β * a) := by
        rw [hlam]; exact div_mul_cancel₀ _ (sub_pos.mpr hab).ne'
      obtain ⟨κ', hκ'⟩ : ∃ κ' : ℝ → ℝ, ∀ s, κ' s = if s = a then 0 else κ s + if s = b then lam else 0 :=
        ⟨_, fun _ => rfl⟩
      have hκ'a : κ' a = 0 := by rw [hκ']; simp
      have hκ'S : ∀ s ∈ S, κ' s = κ s + if s = b then lam else 0 := by
        intro s hs
        have : s ≠ a := fun h => haS (h ▸ hs)
        rw [hκ']; simp only [this, ite_false]
      refine ⟨α + lam * b, β - lam, κ', ?_, ?_, ?_⟩
      · intro s hs
        rcases Finset.mem_insert.mp hs with rfl | hs'
        · rw [hκ'a]
        · rw [hκ'S s hs']
          have := hκ s hs'
          split_ifs <;> linarith
      · intro r hr
        have hsum : ∀ r : ℝ, ∑ s ∈ insert a S, κ' s * max (r - s) 0
            = ∑ s ∈ S, κ s * max (r - s) 0 + lam * max (r - b) 0 := by
          intro r
          rw [Finset.sum_insert haS, hκ'a, zero_mul, zero_add]
          have h1 : ∀ s ∈ S, κ' s * max (r - s) 0
              = κ s * max (r - s) 0 + (if s = b then lam * max (r - b) 0 else 0) := by
            intro s hs
            rw [hκ'S s hs]
            by_cases hh : s = b
            · subst hh; simp only [ite_true]; ring
            · simp [hh]
          rw [Finset.sum_congr rfl h1, Finset.sum_add_distrib,
            Finset.sum_ite_eq' S b (fun _ => lam * max (r - b) 0)]
          simp [hbS]
        rw [hsum]
        rcases Finset.mem_insert.mp hr with rfl | hr'
        · have h1 : ∑ s ∈ S, κ s * max (r - s) 0 = 0 :=
            Finset.sum_eq_zero (fun s hs => by rw [hsa s hs, mul_zero])
          have h2 : max (r - b) 0 = 0 := max_eq_right (by linarith)
          rw [h1, h2]
          linarith
        · have h1 := heq r hr'
          have h2 : max (r - b) 0 = r - b := max_eq_left (by linarith [hbmin r hr'])
          rw [h1, h2]
          ring
      · intro r hrT hr
        have hra : r ≤ a := hr a (Finset.mem_insert_self _ _)
        have hrS : ∀ s ∈ S, r ≤ s := fun s hs => hr s (Finset.mem_insert_of_mem hs)
        rcases hra.lt_or_eq with hlt' | heqa
        · have hc := convex_left_ext φ hφ hlt' hab
          have hslope : (φ b - φ a) / (b - a) = β - lam := by
            have h' : φ a = α + β * a + lam * (b - a) := by linarith
            rw [div_eq_iff (sub_pos.mpr hab).ne', hφb, h']; ring
          rw [hslope] at hc
          have : α + lam * b + (β - lam) * r = φ a + (β - lam) * (r - a) := by
            have : φ a = α + β * a + lam * (b - a) := by linarith
            rw [this]; ring
          linarith
        · subst heqa
          have : α + lam * b + (β - lam) * r = φ r := by nlinarith [hlamdef]
          linarith
    · -- S empty: single point a
      have hS : S = ∅ := Finset.not_nonempty_iff_eq_empty.mp hne
      subst hS
      obtain ⟨B, hB⟩ := Finset.exists_le (T.image (fun r => (φ a - φ r) / (a - r)))
      refine ⟨φ a - B * a, B, fun _ => 0, ?_, ?_, ?_⟩
      · simp
      · intro r hr; simp at hr; subst hr; simp
      · intro r hrT hr
        have hra : r ≤ a := hr a (by simp)
        rcases hra.lt_or_eq with hlt' | heqa
        · have h1 := hB _ (Finset.mem_image_of_mem _ hrT)
          have hpos : 0 < a - r := by linarith
          rw [div_le_iff₀ hpos] at h1
          nlinarith
        · subst heqa; linarith

/-- Convex-order step for finitely supported signed weights `d = μ - ν`. -/
theorem convex_order_finite (S : Finset ℝ) (d : ℝ → ℝ)
    (hmass : ∑ x ∈ S, d x = 0) (hmean : ∑ x ∈ S, d x * x = 0)
    (hstop : ∀ σ : ℝ, 0 ≤ ∑ x ∈ S, d x * max (x - σ) 0)
    (φ : ℝ → ℝ) (hφ : ConvexOn ℝ Set.univ φ) :
    0 ≤ ∑ x ∈ S, d x * φ x := by
  rcases S.eq_empty_or_nonempty with rfl | hne
  · simp
  obtain ⟨α, β, κ, hκ, heq, -⟩ := rep_exists φ hφ S S (Finset.Subset.refl _) hne
  have : ∑ x ∈ S, d x * φ x
      = α * ∑ x ∈ S, d x + β * ∑ x ∈ S, d x * x
        + ∑ s ∈ S, κ s * ∑ x ∈ S, d x * max (x - s) 0 := by
    have e1 : ∑ x ∈ S, d x * φ x
        = ∑ x ∈ S, (α * d x + β * (d x * x) + ∑ s ∈ S, κ s * (d x * max (x - s) 0)) := by
      apply Finset.sum_congr rfl
      intro x hx
      rw [heq x hx, mul_add, mul_add, Finset.mul_sum]
      congr 1
      · ring
      · apply Finset.sum_congr rfl; intros; ring
    rw [e1, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
      Finset.sum_comm]
    congr 1
    apply Finset.sum_congr rfl; intros; rw [Finset.mul_sum]
  rw [this, hmass, hmean]
  simp only [mul_zero, zero_add]
  exact Finset.sum_nonneg (fun s hs => mul_nonneg (hκ s hs) (hstop s))

/-- Version with stop-loss hypotheses only for σ > 0 and support in `x ≥ 0`
(matching Xi_l(s) ≥ 0 for s > 0 with σ = 1/s and x = 1/r). -/
theorem convex_order_of_pos_stoploss (S : Finset ℝ) (hx : ∀ x ∈ S, 0 ≤ x) (d : ℝ → ℝ)
    (hmass : ∑ x ∈ S, d x = 0) (hmean : ∑ x ∈ S, d x * x = 0)
    (hstop : ∀ σ : ℝ, 0 < σ → 0 ≤ ∑ x ∈ S, d x * max (x - σ) 0)
    (φ : ℝ → ℝ) (hφ : ConvexOn ℝ Set.univ φ) :
    0 ≤ ∑ x ∈ S, d x * φ x := by
  apply convex_order_finite S d hmass hmean _ φ hφ
  intro σ
  rcases lt_or_ge 0 σ with h | h
  · exact hstop σ h
  · have : ∑ x ∈ S, d x * max (x - σ) 0 = 0 := by
      have : ∀ x ∈ S, d x * max (x - σ) 0 = d x * x - σ * d x := by
        intro x hxS
        rw [max_eq_left (by linarith [hx x hxS])]; ring
      rw [Finset.sum_congr rfl this, Finset.sum_sub_distrib, hmean, ← Finset.mul_sum, hmass]
      ring
    rw [this]

/-- Two probability weight systems `wμ`, `wν` on the same finite support:
equal mean and `E_μ(x-σ)_+ ≥ E_ν(x-σ)_+` for σ>0, support in x ≥ 0 ⟹ `E_μ φ ≥ E_ν φ`
for every convex φ. -/
theorem convex_order_measures (S : Finset ℝ) (hx : ∀ x ∈ S, 0 ≤ x) (wμ wν : ℝ → ℝ)
    (hmass : ∑ x ∈ S, wμ x = ∑ x ∈ S, wν x)
    (hmean : ∑ x ∈ S, wμ x * x = ∑ x ∈ S, wν x * x)
    (hstop : ∀ σ : ℝ, 0 < σ →
      ∑ x ∈ S, wν x * max (x - σ) 0 ≤ ∑ x ∈ S, wμ x * max (x - σ) 0)
    (φ : ℝ → ℝ) (hφ : ConvexOn ℝ Set.univ φ) :
    ∑ x ∈ S, wν x * φ x ≤ ∑ x ∈ S, wμ x * φ x := by
  have := convex_order_of_pos_stoploss S hx (fun x => wμ x - wν x)
    (by simp [Finset.sum_sub_distrib, hmass]) (by simp [sub_mul, Finset.sum_sub_distrib, hmean])
    (fun σ hσ => by simp [sub_mul, Finset.sum_sub_distrib]; linarith [hstop σ hσ]) φ hφ
  simp [sub_mul, Finset.sum_sub_distrib] at this
  linarith

end LeanCX
end Convex

namespace LeanCX

/-! ## Step E: the one-step algebra, as an identity between abstract Laguerre values -/

/-- Step E (HKPROOF H1).  Abstract values: `x = L_m^β`, `y = L_{m-1}^β`, `Lp = L_{m+1}^β`,
`Lm1 = L_{m+1}^{β-1}`, `q = L_m^{β+1}`, `q1 = L_{m-1}^{β+1}`, `dx = d/dt L_m^β`,
with the relations F1-F4 as hypotheses.  `w = E h` is the common positive prefactor
(`E = e^{-t}t^{β-1}`, `h = m!/M!`).  Conclusion: `β (v² - u²) = t (A - B)` where
`u² = φ_m²`, `v² = φ_{m+1}²`, `A = p_l`, `B = p_{l+1}`. -/
theorem stepE (m β t x y Lp Lm1 q q1 dx w : ℝ)
    (hm : 0 ≤ m) (hβ : 0 < β) (ht : 0 < t)
    (F1 : (m + 1) * Lp = ((2 * m + β + 1) - t) * x - (m + β) * y)
    (F2 : Lm1 = Lp - x)
    (F2' : q = x + q1)
    (F3 : t * dx = m * x - (m + β) * y)
    (F4 : dx = -q1) :
    β * ((t * w * ((m + 1) / (m + β + 1)) * Lp ^ 2) - (t * w * x ^ 2))
      = t * ((w * (m + 1) * Lm1 ^ 2) - (w * t ^ 2 / (m + β + 1)) * q ^ 2) := by
  have hm1 : (m + 1) ≠ 0 := by positivity
  have hM1 : (m + β + 1) ≠ 0 := by positivity
  have htne : t ≠ 0 := ht.ne'
  have hLp : Lp = (((2 * m + β + 1) - t) * x - (m + β) * y) / (m + 1) := by
    field_simp; linarith
  have hq1 : q1 = ((m + β) * y - m * x) / t := by
    field_simp
    have : t * q1 = -(t * dx) := by rw [F4]; ring
    linarith
  have hq : q = x + ((m + β) * y - m * x) / t := by rw [F2', hq1]
  rw [F2, hLp, hq]
  field_simp
  ring

/-! ## Telescoping of sum of squares (Step C) -/

/-- Pointwise telescoping: with `a j = φ_j(t)`, `d j = φ_j'(t)`, `c j` the recurrence
coefficients (`c 0 = 0`), the relations `t d_j = ((2j+β-t)/2) a_j - c_j a_{j-1}` and
`c_{j+1} a_{j+1} = (2j+β+1-t) a_j - c_j a_{j-1}` give
`t Σ_{j≤m} 2 a_j d_j = -Σ_{j≤m} a_j² + c_{m+1} a_m a_{m+1}`. -/
theorem sum_tel (a d c : ℕ → ℝ) (β t : ℝ) (hc0 : c 0 = 0) :
    ∀ m : ℕ,
    (∀ j ≤ m, t * d j = ((2 * j + β - t) / 2) * a j - c j * a (j - 1)) →
    (∀ j ≤ m, c (j + 1) * a (j + 1) = (2 * j + β + 1 - t) * a j - c j * a (j - 1)) →
    t * ∑ j ∈ Finset.range (m + 1), 2 * a j * d j
      = -∑ j ∈ Finset.range (m + 1), a j ^ 2 + c (m + 1) * a m * a (m + 1) := by
  intro m
  induction m with
  | zero =>
    intro hd hr
    have h1 := hd 0 le_rfl
    have h2 := hr 0 le_rfl
    simp only [Finset.sum_range_one, hc0, zero_mul, sub_zero, Nat.cast_zero, mul_zero, zero_add] at *
    linear_combination (2 * a 0) * h1 - a 0 * h2
  | succ m ih =>
    intro hd hr
    have ih' := ih (fun j hj => hd j (by omega)) (fun j hj => hr j (by omega))
    have h1 := hd (m + 1) le_rfl
    have h2 := hr (m + 1) le_rfl
    rw [Finset.sum_range_succ, Finset.sum_range_succ (fun j => a j ^ 2), mul_add, ih']
    simp only [Nat.add_sub_cancel] at h1 h2
    push_cast at h1 h2
    linear_combination (2 * a (m + 1)) * h1 - a (m + 1) * h2

/-! ## Calculus: F = t K has F' = c u v, and the ladder gives t F'' = c² (v² - u²) -/

/-- Setting for the ladder: abstract functions `φ j : ℝ → ℝ` with the relations F1/F3 on `t > 0`. -/
structure Ladder (β : ℝ) (φ φ' : ℕ → ℝ → ℝ) (c : ℕ → ℝ) (m : ℕ) : Prop where
  c0 : c 0 = 0
  deriv : ∀ j ≤ m + 1, ∀ t > 0, HasDerivAt (φ j) (φ' j t) t
  dform : ∀ j ≤ m + 1, ∀ t > 0, t * φ' j t = ((2 * j + β - t) / 2) * φ j t - c j * φ (j - 1) t
  rcc : ∀ j ≤ m + 1, ∀ t > 0,
    c (j + 1) * φ (j + 1) t = (2 * j + β + 1 - t) * φ j t - c j * φ (j - 1) t

/-- Step C: `F(t) = t Σ_{j ≤ m} φ_j(t)²` has derivative `c_{m+1} φ_m φ_{m+1}`. -/
theorem F_deriv {β : ℝ} {φ φ' : ℕ → ℝ → ℝ} {c : ℕ → ℝ} {m : ℕ} (H : Ladder β φ φ' c m)
    (t : ℝ) (ht : 0 < t) :
    HasDerivAt (fun s => s * ∑ j ∈ Finset.range (m + 1), φ j s ^ 2)
      (c (m + 1) * φ m t * φ (m + 1) t) t := by
  have hK : HasDerivAt (fun s => ∑ j ∈ Finset.range (m + 1), φ j s ^ 2)
      (∑ j ∈ Finset.range (m + 1), 2 * φ j t * φ' j t) t := by
    have := HasDerivAt.fun_sum (u := Finset.range (m + 1)) (A := fun j s => φ j s ^ 2)
      (A' := fun j => 2 * φ j t * φ' j t)
      (fun j hj => by
        have hj' : j ≤ m + 1 := by have := Finset.mem_range.mp hj; omega
        have h2 := (H.deriv j hj' t ht).mul (H.deriv j hj' t ht)
        convert h2 using 1
        · ext s; simp [pow_two]
        · ring)
    exact this
  have h := (hasDerivAt_id' t).mul hK
  have key := sum_tel (fun j => φ j t) (fun j => φ' j t) c β t H.c0 m
    (fun j hj => H.dform j (by omega) t ht) (fun j hj => H.rcc j (by omega) t ht)
  convert h using 1
  have ht0 : t ≠ 0 := ht.ne'
  field_simp
  linear_combination -key

/-- Step B: the ladder system `t u' = (t/2 - n) u + c v`, `t v' = -c u - (t/2 - n) v`,
with `2n = 2m + β + 2`, `u = φ_m`, `v = φ_{m+1}`, `c = c_{m+1}`. -/
theorem ladder_B {β : ℝ} {φ φ' : ℕ → ℝ → ℝ} {c : ℕ → ℝ} {m : ℕ} (H : Ladder β φ φ' c m)
    (t : ℝ) (ht : 0 < t) :
    t * φ' m t = (t / 2 - (2 * m + β + 2) / 2) * φ m t + c (m + 1) * φ (m + 1) t ∧
    t * φ' (m + 1) t = -(c (m + 1) * φ m t) - (t / 2 - (2 * m + β + 2) / 2) * φ (m + 1) t := by
  have h1 := H.dform m (by omega) t ht
  have h2 := H.rcc m (by omega) t ht
  have h3 := H.dform (m + 1) le_rfl t ht
  simp only [Nat.add_sub_cancel] at h3
  push_cast at h3
  constructor
  · linear_combination h1 - h2 * 1
  · linear_combination h3

/-- Step D: `t · (c u v)' = c² (v² - u²)`: the derivative of `F' = c u v` is
`c (u' v + u v')` and `t` times it is `c² (v² - u²)`. -/
theorem F_second {β : ℝ} {φ φ' : ℕ → ℝ → ℝ} {c : ℕ → ℝ} {m : ℕ} (H : Ladder β φ φ' c m)
    (t : ℝ) (ht : 0 < t) :
    HasDerivAt (fun s => c (m + 1) * φ m s * φ (m + 1) s)
      (c (m + 1) * (φ' m t * φ (m + 1) t + φ m t * φ' (m + 1) t)) t ∧
    t * (c (m + 1) * (φ' m t * φ (m + 1) t + φ m t * φ' (m + 1) t))
      = c (m + 1) ^ 2 * (φ (m + 1) t ^ 2 - φ m t ^ 2) := by
  constructor
  · have hu := H.deriv m (by omega) t ht
    have hv := H.deriv (m + 1) le_rfl t ht
    have := ((hu.const_mul (c (m + 1))).mul hv)
    convert this using 1
    ring
  · obtain ⟨hu, hv⟩ := ladder_B H t ht
    linear_combination (c (m + 1) * φ (m + 1) t) * hu + (c (m + 1) * φ m t) * hv

/-! ## Uniqueness (Step F): affine and tends to 0 at infinity means zero -/

/-- If `g' ' = 0` on `(0,∞)` and `g → 0` at infinity then `g = 0` on `(0,∞)`. -/
theorem affine_vanish (g g' : ℝ → ℝ)
    (hg : ∀ t > 0, HasDerivAt g (g' t) t) (hg' : ∀ t > 0, HasDerivAt g' 0 t)
    (hlim : Tendsto g atTop (𝓝 0)) : ∀ t > 0, g t = 0 := by
  have hopen : IsOpen (Ioi (0 : ℝ)) := isOpen_Ioi
  have hconn : IsPreconnected (Ioi (0 : ℝ)) := isPreconnected_Ioi
  -- g' constant
  have hdiff' : DifferentiableOn ℝ g' (Ioi 0) := fun t ht => (hg' t ht).differentiableAt.differentiableWithinAt
  have hconst' : ∀ x ∈ Ioi (0:ℝ), ∀ y ∈ Ioi (0:ℝ), g' x = g' y := by
    intro x hx y hy
    exact hopen.is_const_of_deriv_eq_zero hconn hdiff'
      (fun t ht => (hg' t ht).deriv) hx hy
  set k := g' 1 with hk
  have hgk : ∀ t > 0, HasDerivAt (fun s => g s - k * s) 0 t := by
    intro t ht
    have := (hg t ht).sub ((hasDerivAt_id' t).const_mul k)
    have e : g' t = k := hconst' t (show t ∈ Ioi (0:ℝ) from ht) 1 (Set.mem_Ioi.mpr one_pos)
    convert this using 1
    simp [e]
  have hdiffg : DifferentiableOn ℝ (fun s => g s - k * s) (Ioi 0) :=
    fun t ht => (hgk t ht).differentiableAt.differentiableWithinAt
  have hconstg : ∀ x ∈ Ioi (0:ℝ), g x - k * x = g 1 - k * 1 := by
    intro x hx
    exact hopen.is_const_of_deriv_eq_zero hconn hdiffg
      (fun t ht => (hgk t ht).deriv) hx (Set.mem_Ioi.mpr one_pos)
  set d := g 1 - k * 1 with hd
  -- k = 0
  have hk0 : k = 0 := by
    have h1 : Tendsto (fun t => g t / t) atTop (𝓝 0) := hlim.div_atTop tendsto_id
    have h2 : Tendsto (fun t : ℝ => k + d / t) atTop (𝓝 (k + 0)) :=
      tendsto_const_nhds.add (tendsto_const_nhds.div_atTop tendsto_id)
    have h3 : (fun t : ℝ => g t / t) =ᶠ[atTop] (fun t => k + d / t) := by
      filter_upwards [eventually_gt_atTop (0:ℝ)] with t ht
      have := hconstg t ht
      field_simp
      linarith
    have := (h2.congr' h3.symm)
    have := tendsto_nhds_unique this h1
    linarith
  have hd0 : d = 0 := by
    have h3 : g =ᶠ[atTop] (fun _ => d) := by
      filter_upwards [eventually_gt_atTop (0:ℝ)] with t ht
      have := hconstg t ht
      rw [hk0] at this
      linarith
    exact tendsto_nhds_unique (hlim.congr' h3) tendsto_const_nhds |>.symm
  intro t ht
  have := hconstg t ht
  rw [hk0, hd0] at this
  simpa using this


/-! ## Capstone: Delta = C F and strict positivity -/

/-- Link to the Laguerre values: the pointwise relation `t (A - B) = β (v² - u²)` follows from
Step E once `u², v², A, B` are expressed through `x, y, Lp, Lm1, q` as in CXPROOF/HKPROOF. -/
theorem hAB_from_laguerre (m β t x y Lp Lm1 q q1 dx w u2 v2 A B : ℝ)
    (hm : 0 ≤ m) (hβ : 0 < β) (ht : 0 < t)
    (F1 : (m + 1) * Lp = ((2 * m + β + 1) - t) * x - (m + β) * y)
    (F2 : Lm1 = Lp - x) (F2' : q = x + q1)
    (F3 : t * dx = m * x - (m + β) * y) (F4 : dx = -q1)
    (hu : u2 = t * w * x ^ 2)
    (hv : v2 = t * w * ((m + 1) / (m + β + 1)) * Lp ^ 2)
    (hA : A = w * (m + 1) * Lm1 ^ 2)
    (hB : B = (w * t ^ 2 / (m + β + 1)) * q ^ 2) :
    t * (A - B) = β * (v2 - u2) := by
  have := stepE m β t x y Lp Lm1 q q1 dx w hm hβ ht F1 F2 F2' F3 F4
  rw [hu, hv, hA, hB]
  linarith

/-- Step F: `P - Q = C F`, with `C = β / c_{m+1}²`, where `P'' = A`, `Q'' = B`,
`t (A - B) = β (φ_{m+1}² - φ_m²)` and everything decays at infinity. -/
theorem delta_eq_CF {β : ℝ} {φ φ' : ℕ → ℝ → ℝ} {c : ℕ → ℝ} {m : ℕ} (H : Ladder β φ φ' c m)
    (hc : c (m + 1) ^ 2 ≠ 0)
    (P Q P' Q' A B : ℝ → ℝ)
    (hP : ∀ t > 0, HasDerivAt P (P' t) t) (hP' : ∀ t > 0, HasDerivAt P' (A t) t)
    (hQ : ∀ t > 0, HasDerivAt Q (Q' t) t) (hQ' : ∀ t > 0, HasDerivAt Q' (B t) t)
    (hAB : ∀ t > 0, t * (A t - B t) = β * (φ (m + 1) t ^ 2 - φ m t ^ 2))
    (hlim : Tendsto (fun t => P t - Q t - (β / c (m + 1) ^ 2) *
        (t * ∑ j ∈ Finset.range (m + 1), φ j t ^ 2)) atTop (𝓝 0)) :
    ∀ t > 0, P t - Q t = (β / c (m + 1) ^ 2) * (t * ∑ j ∈ Finset.range (m + 1), φ j t ^ 2) := by
  set C := β / c (m + 1) ^ 2 with hC
  have key := affine_vanish
    (fun t => P t - Q t - C * (t * ∑ j ∈ Finset.range (m + 1), φ j t ^ 2))
    (fun t => P' t - Q' t - C * (c (m + 1) * φ m t * φ (m + 1) t))
    (fun t ht => ((hP t ht).sub (hQ t ht)).sub ((F_deriv H t ht).const_mul C))
    (fun t ht => by
      have h1 := ((hP' t ht).sub (hQ' t ht)).sub ((F_second H t ht).1.const_mul C)
      convert h1 using 1
      have h2 := (F_second H t ht).2
      have h3 := hAB t ht
      have hCc : C * c (m + 1) ^ 2 = β := by rw [hC]; exact div_mul_cancel₀ β hc
      have : t * (A t - B t - C * (c (m + 1) * (φ' m t * φ (m + 1) t + φ m t * φ' (m + 1) t))) = 0 := by
        have e : t * (A t - B t - C * (c (m + 1) * (φ' m t * φ (m + 1) t + φ m t * φ' (m + 1) t)))
            = t * (A t - B t) - C * (t * (c (m + 1) * (φ' m t * φ (m + 1) t + φ m t * φ' (m + 1) t))) := by ring
        rw [e, h2, h3]
        linear_combination (-(φ (m + 1) t ^ 2 - φ m t ^ 2)) * hCc
      rcases mul_eq_zero.mp this with h | h
      · exact absurd h ht.ne'
      · linarith)
    hlim
  intro t ht
  have := key t ht
  linarith

/-- Strict positivity of the Laguerre-sum side: if `φ_0(t) ≠ 0` and `C > 0` then `P - Q > 0`. -/
theorem delta_pos {β : ℝ} {φ φ' : ℕ → ℝ → ℝ} {c : ℕ → ℝ} {m : ℕ} (H : Ladder β φ φ' c m)
    (hβ : 0 < β) (hc : c (m + 1) ^ 2 ≠ 0)
    (P Q P' Q' A B : ℝ → ℝ)
    (hP : ∀ t > 0, HasDerivAt P (P' t) t) (hP' : ∀ t > 0, HasDerivAt P' (A t) t)
    (hQ : ∀ t > 0, HasDerivAt Q (Q' t) t) (hQ' : ∀ t > 0, HasDerivAt Q' (B t) t)
    (hAB : ∀ t > 0, t * (A t - B t) = β * (φ (m + 1) t ^ 2 - φ m t ^ 2))
    (hlim : Tendsto (fun t => P t - Q t - (β / c (m + 1) ^ 2) *
        (t * ∑ j ∈ Finset.range (m + 1), φ j t ^ 2)) atTop (𝓝 0))
    (hφ0 : ∀ t > 0, φ 0 t ≠ 0) :
    ∀ t > 0, 0 < P t - Q t := by
  intro t ht
  rw [delta_eq_CF H hc P Q P' Q' A B hP hP' hQ hQ' hAB hlim t ht]
  have hcp : 0 < β / c (m + 1) ^ 2 := div_pos hβ (lt_of_le_of_ne (sq_nonneg _) (Ne.symm hc))
  apply mul_pos hcp (mul_pos ht _)
  rw [Finset.sum_range_succ']
  have h0 : 0 < φ 0 t ^ 2 := by positivity [hφ0 t ht]
  have : 0 ≤ ∑ j ∈ Finset.range m, φ (j + 1) t ^ 2 :=
    Finset.sum_nonneg (fun j _ => sq_nonneg _)
  linarith

end LeanCX

open LeanCX in
#print axioms LeanCX.stepE
#print axioms LeanCX.sum_tel
#print axioms LeanCX.F_deriv
#print axioms LeanCX.ladder_B
#print axioms LeanCX.F_second
#print axioms LeanCX.affine_vanish
#print axioms LeanCX.hAB_from_laguerre
#print axioms LeanCX.delta_eq_CF
#print axioms LeanCX.delta_pos
#print axioms LeanCX.sos_pos
#print axioms LeanCX.Xi_pos
#print axioms LeanCX.convex_left_ext
#print axioms LeanCX.rep_exists
#print axioms LeanCX.convex_order_finite
#print axioms LeanCX.convex_order_of_pos_stoploss
#print axioms LeanCX.convex_order_measures
