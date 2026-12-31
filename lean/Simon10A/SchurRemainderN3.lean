import Mathlib

/-!
# Corrected Schur remainder inequality (finite-dimensional core of LEMMA.md)

Setting: real inner product space V (finite dimensionality is not even used),
H0, W : V ->l V, W symmetric and positive semidefinite, orthogonal projections
P (ground manifold), Pi (inner shell), Po (outer), P + Pi + Po = 1, H0 commutes with Pi, Po,
H0 P = e0 P, gaps gin, gout on Pi, Po.
Conclusion (for all x, lam > 0, lam e1 < gin, gout, 0 <= C):
  (e0 + lam e1 - lam^2 C) |x|^2 <= <x,H0 x> + lam <x,W x>,
where C bounds the Schur form  |Pi W p|^2/(gin - lam e1) + |Po W p|^2/(gout - lam e1) <= C |p|^2.
The infinite-dimensional / form-domain facts (Hardy, KLMN, p in D(W), gaps) are NOT proved here;
they are what makes the abstract hypotheses hold for the atom.
-/

open scoped RealInnerProductSpace

namespace LeanSchur

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- Cauchy-Schwarz / completed square step: alpha |a|^2 + 2 lam <a,u> + lam^2 |u|^2/alpha >= 0. -/
theorem completed_square (a u : V) (α l : ℝ) (hα : 0 < α) :
    0 ≤ α * ‖a‖ ^ 2 + 2 * l * inner ℝ a u + l ^ 2 * (‖u‖ ^ 2 / α) := by
  have h : 0 ≤ ‖α • a + l • u‖ ^ 2 := by positivity
  have h2 : ‖α • a + l • u‖ ^ 2 = α ^ 2 * ‖a‖ ^ 2 + 2 * α * l * inner ℝ a u + l ^ 2 * ‖u‖ ^ 2 := by
    rw [norm_add_sq_real, inner_smul_left, inner_smul_right, norm_smul, norm_smul, mul_pow, mul_pow,
      Real.norm_eq_abs, Real.norm_eq_abs, sq_abs, sq_abs]
    simp only [conj_trivial]; ring
  have h3 : 0 ≤ (α ^ 2 * ‖a‖ ^ 2 + 2 * α * l * inner ℝ a u + l ^ 2 * ‖u‖ ^ 2) / α :=
    div_nonneg (h2 ▸ h) hα.le
  have h4 : (α ^ 2 * ‖a‖ ^ 2 + 2 * α * l * inner ℝ a u + l ^ 2 * ‖u‖ ^ 2) / α
      = α * ‖a‖ ^ 2 + 2 * l * inner ℝ a u + l ^ 2 * (‖u‖ ^ 2 / α) := by
    field_simp
  rwa [h4] at h3

/-- Main finite-dimensional remainder inequality. -/
theorem schur_remainder
    (H0 W P Pi Po : V →ₗ[ℝ] V)
    (hWs : W.IsSymmetric) (hWp : ∀ x, 0 ≤ inner ℝ x (W x))
    (hPs : P.IsSymmetric) (hPis : Pi.IsSymmetric) (hPos : Po.IsSymmetric)
    (hPiPi : ∀ x, Pi (Pi x) = Pi x) (hPoPo : ∀ x, Po (Po x) = Po x)
    (hPPi : ∀ x, P (Pi x) = 0) (hPPo : ∀ x, P (Po x) = 0)
    (hPiP : ∀ x, Pi (P x) = 0) (hPiPo : ∀ x, Pi (Po x) = 0)
    (hPoP : ∀ x, Po (P x) = 0) (hPoPi : ∀ x, Po (Pi x) = 0)
    (hsum : ∀ x, P x + Pi x + Po x = x)
    (e0 gin gout e1 l C : ℝ)
    (hH0P : ∀ x, H0 (P x) = e0 • P x)
    (hH0Pi : ∀ x, H0 (Pi x) = Pi (H0 x)) (hH0Po : ∀ x, H0 (Po x) = Po (H0 x))
    (hgin : ∀ x, (e0 + gin) * ‖Pi x‖ ^ 2 ≤ inner ℝ (Pi x) (H0 (Pi x)))
    (hgout : ∀ x, (e0 + gout) * ‖Po x‖ ^ 2 ≤ inner ℝ (Po x) (H0 (Po x)))
    (he1 : ∀ x, e1 * ‖P x‖ ^ 2 ≤ inner ℝ (P x) (W (P x)))
    (hl : 0 < l) (hC : 0 ≤ C) (hin : l * e1 < gin) (hout : l * e1 < gout)
    (hCbound : ∀ x, ‖Pi (W (P x))‖ ^ 2 / (gin - l * e1) + ‖Po (W (P x))‖ ^ 2 / (gout - l * e1)
        ≤ C * ‖P x‖ ^ 2)
    (x : V) :
    (e0 + l * e1 - l ^ 2 * C) * ‖x‖ ^ 2 ≤ inner ℝ x (H0 x) + l * inner ℝ x (W x) := by
  set p := P x with hp
  set a := Pi x with ha
  set b := Po x with hb
  set μ : ℝ := l * e1 - l ^ 2 * C with hμ
  -- orthogonality relations
  have hpa : inner ℝ p a = 0 := by
    rw [hp, ha, hPs x (Pi x), hPPi]; simp
  have hpb : inner ℝ p b = 0 := by
    rw [hp, hb, hPs x (Po x), hPPo]; simp
  have hab : inner ℝ a b = 0 := by
    rw [ha, hb, hPis x (Po x), hPiPo]; simp
  have hap : inner ℝ a p = 0 := by rw [real_inner_comm]; exact hpa
  have hbp : inner ℝ b p = 0 := by rw [real_inner_comm]; exact hpb
  have hba : inner ℝ b a = 0 := by rw [real_inner_comm]; exact hab
  have hxe : x = p + a + b := (hsum x).symm
  have hnorm : ‖x‖ ^ 2 = ‖p‖ ^ 2 + ‖a‖ ^ 2 + ‖b‖ ^ 2 := by
    rw [← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq,
      ← real_inner_self_eq_norm_sq]
    conv_lhs => rw [hxe]
    simp only [inner_add_left, inner_add_right, hpa, hpb, hab, hap, hbp, hba]
    ring
  -- H0 quadratic form splits
  have hHp : H0 p = e0 • p := hH0P x
  have hHa : H0 a = Pi (H0 x) := hH0Pi x
  have hHb : H0 b = Po (H0 x) := hH0Po x
  have hpHa : inner ℝ p (H0 a) = 0 := by
    rw [hHa, ← hPis p (H0 x), hp, hPiP]; simp
  have hpHb : inner ℝ p (H0 b) = 0 := by
    rw [hHb, ← hPos p (H0 x), hp, hPoP]; simp
  have haHb : inner ℝ a (H0 b) = 0 := by
    rw [hHb, ← hPos a (H0 x), ha, hPoPi]; simp
  have hbHa : inner ℝ b (H0 a) = 0 := by
    rw [hHa, ← hPis b (H0 x), hb, hPiPo]; simp
  have hHsplit : inner ℝ x (H0 x) = e0 * ‖p‖ ^ 2 + inner ℝ a (H0 a) + inner ℝ b (H0 b) := by
    have : inner ℝ x (H0 x) = inner ℝ (p + a + b) (H0 p + H0 a + H0 b) := by
      conv_lhs => rw [hxe]
      rw [← map_add, ← map_add, ← hxe]
    rw [this, hHp]
    simp only [inner_add_left, inner_add_right, inner_smul_right, hap, hbp,
      hpHa, hpHb, haHb, hbHa, real_inner_self_eq_norm_sq]
    ring
  -- W quadratic form lower bound
  set ua := Pi (W p) with hua
  set ub := Po (W p) with hub
  have hia : inner ℝ a (W p) = inner ℝ a ua := by
    have h1 : Pi a = a := hPiPi x
    calc inner ℝ a (W p) = inner ℝ (Pi a) (W p) := by rw [h1]
      _ = inner ℝ a ua := hPis a (W p)
  have hib : inner ℝ b (W p) = inner ℝ b ub := by
    have h1 : Po b = b := hPoPo x
    calc inner ℝ b (W p) = inner ℝ (Po b) (W p) := by rw [h1]
      _ = inner ℝ b ub := hPos b (W p)
  have hWsplit : inner ℝ p (W p) + 2 * inner ℝ a ua + 2 * inner ℝ b ub ≤ inner ℝ x (W x) := by
    have hq : 0 ≤ inner ℝ (a + b) (W (a + b)) := hWp _
    have hsym : ∀ y : V, inner ℝ p (W y) = inner ℝ y (W p) := fun y => by
      rw [← hWs p y, real_inner_comm]
    have : inner ℝ x (W x) = inner ℝ p (W p) + inner ℝ p (W (a + b)) + inner ℝ (a + b) (W p)
        + inner ℝ (a + b) (W (a + b)) := by
      have hx2 : x = p + (a + b) := by rw [hxe]; abel
      conv_lhs => rw [hx2]
      simp only [inner_add_left, inner_add_right, map_add]
      ring
    rw [this, hsym (a + b), inner_add_left, hia, hib]
    linarith
  -- completed squares
  have hμ0 : μ ≤ l * e1 := by
    have : 0 ≤ l ^ 2 * C := by positivity
    simp only [hμ]; linarith
  have hαi : 0 < gin - μ := by linarith
  have hαo : 0 < gout - μ := by linarith
  have hαi0 : 0 < gin - l * e1 := by linarith
  have hαo0 : 0 < gout - l * e1 := by linarith
  have cs1 := completed_square a ua (gin - μ) l hαi
  have cs2 := completed_square b ub (gout - μ) l hαo
  have d1 : ‖ua‖ ^ 2 / (gin - μ) ≤ ‖ua‖ ^ 2 / (gin - l * e1) :=
    div_le_div_of_nonneg_left (by positivity) hαi0 (by linarith)
  have d2 : ‖ub‖ ^ 2 / (gout - μ) ≤ ‖ub‖ ^ 2 / (gout - l * e1) :=
    div_le_div_of_nonneg_left (by positivity) hαo0 (by linarith)
  have hCb := hCbound x
  have m1 : l ^ 2 * (‖ua‖ ^ 2 / (gin - μ)) + l ^ 2 * (‖ub‖ ^ 2 / (gout - μ)) ≤ l ^ 2 * (C * ‖p‖ ^ 2) := by
    rw [← mul_add]
    exact mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg l)
  have hq1 := mul_le_mul_of_nonneg_left hHsplit.le hl.le
  have hQ := mul_le_mul_of_nonneg_left hWsplit hl.le
  have hQp := mul_le_mul_of_nonneg_left (he1 x) hl.le
  have gi := hgin x
  have go := hgout x
  have hgoal : e0 + l * e1 - l ^ 2 * C = e0 + μ := by simp only [hμ]; ring
  have hsq : l * e1 - μ = l ^ 2 * C := by simp only [hμ]; ring
  have hsqS : (l * e1 - μ) * ‖p‖ ^ 2 = l ^ 2 * (C * ‖p‖ ^ 2) := by rw [hsq]; ring
  rw [hgoal, hnorm, hHsplit]
  clear_value μ
  linarith [cs1, cs2, m1, hQ, hQp, gi, go, hsqS]

end LeanSchur


/-!
# Centre-3 threshold arithmetic (R3 RIGORZ0 data -> Z >= 75)

All numerical data below enter as NAMED HYPOTHESES / definitions taken from the ball-arithmetic
checker `rounds/R3/RIGORZ0/checker_out_n2.txt` (python-flint, 200 bits), rounded OUTWARD to
decimal rationals:
  e1(2) >= 0.6249999,  e1(4) >= 1.5592742   (lower bounds of lambda_min(PWP))
  e1(3) <= 1.0228053                        (upper bound)
  lmax(A_in(2)) <= 0.01733, lmax(B(2)) <= 0.25872
  lmax(A_in(4)) <= 0.03137, lmax(B(4)) <= 0.46465
Gaps: g_in = 3/8, g_out(N=2) = 4/9, g_out(N=4) = 5/72 (hand derived, LEMMA.md).
C(N,Z) <= a/(g_in - e1/Z) + b/(g_out - e1/Z)  uses lmax(A+B-weighted) <= sum of lmax (coarser than checker).
-/

namespace LeanSchur

/-- bound on the remainder constant C(N,Z) from separate eigenvalue bounds -/
noncomputable def Cb (a b gout e Z : ℝ) : ℝ := a / (3/8 - e / Z) + b / (gout - e / Z)

theorem Cb_antitone (a b gout e : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) (he : 0 ≤ e)
    (Z0 Z : ℝ) (hZ0 : 0 < Z0) (hZ : Z0 ≤ Z)
    (h1 : e / Z0 < 3/8) (h2 : e / Z0 < gout) :
    Cb a b gout e Z ≤ Cb a b gout e Z0 := by
  have hZpos : 0 < Z := lt_of_lt_of_le hZ0 hZ
  have hm : e / Z ≤ e / Z0 := div_le_div_of_nonneg_left he hZ0 hZ
  unfold Cb
  have p1 : 0 < 3/8 - e / Z0 := by linarith
  have p2 : 0 < gout - e / Z0 := by linarith
  have t1 : a / (3/8 - e / Z) ≤ a / (3/8 - e / Z0) :=
    div_le_div_of_nonneg_left ha p1 (by linarith)
  have t2 : b / (gout - e / Z) ≤ b / (gout - e / Z0) :=
    div_le_div_of_nonneg_left hb p2 (by linarith)
  linarith

/-- the arithmetic core: Z*D1 >= C(2,Z) + C(4,Z) for all Z >= 75. -/
theorem centre3_arith (Z : ℝ) (hZ : 75 ≤ Z) :
    Cb (0.01733) (0.25872) (4/9) (0.6249999) Z + Cb (0.03137) (0.46465) (5/72) (1.5592742) Z
      ≤ Z * (0.6249999 + 1.5592742 - 2 * 1.0228053) := by
  have h2 := Cb_antitone (0.01733) (0.25872) (4/9) (0.6249999) (by norm_num) (by norm_num)
    (by norm_num) 75 Z (by norm_num) hZ (by norm_num) (by norm_num)
  have h4 := Cb_antitone (0.03137) (0.46465) (5/72) (1.5592742) (by norm_num) (by norm_num)
    (by norm_num) 75 Z (by norm_num) hZ (by norm_num) (by norm_num)
  have n75 : Cb (0.01733) (0.25872) (4/9) (0.6249999) 75 + Cb (0.03137) (0.46465) (5/72) (1.5592742) 75
      ≤ 75 * (0.6249999 + 1.5592742 - 2 * 1.0228053) := by
    unfold Cb; norm_num
  have : (75:ℝ) * (0.6249999 + 1.5592742 - 2 * 1.0228053) ≤ Z * (0.6249999 + 1.5592742 - 2 * 1.0228053) :=
    mul_le_mul_of_nonneg_right hZ (by norm_num)
  linarith

/-- Centre 3 convexity from the certified inputs (hypotheses = lemma outputs + RIGORZ0 enclosures).
E2,E3,E4 are E(N,Z) (any reals); the lemma gives the lower bounds for N=2,4 and the
variational upper bound for N=3; e0(2)+e0(4)-2 e0(3) = -1 - 5/4 + 9/4 = 0. -/
theorem centre3_convex (Z E2 E3 E4 C2 C4 : ℝ) (hZ : 75 ≤ Z)
    (hE2 : Z ^ 2 * (-1) + Z * 0.6249999 - C2 ≤ E2)
    (hE4 : Z ^ 2 * (-5/4) + Z * 1.5592742 - C4 ≤ E4)
    (hE3 : E3 ≤ Z ^ 2 * (-9/8) + Z * 1.0228053)
    (hC2 : C2 ≤ Cb (0.01733) (0.25872) (4/9) (0.6249999) Z)
    (hC4 : C4 ≤ Cb (0.03137) (0.46465) (5/72) (1.5592742) Z) :
    0 ≤ E2 + E4 - 2 * E3 := by
  have := centre3_arith Z hZ
  nlinarith

end LeanSchur

#print axioms LeanSchur.schur_remainder
#print axioms LeanSchur.completed_square
#print axioms LeanSchur.centre3_arith
#print axioms LeanSchur.centre3_convex
#print axioms LeanSchur.Cb_antitone
