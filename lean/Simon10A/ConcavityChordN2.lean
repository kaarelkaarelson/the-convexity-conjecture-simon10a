import Mathlib
open Set

/-!
# LEANCHORD: chord / concavity structure behind the centre-2 theorem (CENTRE2CERT, R2)

Everything here is proved from the stated hypotheses; no `sorry`, no new axioms.
Hypotheses that are NOT proved (cited / numerical certificates):
* `hLieb`   : Lieb 1984 (E(3,Z)=E(2,Z) for Z ≤ 1; in particular at Z = 1).
* `hHVZ`    : E(2,Z) ≤ E(1,Z) (HVZ / monotonicity).
* `hscale`  : Coulomb scaling E(N,Z) = Z² ε_N(1/Z).
* `hvar3`/`hbdd` : variational principle, ε_3(λ) = inf over states of ⟨H0⟩+λ⟨W⟩, bounded below.
* `hPauli`  : ε_3(0) = -9/8 (exact hydrogenic, Pauli).
* `hTemple` : ε_2(1) ≥ -0.531 (Temple + Hill 1977 + Hylleraas Ω=10 certificate, arb ball arithmetic).
* `htrial`  : the 14 Hylleraas trial states give ε_2(λ) ≤ a_j + b_j λ (λ ≥ 0) with the rational
              (rounded-up) a_j, b_j below (Ω=8 certificate, arb ball arithmetic).
-/

namespace LeanChord

/-- (i) The infimum of a family of affine functions, bounded below on a convex set, is concave there. -/
theorem concaveOn_iInf_affine {ι : Type*} [Nonempty ι] (s : Set ℝ) (hs : Convex ℝ s)
    (a b : ι → ℝ) (hbdd : ∀ x ∈ s, BddBelow (range fun i => a i + x * b i)) :
    ConcaveOn ℝ s (fun x => ⨅ i, (a i + x * b i)) := by
  refine ⟨hs, fun x hx y hy p q hp hq hpq => ?_⟩
  simp only [smul_eq_mul]
  apply le_ciInf
  intro i
  have h1 : ⨅ i, (a i + x * b i) ≤ a i + x * b i := ciInf_le (hbdd x hx) i
  have h2 : ⨅ i, (a i + y * b i) ≤ a i + y * b i := ciInf_le (hbdd y hy) i
  calc p * (⨅ i, (a i + x * b i)) + q * (⨅ i, (a i + y * b i))
      ≤ p * (a i + x * b i) + q * (a i + y * b i) :=
        add_le_add (mul_le_mul_of_nonneg_left h1 hp) (mul_le_mul_of_nonneg_left h2 hq)
    _ = (p + q) * a i + (p * x + q * y) * b i := by ring
    _ = a i + (p * x + q * y) * b i := by rw [hpq, one_mul]

/-- (ii) Chord lower bound for a concave function on `[0,1]`. -/
theorem chord_le (f : ℝ → ℝ) (h : ConcaveOn ℝ (Icc (0:ℝ) 1) f) (x : ℝ) (hx : x ∈ Icc (0:ℝ) 1) :
    (1 - x) * f 0 + x * f 1 ≤ f x := by
  have h0 : (0:ℝ) ∈ Icc (0:ℝ) 1 := by simp
  have h1 : (1:ℝ) ∈ Icc (0:ℝ) 1 := by simp
  have := h.2 h0 h1 (show 0 ≤ 1 - x by linarith [hx.2]) hx.1 (by ring)
  simpa using this

/-- (iii) A trial state gives a linear-in-λ upper bound on the infimum. -/
theorem iInf_affine_le {ι : Type*} (a b : ι → ℝ) (x : ℝ)
    (hbdd : BddBelow (range fun i => a i + x * b i)) (j : ι) :
    (⨅ i, (a i + x * b i)) ≤ a j + x * b j := ciInf_le hbdd j

/-- (iv) Covering lemma: an affine function nonnegative at both endpoints of a cell is
nonnegative on the whole cell. -/
theorem affine_nonneg_of_endpoints (A B l0 l1 x : ℝ) (h0 : 0 ≤ A + B * l0) (h1 : 0 ≤ A + B * l1)
    (hx0 : l0 ≤ x) (hx1 : x ≤ l1) : 0 ≤ A + B * x := by
  rcases eq_or_lt_of_le (le_trans hx0 hx1) with h | h
  · have : x = l0 := le_antisymm (h ▸ hx1) hx0
    subst this; exact h0
  · by_contra hneg
    push Not at hneg
    have hpos : 0 < l1 - l0 := by linarith
    have e : (l1 - l0) * (A + B * x) = (l1 - x) * (A + B * l0) + (x - l0) * (A + B * l1) := by ring
    have : 0 ≤ (l1 - x) * (A + B * l0) + (x - l0) * (A + B * l1) :=
      add_nonneg (mul_nonneg (by linarith) h0) (mul_nonneg (by linarith) h1)
    nlinarith [mul_neg_of_pos_of_neg hpos hneg]

/-! ## Rational certificate data (upper bounds, rounded up to 1e-10 from the arb enclosures) -/

def lineA : List ℚ := [(-9999999999 : ℚ)/10000000000, (-2499019983 : ℚ)/2500000000, (-1996880859 : ℚ)/2000000000, (-4969133583 : ℚ)/5000000000, (-616403271 : ℚ)/625000000, (-4878791447 : ℚ)/5000000000, (-1202982067 : ℚ)/1250000000, (-1892140967 : ℚ)/2000000000, (-9266103891 : ℚ)/10000000000, (-9034995059 : ℚ)/10000000000, (-4451185331 : ℚ)/5000000000, (-4377412577 : ℚ)/5000000000, (-8586920239 : ℚ)/10000000000, (-1048488211 : ℚ)/1250000000]
def lineB : List ℚ := [(6250000001 : ℚ)/10000000000, (243719293 : ℚ)/400000000, (5937237473 : ℚ)/10000000000, (5629394187 : ℚ)/10000000000, (2662998557 : ℚ)/5000000000, (251314699 : ℚ)/500000000, (1182273153 : ℚ)/2500000000, (221623213 : ℚ)/500000000, (1033285533 : ℚ)/2500000000, (3825142843 : ℚ)/10000000000, (458052171 : ℚ)/1250000000, (1747920187 : ℚ)/5000000000, (1657196731 : ℚ)/5000000000, (3110405049 : ℚ)/10000000000]
def cellLine : List ℕ := [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13]

/-- the Temple constant c ≤ ε_2(1) -/
def cc : ℚ := -531/1000

/-- margin G_j(l) = -1/2 + chord(l) - 2 (a_j + b_j l), with chord = -9/8 + (9/8+c) l -/
def G (j : ℕ) (l : ℚ) : ℚ :=
  -13/8 + (9/8 + cc) * l - 2 * (lineA.getD j 0 + lineB.getD j 0 * l)

def cellsOK : Bool :=
  (List.range 200).all fun k =>
    decide (cellLine.getD k 0 < lineA.length ∧
      0 ≤ G (cellLine.getD k 0) ((k:ℚ)/200) ∧ 0 ≤ G (cellLine.getD k 0) (((k:ℚ)+1)/200))

theorem lineA_len : lineA.length = 14 := by decide +kernel
theorem lineB_len : lineB.length = 14 := by decide +kernel
theorem cellLine_len : cellLine.length = 200 := by decide +kernel

/-- the 200 cell inequalities, 2 endpoints each, checked in exact rational arithmetic by the kernel -/
theorem cellsOK_true : cellsOK = true := by decide +kernel

theorem cell_cert (k : ℕ) (hk : k < 200) :
    cellLine.getD k 0 < lineA.length ∧
      0 ≤ G (cellLine.getD k 0) ((k:ℚ)/200) ∧ 0 ≤ G (cellLine.getD k 0) (((k:ℚ)+1)/200) := by
  have := cellsOK_true
  simp only [cellsOK, List.all_eq_true, List.mem_range, decide_eq_true_eq] at this
  exact this k hk

/-- Covering: for every λ ∈ [0,1] some trial line j (index < 14) has nonnegative margin. -/
theorem cover (l : ℝ) (hl : l ∈ Icc (0:ℝ) 1) :
    ∃ j, j < lineA.length ∧
      0 ≤ -13/8 + (9/8 + (cc:ℝ)) * l - 2 * ((lineA.getD j 0 : ℚ) + (lineB.getD j 0 : ℚ) * l) := by
  obtain ⟨hl0, hl1⟩ := hl
  -- choose the cell
  obtain ⟨k, hk, hkl, hlk⟩ : ∃ k : ℕ, k < 200 ∧ (k:ℝ)/200 ≤ l ∧ l ≤ ((k:ℝ)+1)/200 := by
    by_cases hf : ⌊l * 200⌋₊ < 200
    · refine ⟨⌊l * 200⌋₊, hf, ?_, ?_⟩
      · have := Nat.floor_le (show 0 ≤ l * 200 by positivity); linarith
      · have := Nat.lt_floor_add_one (l * 200); linarith
    · refine ⟨199, by norm_num, ?_, ?_⟩
      · push Not at hf
        have h1 : (200:ℝ) ≤ (⌊l * 200⌋₊ : ℝ) := by exact_mod_cast hf
        have := Nat.floor_le (show 0 ≤ l * 200 by positivity)
        norm_num; linarith
      · norm_num; linarith
  obtain ⟨hj, h0, h1⟩ := cell_cert k hk
  refine ⟨cellLine.getD k 0, hj, ?_⟩
  set j := cellLine.getD k 0
  have h0' : (0:ℝ) ≤ -13/8 + (9/8 + (cc:ℝ)) * ((k:ℝ)/200)
      - 2 * ((lineA.getD j 0 : ℚ) + (lineB.getD j 0 : ℚ) * ((k:ℝ)/200)) := by
    have := (Rat.cast_nonneg (K := ℝ)).2 h0
    simpa [G] using this
  have h1' : (0:ℝ) ≤ -13/8 + (9/8 + (cc:ℝ)) * (((k:ℝ)+1)/200)
      - 2 * ((lineA.getD j 0 : ℚ) + (lineB.getD j 0 : ℚ) * (((k:ℝ)+1)/200)) := by
    have := (Rat.cast_nonneg (K := ℝ)).2 h1
    simpa [G] using this
  have key := affine_nonneg_of_endpoints (-13/8 - 2 * (lineA.getD j 0 : ℚ))
    ((9/8 + (cc:ℝ)) - 2 * (lineB.getD j 0 : ℚ)) ((k:ℝ)/200) (((k:ℝ)+1)/200) l
    (by linarith) (by linarith) hkl hlk
  linarith


/-- Bridge (iii)->htrial: if ε_2 is the infimum over states of ⟨H0⟩+λ⟨W⟩ and the trial states
`ψ j` satisfy ⟨H0⟩ ≤ a_j, ⟨W⟩ ≤ b_j (certified rational upper bounds), then ε_2(λ) ≤ a_j + λ b_j, λ ≥ 0. -/
theorem trial_bound {ι : Type*} (A B : ι → ℝ) (eps2 : ℝ → ℝ)
    (hbdd : ∀ x, 0 ≤ x → BddBelow (range fun i => A i + x * B i))
    (hvar : ∀ x, 0 ≤ x → eps2 x = ⨅ i, (A i + x * B i))
    (ψ : ℕ → ι) (aj bj : ℕ → ℝ) (hA : ∀ j, A (ψ j) ≤ aj j) (hB : ∀ j, B (ψ j) ≤ bj j) (j : ℕ) :
    ∀ x : ℝ, 0 ≤ x → eps2 x ≤ aj j + x * bj j := by
  intro x hx
  rw [hvar x hx]
  have := iInf_affine_le A B x (hbdd x hx) (ψ j)
  have := mul_le_mul_of_nonneg_left (hB j) hx
  linarith [hA j]

/-- ASSEMBLY: centre-2 convexity D(2,Z) = E(1,Z)+E(3,Z)-2E(2,Z) ≥ 0 for every Z > 0, from the named
hypotheses (cited theorems and numerical certificates), via the chord/concavity structure. -/
theorem centre2_convex
    (E eps : ℕ → ℝ → ℝ)
    -- Coulomb scaling and exact hydrogen
    (hscale : ∀ N : ℕ, ∀ Z : ℝ, 0 < Z → E N Z = Z ^ 2 * eps N (1 / Z))
    (hE1 : ∀ Z : ℝ, 0 < Z → E 1 Z = -(Z ^ 2) / 2)
    -- HVZ-type monotonicity E(2,Z) ≤ E(1,Z)
    (hHVZ : ∀ Z : ℝ, 0 < Z → E 2 Z ≤ E 1 Z)
    -- Lieb 1984: no binding of the third electron for Z ≤ 1
    (hLieb : ∀ Z : ℝ, 0 < Z → Z ≤ 1 → E 3 Z = E 2 Z)
    -- variational principle for N = 3 on [0,1] (family of states, bounded below)
    {ι : Type*} [Nonempty ι] (a b : ι → ℝ)
    (hbdd : ∀ x ∈ Icc (0:ℝ) 1, BddBelow (range fun i => a i + x * b i))
    (hvar3 : ∀ x ∈ Icc (0:ℝ) 1, eps 3 x = ⨅ i, (a i + x * b i))
    -- Pauli / hydrogenic limit
    (hPauli : eps 3 0 = -9 / 8)
    -- numerical certificate (Temple, Hill 1977): ε_2(1) ≥ c = -0.531
    (hTemple : (cc : ℝ) ≤ eps 2 1)
    -- numerical certificate (Hylleraas trials, rounded-up rational coefficients)
    (htrial : ∀ j, j < lineA.length → ∀ x : ℝ, 0 ≤ x →
        eps 2 x ≤ ((lineA.getD j 0 : ℚ) : ℝ) + x * ((lineB.getD j 0 : ℚ) : ℝ)) :
    ∀ Z : ℝ, 0 < Z → 0 ≤ E 1 Z + E 3 Z - 2 * E 2 Z := by
  intro Z hZ
  by_cases hZ1 : Z ≤ 1
  · have := hLieb Z hZ hZ1
    have := hHVZ Z hZ
    linarith
  · push Not at hZ1
    set x : ℝ := 1 / Z with hx
    have hx0 : 0 < x := by positivity
    have hx1 : x ≤ 1 := by rw [hx, div_le_one hZ]; exact hZ1.le
    have hxI : x ∈ Icc (0:ℝ) 1 := ⟨hx0.le, hx1⟩
    -- concavity of eps 3 on [0,1]
    have hconc : ConcaveOn ℝ (Icc (0:ℝ) 1) (eps 3) :=
      (concaveOn_iInf_affine (Icc (0:ℝ) 1) (convex_Icc 0 1) a b hbdd).congr
        (fun y hy => (hvar3 y hy).symm)
    have hch := chord_le (eps 3) hconc x hxI
    -- eps 3 1 = eps 2 1 (Lieb at Z = 1)
    have h31 : eps 3 1 = eps 2 1 := by
      have h := hLieb 1 one_pos le_rfl
      rw [hscale 3 1 one_pos, hscale 2 1 one_pos] at h
      simpa using h
    -- chord lower bound
    have hlow : -9/8 + (9/8 + (cc:ℝ)) * x ≤ eps 3 x := by
      have : (1 - x) * eps 3 0 + x * eps 3 1 ≥ (1 - x) * (-9/8) + x * (cc:ℝ) := by
        rw [hPauli, h31]; nlinarith [hTemple, hx0]
      nlinarith [this, hch]
    -- trial upper bound and covering
    obtain ⟨j, hj, hjm⟩ := cover x hxI
    have hup := htrial j hj x hx0.le
    have hG : 0 ≤ -1/2 + eps 3 x - 2 * eps 2 x := by nlinarith [hjm, hlow, hup]
    have e1 := hE1 Z hZ
    have e2 := hscale 2 Z hZ
    have e3 := hscale 3 Z hZ
    rw [e1, e2, e3, ← hx]
    have : -(Z ^ 2) / 2 + Z ^ 2 * eps 3 x - 2 * (Z ^ 2 * eps 2 x) = Z ^ 2 * (-1/2 + eps 3 x - 2 * eps 2 x) := by ring
    rw [this]
    positivity

end LeanChord

open LeanChord in
#print axioms concaveOn_iInf_affine
open LeanChord in
#print axioms chord_le
open LeanChord in
#print axioms iInf_affine_le
open LeanChord in
#print axioms affine_nonneg_of_endpoints
open LeanChord in
#print axioms cellsOK_true
open LeanChord in
#print axioms cover
open LeanChord in
#print axioms trial_bound
open LeanChord in
#print axioms centre2_convex
