# Open Problems for the Convexity Conjecture

Our partial closures, structural reductions, and sharp obstructions isolate eight concrete open problems: four primary conceptual barriers for the Convexity Conjecture (Simon's Problem 10A), and four finite, analytic-tail, or formalization problems with no known conceptual barrier.

---

## Primary Conceptual Open Problems (1–4)

### Open Problem 1 — Compact Atomic Dianion Non-Binding (N ∈ [Z + 2, Z + C], Z ≥ 3)
Prove that no non-relativistic single-nucleus atom with integer Z ≥ 3 admits a compact bound dianion, i.e., E<sup>F</sup>(N, Z) = E<sup>F</sup>(N − 1, Z) for all N ∈ [Z + 2, Z + C] (or, at minimum, rule out consecutive convex-envelope contact points (N<sub>1</sub>, N<sub>2</sub>) with N<sub>2</sub> ≥ Z + 2).
- **What is known here:** Theorem 1 removes all unbound continuum states and decouples the neutral/cationic sector N ≤ Z from this problem (and shows that on zero-EA atoms convexity at Z + 1 is equivalent to dianion non-binding). Theorem 2 closes Z = 1, 2 for all N (including an independent all-ℝ<sup>12</sup> continuum proof that He<sup>2−</sup> does not bind). Theorem 7 proves global ceilings N<sub>c</sub>(Z) < 1.092181 Z + 5.90231 and N<sub>c</sub>(Z) < 1.098661 Z + 4.3210 + 17.4719/√Z, certifies non-binding of Be<sup>3−</sup>, B<sup>3−</sup>, C<sup>3−</sup>, S<sup>5−</sup>, Ca<sup>6−</sup>, Sc<sup>6−</sup>, eliminates diffuse large-R two-electron halos without Lieb–Oxford constants, and establishes radial rHF subharmonicity and resolvent–Coulomb positivity.
- **What blocks naive routes:** Even Li<sup>2−</sup> (Z = 3, N = 5) and Be<sup>2−</sup> (Z = 4, N = 6) remain open on full L²(ℝ<sup>3N</sup>) without external unverified certificates. Our five-line proof of lim<sub>s→∞</sub> β<sub>s</sub> = 1/2 rules out the large-s power-weight program, D<sup>HF</sup> ≡ 0 above N<sub>c</sub><sup>HF</sup> prevents Hartree–Fock lifts, and pure one-/two-electron radial weights fail repulsive Whittaker tails.

### Open Problem 2 — Universal Single-Atom Hartree–Fock Convexity (3 ≤ N ≤ Z)
Prove D<sup>GHF</sup>(N, Z) ≥ 0 for all integers 3 ≤ N ≤ Z, allowing arbitrary non-collinear GHF minimizers.
- **What is known here:** Theorem 6 establishes a uniform ionization floor I<sub>1</sub><sup>HF</sup>(N, Z) ≥ c<sub>0</sub> > 0 and J<sub>hh</sub> ≥ c<sub>J</sub> > 0 across all 1 ≤ N ≤ Z, global spin-unpolarized uniqueness in the full 3D continuum for N = 2 (Z > 1.49214), N = 10 (Z ≥ 16.5), and N = 4 (Z ≥ 100) (giving D<sup>UHF</sup>(3, Z) > 0 for Z ≥ 100), exact l = 0 superharmonic virial bounds, and a six-line proof of D<sup>GHF</sup>(N) ≥ 0 for every single-impurity rank-1 Anderson model.
- **What blocks naive routes:** Multi-center counterexamples (`DLN-star`, 2024) already violate Hartree–Fock convexity, rank-2 Anderson models fail sharply (U<sub>c</sub> = 5.769889), SO(3) × SU(2) central-field averages fail identically (det A<sub>sp</sub> = −14/45, D<sup>sym</sup>(3, Z) = −(77/1024) Z), midpoint three-point Bregman bounds are always non-positive, Z-derivative convexity fails at real 3d shell crossings (Sc), single-shell UHF violates Hund's first-rule monotonicity at l = 12 (−1/621), and field-free boron breaks collinear UHF in non-collinear GHF by −1.724 mHa.

### Open Problem 3 — Full-N Near-Neutral Core-Valence Correlation Cancellation (N ∈ [c Z<sup>3/4</sup>, Z])
Prove D<sup>F</sup>(N, Z) > 0 across the near-neutral and growing-cation strip N ∈ [c Z<sup>3/4</sup>, Z], cancelling −Θ(Z ln Z) bulk correlation against an O(1) convexity signal D<sup>HF</sup>.
- **What is known here:** Theorem 5 proves 3D non-spherical HF pointwise density ceilings, a five-line Perthame–Vega Morrey bound ‖J<sub>h</sub>‖<sub>∞</sub> ≤ C Z<sup>1/6</sup> ln Z, a multi-scale virial bound J<sub>hh</sub> ≤ C ln Z, dyadic core coercivity to o(Z<sup>1/6</sup>), negative-gap-free virtual splits, strong-cation virtual closure (q ≥ C Z<sup>0.25011</sup> (ln Z)<sup>1.50064</sup>), a three-line unconditional two-electron Coulomb-dominated doubles resolvent bound, and exact 3D Thomas–Fermi screened O(1) saturation of Fresnel-tube core relaxation.
- **Sharp open sub-questions:**
  1. Remove the final single ln Z factor from ‖J<sub>h</sub>‖<sub>∞</sub> ≤ C Z<sup>1/6</sup> ln Z and J<sub>hh</sub> ≤ C ln Z by exploiting nonlinear Hartree–Fock self-consistency (linear-TF estimates alone cannot beat orbital collapse m(3b<sub>Z</sub>) = 0.9964 at l = 39, Z = 90,794), or prove m(B<sub>b</sub>)² / b<sub>Z</sub> ≤ c<sub>*</sub> ≪ 1 to trigger the 3D TF-screened O(1) saturation bound.
  2. Lift the two-electron Coulomb doubles resolvent to full N-electron states without N<sub>c</sub> ≥ 3 Liang pair-weight borrowing (exact algebraic no-go), spatial IMS localization (q<sup>2/3</sup>–q<sup>5/3</sup> ≫ q<sup>1/3</sup>), or exterior-support 1-orbital EKT bounds (Sommerfeld–TF Airy wipeout).

### Open Problem 4 — Degenerate Near-Circular Single-Shell Convexity (n − l = o(n), l ≥ 1082, m ∈ [13, 2l])
Prove D<sub>n,l</sub>(m) > 0 for the first-order Z → ∞ single-shell problem across the near-circular wedge n − l = o(n) for l ≥ 1082 and 13 ≤ m ≤ 2l.
- **Why it is unavoidable:** lim<sub>Z→∞</sub> Z D<sup>F</sup>(N<sub>base</sub> + m, Z) = D<sub>l</sub>(m), so positivity of D<sub>l</sub>(m) for all l ≥ 0, 1 ≤ m ≤ 4l + 1 is mathematically necessary for the Convexity Conjecture.
- **What is known here:** Theorem 4 certifies all non-circular subshells l = 0..8 and bulk 9 ≤ l ≤ 0.97 n − 0.5 without Hund's second rule, circular 0 ≤ l ≤ 1081 exhaustively (exact crossover at l = 1081/1082), uniform `erf`-split closure for m ≤ 12 and m ≥ 4l − 10 for all l ≥ 1082, exact half-filling m = 2l + 1, and full SO(4) shell n = 2 (m = 1..7).
- **What blocks naive routes:** Section 7 rules out 1-body transfers on SO(3)-mixed cat states, all separate-bound (Lieb–Oxford, Casimir, S<sub>±</sub>) lower bounds even with Pauli 0 ≤ γ ≤ I, coupled SO(3) × SU(2) 2-RDM PQG linear programs (gap diverges as Θ(ln l)–Θ(l<sup>0.61</sup>)), uniform Fermi-liquid HF (dense shell is ferromagnetic by +1081 F<sup>0</sup> at l = 1082), and infinite-range 2D Wigner elastic relaxation (+0.32874 ρ<sup>1/2</sup>) or optimal-transport midpoint maps (+Θ(√m)). In the dilute regime 13 ≤ m ≪ √l, the problem contains discrete convexity of the classical Thomson problem on S².

---

## Finite, Analytic-Tail, and Formalization Open Problems (5–8)

### Open Problem 5 — Intermediate-Z Full-L² Finite Gaps (N = 3..10)
Close N = 3 on Z ∈ (2.165, 250) self-contained (or (2.165, 10) anchored on SYT 2026) on the full antisymmetric continuum space L²(ℝ<sup>9</sup>; (ℂ²)<sup>⊗3</sup>) — explicitly bounding the orthogonal complement η ∈ Ran(J<sub>k</sub>)<sup>⊥</sup> omitted in withdrawn subspace-only proofs (where the exact zero-W<sub>cc</sub>-loss N<sub>c</sub> = 2 spectator disjointness identity of Section 7 directly applies) — and close N = 4..9 on [N, Z<sub>0</sub>(N)) and N = 10 on [10, 55) (Palsson 2026 C<sub>LO</sub> = 1.4508, or [10, 112) core-projected BH).

### Open Problem 6 — Completion of Hydrogenic Core-Screened Subshell Splitting
Close the remaining 1,783 finite (n, l) pairs (l ≤ 3, n < 650) for the pure core gap and the remaining finite bridge 17 ≤ n < 200,000 for the off-diagonal Q<sub>2,32</sub> dual bound (already sealed asymptotically for all n ≥ 200,000 and a<sub>F</sub> = 0, n ≥ 17 in Section 3) to establish positivity of the hydrogenic core-screened splitting g<sub>l</sub>(n) > 0 unconditionally for every n ≥ 2 and every 0 ≤ l ≤ n − 2.

### Open Problem 7 — Size-Consistent Large-Z Open-Subshell Correlation Bounds
Replace the O(n)-growing global scalar Schur remainder and the k<sub>n</sub> ~ 33,403 Bach threshold in Section 3 by size-consistent open-subshell bounds valid for all n ≥ 2 and all m' ∈ [1, 2d − 1] at Z ≥ 266.251 N<sup>4/3</sup>, closing the remaining gap between N<sup>4/3</sup> and the fixed-midpoint N<sup>5/3</sup> split on fixed-eccentricity shells l ≤ 0.9 n.

### Open Problem 8 — End-to-End Lean 4 Integration
Connect the 18 Lean 4 modules in `lean/Simon10A/` directly to the analytic continuum Coulomb Hamiltonian library of Armstrong–Loher (`scottnarmstrong/LiebThirring`, as initiated for the bare statement in `mucoucah/physics-open-problems-lean`), discharging the abstract `AtomicModel` hypotheses and formalizing the key ball-arithmetic and spectral enclosures inside Lean 4.
