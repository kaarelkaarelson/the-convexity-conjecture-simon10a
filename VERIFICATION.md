# Verification Log

All builds and standalone verifiers below were executed cleanly from this repository on December 30, 2026.

## 1. Lean 4 Build and Axiom Audit

- **Toolchain:** `leanprover/lean4:v4.34.0` (Mathlib `v4.34.0`).
- **Command:** `cd lean && lake build && lake env lean Verify.lean`
- **Result:** Exit `0`, zero errors, zero `sorry`, zero custom axioms. All **81** audited theorems in `lean/Verify.lean` (out of **102** total `theorem`/`lemma` declarations across all **18** modules: `GlobalConvexEnvelope`, `ZeroEAAndCentralFieldNoGo`, `ConcavityChordN2`, `SchurRemainderN3`, `LaguerreConvexOrder`, `MonopoleAndAssembly`, `ClosedShellBounds`, `AbelLayerCakeMP2`, `CircularShellHalfFilling`, `CoulombDoublesResolvent`, `KatoCoulombPairBound`, `ThreeBlockPMHSchur`, `AndersonRank1HF`, `SpinSwapHaloBound`, `BartaExteriorBootstrap`, `ResolventCoulombPositivity`, `LargeSExcessImpossibility`, `ConvexityObstructions`) report only `[propext, Classical.choice, Quot.sound]` (or no axioms at all).

## 2. Python Standalone Execution (`python3 -W error`)

- **Syntax check:** `python3 -m compileall -q scripts/` — exit `0`.
- **Standalone execution under `python3 -W error` (0 warnings, 0 errors):**
  - `scripts/convex_envelope_and_base/cert_r113_l5.py` — `PASS` (`0.11s`)
  - `scripts/convex_envelope_and_base/check_z12_weighted_lo.py` — `PASS`
  - `scripts/convex_envelope_and_base/check_n3_low_z.py` — `PASS` (`36,421` leaves replayed, `eps_min=0.030403`)
  - `scripts/low_n_full_l2/check_n3_z250.py` — `PASS` (`12/12` NCs)
  - `scripts/closed_shells/checker.py` — `PASS` (`0.55s`, `32/32` NCs)
  - `scripts/open_subshells/check_all_n_energy_and_qstrip.py` — `PASS` (`0.57s`, `16/16` NCs)
  - `scripts/open_subshells/check_alkali_infinite_family.py` — `CROSSMIX PASS` (`5.00s`, `15/15` NCs)
  - `scripts/core_splitting/check_o2_mp2_alln.py` — `PASS` (`28/28` NCs)
  - `scripts/core_splitting/check_o4_pure_core_gap.py` — `PASS` (`30/30` NCs)
  - `scripts/core_splitting/check_o1_q232_asymp.py` — `PASS` (`1346s`, `32/32` NCs, `140-dps arb`, recorded in `o1_q232_out.txt`)
  - `scripts/open_subshells/checker.py` — `PASS` (`29/29` NCs)
  - `scripts/circular_shells/checker.py` — `PASS` (`1.78s`, `8/8` NCs)
  - `scripts/circular_shells/check_subshell_conv.py` — `SUBSHELLCONV PASS` (`139.6s`, `15/15` NCs)
  - `scripts/near_neutral_hf/check_perthame_vega_multiscale.py` — `PASS` (`0.17s`, `37/37` NCs)
  - `scripts/near_neutral_hf/check_dyadic_p47b.py` — `PASS` (`0.10s`, `26/26` NCs)
  - `scripts/near_neutral_hf/check_o2_outer_o7_o5.py` — `PASS` (`0.11s`, `36/36` NCs)
  - `scripts/near_neutral_hf/check_3block_pmh_schur.py` — `PASS` (`18/18` NCs)
  - `scripts/near_neutral_hf/check_kato_coulomb_sigma_s.py` — `PASS` (`12/12` NCs)
  - `scripts/near_neutral_hf/check_coulomb_resolvent.py` — `PASS` (`0.01s`, `22/22` NCs)
  - `scripts/hartree_fock/check_hf_i1_and_jhh_floor.py` — `PASS` (`0.05s`, `20/20` NCs)
  - `scripts/hartree_fock/check_ghf_uniqueness.py` — `PASS` (`18/18` NCs)
  - `scripts/hartree_fock/check_heavy_coord_hf.py` — `HEAVY_COORD PASS` (`8.78s`, `12/12` NCs)
  - `scripts/hartree_fock/check_ell0_concavity_virial.py` — `PASS` (`12/12` NCs)
  - `scripts/excess_charge/excess25/checker.py` — `EXCESS25 PASS` (`13s`, `14/14` NCs)
  - `scripts/dianions/checker.py` — `PASS` (`12/12` NCs)
  - `scripts/dianions/check_barta_exterior_bootstrap.py` — `PASS` (`12/12` NCs)
  - `scripts/obstructions/gate1_verify_c3_counterexample.py` — `PASS` (`D(5) = -0.048506`)
  - `scripts/obstructions/gate1_check_coulomb_and_exactness.py` — `PASS` (`D(2) = -6.1979e-5`)
  - `scripts/obstructions/check_fermi_pseudopotential_cex.py` — `PASS` (verified diverging ⟨r<sup>−1</sup>⟩ / J<sub>hh</sub> at F<sub>trip</sub> > 0)
- **Additional certificate bundles (recorded outputs included):** `scripts/low_n_full_l2/master_u5_complete.py`, `scripts/low_n_full_l2/heavylo26/checker.py`, `scripts/circular_shells/check_circular_sub.py`, `scripts/excess_charge/check_conformal_s4.py`, `scripts/excess_charge/verify_s4_psd_exact.py`, `scripts/excess_charge/weakmono_be3_b3/checker.py`, `scripts/excess_charge/anion2/checker.py`, `scripts/excess_charge/paulianion/checker.py`, `scripts/dianions/multianion_c3_s5_ca6_sc6/checker.py` (`504,851` boxes), and `scripts/dianions/helium_dianion_continuum_sos/checker.py` (`~5.5 min`, `256-bit arb`).

## 3. Preprint and Hygiene Audit

- `preprint.pdf` compiled cleanly via `pdflatex + bibtex + 2x pdflatex` with zero LaTeX errors, zero undefined citations/references, and visually verified pages.
- Zero personal absolute paths, zero secrets, zero build artifacts, zero progress-bar or internal campaign scaffolding, zero dollar-delimited LaTeX in GitHub Markdown files.
