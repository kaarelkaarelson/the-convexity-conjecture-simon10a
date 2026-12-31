import Simon10A

/-!
# Axiom Verification for Simon10A

Run `lake env lean Verify.lean` to verify that every theorem listed in the
preprint's Lean verification table depends only on Lean's three standard axioms:
`[propext, Classical.choice, Quot.sound]` (zero `sorryAx`, zero custom axioms).
-/

-- Theorem 1: GlobalConvexEnvelope.lean, ZeroEAAndCentralFieldNoGo.lean
#print axioms Simon10A.GlobalConvexEnvelope.two_copy_sector_lower_bound
#print axioms Simon10A.GlobalConvexEnvelope.strict_negative_slope_of_hvz
#print axioms Simon10A.GlobalConvexEnvelope.strict_binding_at_contacts
#print axioms Simon10A.GlobalConvexEnvelope.convex_above_excess_charge
#print axioms Simon10A.GlobalConvexEnvelope.neutral_cation_no_continuum
#print axioms Simon10A.ZeroEAAndCentralFieldNoGo.zero_ea_convexity_iff_no_dianion
#print axioms Simon10A.ZeroEAAndCentralFieldNoGo.straddling_neutrality_slope_bound

-- Theorem 2: ConcavityChordN2, SchurRemainderN3, LaguerreConvexOrder, MonopoleAndAssembly
#print axioms LeanChord.concaveOn_iInf_affine
#print axioms LeanChord.chord_le
#print axioms LeanChord.cellsOK_true
#print axioms LeanChord.cover
#print axioms LeanChord.centre2_convex
#print axioms LeanSchur.completed_square
#print axioms LeanSchur.schur_remainder
#print axioms LeanSchur.centre3_arith
#print axioms LeanSchur.centre3_convex
#print axioms LeanCX.sos_pos
#print axioms LeanCX.Xi_pos
#print axioms LeanCX.convex_order_measures
#print axioms LeanCX.F_deriv
#print axioms LeanCX.F_second
#print axioms LeanCX.delta_eq_CF
#print axioms LeanCX.delta_pos
#print axioms Simon10A.centre1_convex
#print axioms Simon10A.convex_of_unbound_right
#print axioms Simon10A.chord_convex_on_cell
#print axioms Simon10A.shelley_anchor_all_Z_ge
#print axioms Simon10A.bs4midz_z10_convex
#print axioms Simon10A.monopole_pair_midpoint_le
#print axioms Simon10A.monopoleEnergy_midpoint_le
#print axioms Simon10A.conformal_s4_convex
#print axioms Simon10A.simon_10a_e2e

-- Theorem 3: ClosedShellBounds.lean, AbelLayerCakeMP2.lean
#print axioms Simon10A.ClosedShellBounds.closed_shell_count_nat
#print axioms Simon10A.ClosedShellBounds.closed_shell_count_real
#print axioms Simon10A.ClosedShellBounds.discrete_k_ims_partition
#print axioms Simon10A.ClosedShellBounds.six_term_vnopair_sos
#print axioms Simon10A.AbelLayerCakeMP2.abel_layer_cake_identity
#print axioms Simon10A.AbelLayerCakeMP2.abel_layer_cake_upper_bound
#print axioms Simon10A.AbelLayerCakeMP2.closed_shell_nF_cubed_le
#print axioms Simon10A.AbelLayerCakeMP2.heat_kernel_3d_global_max
#print axioms Simon10A.AbelLayerCakeMP2.bach_eq72_cauchy_schwarz_fix

-- Theorem 4: CircularShellHalfFilling.lean
#print axioms Simon10A.CircularShellHalfFilling.circular_shell_half_filling_convex

-- Theorem 5: CoulombDoublesResolvent.lean, KatoCoulombPairBound.lean, ThreeBlockPMHSchur.lean
#print axioms Simon10A.CoulombDoublesResolvent.coulomb_resolvent_pointwise
#print axioms Simon10A.CoulombDoublesResolvent.finset_weighted_harmonic_le_arith
#print axioms Simon10A.CoulombDoublesResolvent.coulomb_resolvent_jensen
#print axioms Simon10A.CoulombDoublesResolvent.coulomb_resolvent_strict_lt
#print axioms Simon10A.CoulombDoublesResolvent.poisson_gradient_const_three
#print axioms Simon10A.CoulombDoublesResolvent.dyadic_geometric_sum_lt
#print axioms Simon10A.CoulombDoublesResolvent.dyadic_coercivity_factor
#print axioms Simon10A.CoulombDoublesResolvent.tf_screened_fresnel_cutoff
#print axioms Simon10A.KatoCoulombPairBound.kato_coulomb_pair_form_bound
#print axioms Simon10A.KatoCoulombPairBound.kato_coulomb_twice_sharper_than_hardy
#print axioms Simon10A.KatoCoulombPairBound.kato_coulomb_one_particle_bound
#print axioms Simon10A.KatoCoulombPairBound.fock_kinetic_domination
#print axioms Simon10A.KatoCoulombPairBound.pentadiagonal_sigma_s_coercive
#print axioms Simon10A.ThreeBlockPMHSchur.pmh_alpha_decoupled_schur
#print axioms Simon10A.ThreeBlockPMHSchur.pmh_scale_invariance
#print axioms Simon10A.ThreeBlockPMHSchur.woodbury_rank1_resolvent_identity

-- Theorem 6: AndersonRank1HF.lean
#print axioms Simon10A.AndersonRank1HF.anderson_rank1_convex

-- Theorem 7: SpinSwapHaloBound.lean, BartaExteriorBootstrap.lean, LargeSExcessImpossibility.lean, ResolventCoulombPositivity.lean
#print axioms Simon10A.SpinSwapHaloBound.su2_spin_swap_ge_one_third
#print axioms Simon10A.BartaExteriorBootstrap.bartaTrial_derivs
#print axioms Simon10A.BartaExteriorBootstrap.barta_exterior_dirichlet_pointwise
#print axioms Simon10A.BartaExteriorBootstrap.allsector_conditional_core_bootstrap
#print axioms Simon10A.BartaExteriorBootstrap.borromean_markov_sector3_bound
#print axioms Simon10A.LargeSExcessImpossibility.beta_s_triangle_lower_bound
#print axioms Simon10A.LargeSExcessImpossibility.beta_s_antipodal_cap_limit
#print axioms Simon10A.LargeSExcessImpossibility.beta_s_two_cap_lambda_limit
#print axioms Simon10A.LargeSExcessImpossibility.excess_ceiling_implies_convex
#print axioms Simon10A.ResolventCoulombPositivity.resolvent_coulomb_anticommutator_pos
#print axioms Simon10A.ResolventCoulombPositivity.nonlocal_lieb_multiplier_bound
#print axioms Simon10A.ResolventCoulombPositivity.gauss_wronskian_subshell_cap
#print axioms Simon10A.ResolventCoulombPositivity.rhf_benguria_lieb_subharmonic_core

-- Theorem 8: ConvexityObstructions.lean, ZeroEAAndCentralFieldNoGo.lean
#print axioms Simon10A.ConvexityObstructions.two_channel_unfrustrated
#print axioms Simon10A.ConvexityObstructions.three_channel_frustration
#print axioms Simon10A.ConvexityObstructions.pair_weight_borrowing_nogo
#print axioms Simon10A.ConvexityObstructions.pair_weight_preserving_core
#print axioms Simon10A.ConvexityObstructions.ferromagnetic_flat_band_excess
#print axioms Simon10A.ConvexityObstructions.ferromagnetic_excess_l1082
#print axioms Simon10A.ConvexityObstructions.midpoint_bregman_nonpos
#print axioms Simon10A.ZeroEAAndCentralFieldNoGo.central_field_asp_indefinite
#print axioms Simon10A.ZeroEAAndCentralFieldNoGo.hund_first_rule_cex_l12
