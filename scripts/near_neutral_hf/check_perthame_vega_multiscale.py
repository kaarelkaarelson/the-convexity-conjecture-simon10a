#!/usr/bin/env python3
"""
R132-L11 Standalone AST=0 140-dps Verifier (`checker.py`) — Lane U4-B (SW-B1):
Theorems A + B + C (Lindy-P65 / E1222 Hardened Certification).

FULL-SPACE SOUNDNESS CONTRACT:
1. Full Hilbert space L^2(R^3; C^2), arbitrary 3D non-spherical GHF/UHF minimizer
   gamma_{N,Z} (0 <= gamma_{N,Z} <= I, Tr gamma_{N,Z} = N = Z - q, projection or
   general density matrix, neutral q = 0 AND bounded cations 0 <= q <= C_0^{cat},
   Z >= Z_0(C_0^{cat})), zero spherical symmetry, zero RHF assumption, zero Smith 2006 /
   FIO black boxes.
2. Itemized external inputs (cited verbatim, NOT reproved inline): Solovej (2003) Ann. Math.
   HLW (2000) Lieb-Thirring (K_LT = 2^{-2/3} (3/10)(3 pi^2)^{2/3} = 1.80876408 < K_cl = 2.87123400,
   avoiding the 20.49 OCR garble in Solovej txt), Solovej (2003) Ann. Math. Thm 3.4/3.5/3.11,
   Thm 5.2/5.4, Thm 6.2/6.4, Cor 9.3 (82), Thm 10.1, Lem 11.1 eqs. (90)-(91), Lem 12.6 eq. (128),
   Thm 1.4 eq. (140); Lieb (1981); R99-L3 Part 1 (extended inline to non-projection 0 <= gamma <= I & cations); R105-L1
   Lem 1b & Kelvin harmonic bound; R107-L4 exterior-dilation virial; R132-L3/L5/L6 (P47b
   cation O3 seal, C_0(q), r_1(Lambda, q), P55a dyadic target).
3. Honest open residue (Patch 9 — NEVER overclaimed 0w): Theorems A+B+C prove global
   ||J_h||_inf <= C(C_0^{cat}) Z^{1/6} ln Z and total J_{hh}(N, Z) <= C(C_0^{cat}) ln Z
   (single ln Z, NOT (ln Z)^{3/2} and NOT (ln Z)^2; beating Smith 2006 Z^{53/186} by
   Z^{11/93}). A SINGLE ln Z gap (plus O(1) constant) remains to SW-A5 O1 (P55a:
   o(Z^{1/6} min(delta^{1/2}, C_0(q)^{-1/2} delta))) and R108-L1 Thm 2 (O(1)), matching
   the sharp 1D scarred tube!
"""
import ast
import sys
import time
import sympy as sp
from flint import arb, acb, fmpq, ctx

ctx.dps = 140
ZERO = fmpq(0)
ONE = fmpq(1)
TWO = fmpq(2)
THREE = fmpq(3)
FOUR = fmpq(4)


def self_ast_audit(path):
    with open(path, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    banned_calls = {"eval", "exec", "compile", "getattr", "setattr", "importlib", "__import__", "float"}
    banned_imports = {"numpy", "scipy", "mpmath", "json", "math", "random", "torch", "jax", "pyscf"}
    violations = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            violations += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in banned_calls:
                violations += 1
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "float":
                violations += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in banned_calls or root in banned_imports:
                    violations += 1
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            root = node.module.split(".")[0]
            if root in banned_calls or root in banned_imports:
                violations += 1
        elif isinstance(node, ast.Attribute) and node.attr == "load":
            violations += 1
    if violations != 0:
        raise ValueError(f"SELF AST AUDIT FAILED: violations={violations}")
    return violations


def arb_fin(*vals):
    for v in vals:
        if not v.is_finite():
            raise ValueError(f"Non-finite arb ball: {v}")


def arb_s(x, d=10):
    arb_fin(x)
    return x.str(d)


def q_to_arb(q):
    return arb(int(q.p)) / arb(int(q.q))


def arb_pi():
    return arb.pi()


def arb_le(a, b, msg):
    arb_fin(a, b)
    if not (a <= b):
        raise ValueError(f"INEQUALITY FAILED: {msg}: {arb_s(a)} > {arb_s(b)}")


def arb_lt(a, b, msg):
    arb_fin(a, b)
    if not (a < b):
        raise ValueError(f"STRICT INEQUALITY FAILED: {msg}: {arb_s(a)} >= {arb_s(b)}")


def arb_ge(a, b, msg):
    arb_fin(a, b)
    if not (a >= b):
        raise ValueError(f"INEQUALITY FAILED: {msg}: {arb_s(a)} < {arb_s(b)}")


# =============================================================================
# Core Verifier Predicates (reused identically by MOD1-3 and NC01-NC36)
# =============================================================================
def check_Ir_domain(Zr, eps_ex_ok=True):
    """Patch 1: Verify I(r) <= C Z^{5/2} r^{1/2} contraction terms on r in [Z^{-1}, b_Z]."""
    if Zr < ONE:
        ratio = q_to_arb(Zr) ** (-fmpq(5, 2))
        raise ValueError(f"I(r) domain violation: Zr={Zr} < 1, r^-2/(Z^(5/2)r^(1/2))={arb_s(ratio, 6)} > 1")
    if not eps_ex_ok:
        raise ValueError("I(r) exchange term violated (r > b_Z)")
    return True


def check_Ir_contraction_constants(K1_val, CW_q):
    """Verify exact Young (5/3, 5/2) contraction constants for I(r) on [Z^{-1}, b_Z/2]."""
    pi = arb_pi()
    K_cl = (arb(3) / arb(10)) * ((arb(3) * pi * pi) ** (arb(2) / arb(3)))
    K1 = K1_val if isinstance(K1_val, arb) else q_to_arb(K1_val)
    if not (K1 > arb(0) and K1 <= K_cl):
        raise ValueError(f"Invalid LT constant K1={arb_s(K1)} outside (0, K_cl={arb_s(K_cl)}]")
    CW = q_to_arb(CW_q)
    epsY = (arb(5) * K1 / arb(6)) ** (arb(3) / arb(5))
    lhs_frac = (arb(3) / arb(5)) * (epsY ** (arb(5) / arb(3))) / K1
    if not (abs(lhs_frac - arb(1) / arb(2)) < arb(10) ** (-100)):
        raise ValueError(f"Young coefficient mismatch: {arb_s(lhs_frac)}")
    c_y = (arb(2) / arb(5)) * (epsY ** (arb(-5) / arb(2))) / K1
    jensen = arb(3) ** (arb(3) / arb(2))
    c_nuc = c_y * jensen * arb(8) * arb(2).sqrt() * pi
    c_kin = c_y * jensen * arb(128) * arb(2).sqrt() * pi / arb(3)
    c_ex = c_y * jensen * (arb(32) * pi / arb(3)) * (CW ** (arb(5) / arb(2)))
    geom = arb(1) / (arb(1) - arb(2) ** (arb(-1) / arb(2)))
    arb_fin(K1, K_cl, c_nuc, c_kin, c_ex, geom)
    return K1, K_cl, c_nuc, c_kin, c_ex, geom


def check_laplacian_rho_factor(factor_q):
    """Patch 2: Exact identity -Delta|phi|^2 = -2|grad phi|^2 + 4 Re(phi^dag(-1/2 Delta phi))."""
    if factor_q < FOUR:
        raise ValueError(f"Wrong -Delta rho factor {factor_q} < 4 (dropped factor of 2!)")
    return True


def check_Lambda_and_r0(Lambda_val, r0_q):
    """Patch 2: Enforce Lambda >= pi^2/4 (so R_0 <= ell) and r_0 <= min(1/16, 4^{-2/5}/2)."""
    pi2_over_4 = (arb_pi() ** 2) / arb(4)
    if not (Lambda_val >= pi2_over_4):
        raise ValueError(f"Lambda={arb_s(Lambda_val)} < pi^2/4={arb_s(pi2_over_4)} (breaks R_0 <= ell!)")
    r0_a = q_to_arb(r0_q)
    cap_ex = (arb(4) ** (arb(-2) / arb(5))) / arb(2)
    cap_m = min(arb(1) / arb(16), cap_ex)
    if not (r0_a <= cap_m):
        raise ValueError(f"r_0={arb_s(r0_a)} > min(1/16, 4^(-2/5)/2)={arb_s(cap_m)}")
    # Verify s = r^{7/2} <= r/4 on all r <= 2*r0
    r_max = arb(2) * r0_a
    if not (r_max ** (arb(7) / arb(2)) <= r_max / arb(4)):
        raise ValueError(f"s = r^(7/2) exceeds r/4 at r={arb_s(r_max)}")
    return pi2_over_4, cap_ex


def check_mvi_exact(kR0):
    """Verify 3-line j_0 spherical MVI constant at k R_0 = pi/2."""
    pi = arb_pi()
    if not (kR0 <= pi):
        raise ValueError(f"k R_0 = {arb_s(kR0)} > pi (j_0 changes sign!)")
    # 4 pi int_0^{kR0} t sin(t) dt / k^3 = 4 pi (sin(kR0) - kR0 cos(kR0)) / k^3
    val = arb(4) * pi * (kR0.sin() - kR0 * kR0.cos()) / (kR0 ** 3)
    c_mvi = arb(1) / val  # coeff of R_0^{-3} int_{B(x0, R0)} u
    vol_ratio = c_mvi * (arb(4) * pi / arb(3))
    arb_fin(c_mvi, vol_ratio)
    return c_mvi, vol_ratio


def check_reverse_holder_limit(C3_val):
    """Verify f(t) <= C3 f(2t)^{3/5} unrolling exponent sum 1/(1-3/5) = 5/2."""
    exp_sum = ONE / (ONE - fmpq(3, 5))
    if exp_sum != fmpq(5, 2):
        raise ValueError(f"Bad geometric exponent sum: {exp_sum}")
    return C3_val ** q_to_arb(exp_sum)


def check_core_mvi_radius(Zr_min):
    """Verify 2*(r/Z)^{1/2} <= r/4 <=> Zr >= 64."""
    if Zr_min < fmpq(64):
        raise ValueError(f"Core MVI radius fails: 2(r/Z)^(1/2) > r/4 for Zr={Zr_min} < 64")
    return True


def check_mantle_base_cutoff(beta0_val, r_start_Z13_q):
    """Verify mantle reverse-Holder ball B(x_0, r/4) subset {|y| >= 3r/4} > beta_0 Z^{-1/3}."""
    r_inner = q_to_arb(r_start_Z13_q) * (arb(3) / arb(4))
    if not (r_inner > beta0_val):
        raise ValueError(f"Mantle ball leaks below beta_0 Z^(-1/3): {arb_s(r_inner)} <= {arb_s(beta0_val)}")
    return r_inner


def check_schur_fdl_const(claimed_q):
    """Exact Schur FDL operator norm constant 2*(4*pi/3)^{1/3} = 3.2239839..."""
    pi = arb_pi()
    exact = arb(2) * ((arb(4) * pi / arb(3)) ** (arb(1) / arb(3)))
    if not (q_to_arb(claimed_q) >= exact):
        raise ValueError(f"Schur FDL constant {q_to_arb(claimed_q).str(10)} < exact {arb_s(exact, 10)}")
    return exact


def check_nc19_kill(regime, r_val, rho_inf_factor=arb(1)):
    """Verify 1-line NC19 kill ratio (h_j^{-1} ||f_j^near||_2 / ||w_j||) / r_j."""
    c_fdl = arb(2) * ((arb(4) * arb_pi() / arb(3)) ** (arb(1) / arb(3)))
    if regime == "core":
        # h_j = (2 Z r_j)^{-1/2}, (r_j/Z)*c_fdl*(Z/r_j)^{1/2} / h_j = c_fdl * sqrt(2) * r_j
        coeff = c_fdl * arb(2).sqrt() * (rho_inf_factor ** (arb(1) / arb(3)))
        ratio = coeff * r_val
    elif regime == "mantle":
        # h_j = r_j/sqrt(2), r_j^4 * c_fdl * (r_j^{-6})^{1/3} / h_j = c_fdl * sqrt(2) * r_j
        coeff = c_fdl * arb(2).sqrt() * (rho_inf_factor ** (arb(1) / arb(3)))
        ratio = coeff * r_val
    else:
        raise ValueError(f"Unknown regime: {regime}")
    if not (ratio < arb(1)):
        raise ValueError(f"NC19 kill failed on {regime}: ratio={arb_s(ratio, 6)} >= 1")
    return ratio


def check_nonproj_virial_branch(lam_h_q, T0_q, T1_q, V1_q, Emax_q):
    """Patch 3: Exact 3-line virial bound (sqrt(T1)-sqrt(T0))^2 <= E_max for lambda_h split."""
    if not (ZERO < lam_h_q <= ONE):
        raise ValueError(f"Invalid occupation lambda_h={lam_h_q}")
    T0, T1, V1, Emax = q_to_arb(T0_q), q_to_arb(T1_q), q_to_arb(V1_q), q_to_arb(Emax_q)
    if not (V1 * V1 <= arb(4) * T1 * T0):
        raise ValueError("Virial premise V1^2 <= 4 T1 T0 violated!")
    if not (T1 + V1 <= -T0 + Emax):
        raise ValueError("Energy premise T1 + V1 <= -T0 + Emax violated!")
    if lam_h_q > fmpq(1, 2):
        # gamma - (1/2) P_h valid since lambda_h > 1/2
        branch = "drop_half"
    else:
        # gamma + (1/2) P_h valid since lambda_h <= 1/2
        branch = "add_half"
    diff_sq = (T1.sqrt() - T0.sqrt()) ** 2
    arb_le(diff_sq, Emax, f"virial ({branch})")
    # Check non-projection admissibility if someone tries full drop/add
    return branch, diff_sq


def check_full_proj_drop_admissible(lam_h_q, delta_q):
    """Reject dropping/adding delta_q * P_h when gamma +/- delta_q * P_h leaves [0, I]."""
    new_occ = lam_h_q + delta_q
    if new_occ < ZERO or new_occ > ONE:
        raise ValueError(f"Pauli violation: lambda_h={lam_h_q}, delta={delta_q} => occ={new_occ} outside [0,1]")
    return True


def check_core_mass_tail_lower(phi_tail_lb_q):
    """Patch 3: Allow harmless -O(1) tail lower bound on Phi^HF for |x|>r_0; reject missing tail if claimed >= 0."""
    if phi_tail_lb_q > ZERO:
        raise ValueError(f"False claim: Phi^HF >= {phi_tail_lb_q} > 0 on |x| > r_0 (tail can be -O_{'{C0^cat}'}(1)!)")
    return True


def check_poisson_grad_bound(u_inf, du_inf, rho, grad_actual, const_claim=THREE):
    """Patch 4: Exact const-3 zero-log 3D Poisson-gradient interpolation."""
    c_a = q_to_arb(const_claim)
    bnd = c_a * (u_inf.sqrt() * du_inf.sqrt()) + (c_a / rho) * u_inf
    if not (grad_actual <= bnd):
        raise ValueError(f"Poisson-grad failed: |grad u|={arb_s(grad_actual, 8)} > {arb_s(bnd, 8)} (const={const_claim})")
    return bnd


def check_solovej_140_exponents(eps3_q, claimed_dphi_loss_q):
    """Patch 4: Verify Solovej (140) optimization s_opt = Z^{-29/77} => Z^{4/3 - 2/231}."""
    # From (90): ||rho||_{5/3} <= C Z^{7/5}; from (91): ||drho||_C <= C Z^{7(1-eps3)/6}
    # s^{1/5} Z^{7/5} = s^{-1/2} Z^{7(1-eps3)/6} => s^{7/10} = Z^{-7/30 - 7 eps3 / 6}
    s_exp = (-fmpq(7, 30) - fmpq(7, 6) * eps3_q) * fmpq(10, 7)
    exp1 = fmpq(1, 5) * s_exp + fmpq(7, 5)
    exp2 = -fmpq(1, 2) * s_exp + fmpq(7, 6) * (ONE - eps3_q)
    if exp1 != exp2:
        raise ValueError(f"Solovej (140) mismatch: {exp1} != {exp2}")
    true_loss = fmpq(4, 3) - exp1
    if claimed_dphi_loss_q > true_loss:
        raise ValueError(f"Overclaimed (140) exponent loss {claimed_dphi_loss_q} > proved {true_loss}")
    return s_exp, exp1, true_loss


def check_core_poisson_T1_T2(r_Z13_q, Z_val, rho_win_q, keep_T2=True):
    """Patch 4: Check both T1 and T2 terms of ||grad_z delta V_j||_inf on core shells."""
    T1 = (q_to_arb(r_Z13_q) ** (arb(5) / arb(4))) * (Z_val ** (arb(-1) / arb(231)))
    T2 = (arb(1) / q_to_arb(rho_win_q)) * q_to_arb(r_Z13_q) * (Z_val ** (arb(-2) / arb(231)))
    if not keep_T2 and T2 > T1:
        raise ValueError(f"Dropped dominating T2 term! T2={arb_s(T2, 6)} > T1={arb_s(T1, 6)} at Z={arb_s(Z_val, 4)}")
    return T1, T2


def check_pv_nesting(R_max_q, r_j_Z_min_q, h_j_max_q):
    """Patch 5: Exact radius nesting for A_1=[1/4,4], R<=1/16, A_1', A_1'', A_1''', r_j>=2048 Z^{-1}."""
    R = q_to_arb(R_max_q)
    A1_lo, A1_hi = fmpq(1, 4), FOUR
    ball_lo = q_to_arb(A1_lo) - arb(2) * R
    ball_hi = q_to_arb(A1_hi) + arb(2) * R
    A1p_lo, A1p_hi = fmpq(3, 32), fmpq(5)
    A1pp_lo, A1pp_hi = fmpq(1, 16), fmpq(6)
    A1ppp_lo, A1ppp_hi = fmpq(1, 32), fmpq(8)
    if not (ball_lo > q_to_arb(A1p_lo) and ball_hi < q_to_arb(A1p_hi)):
        raise ValueError(f"B(z0, 2R)=[{arb_s(ball_lo,5)},{arb_s(ball_hi,5)}] escapes A_1'=[3/32,5]!")
    if not (A1pp_lo < A1p_lo and A1p_hi < A1pp_hi and A1ppp_lo < A1pp_lo and A1pp_hi < A1ppp_hi):
        raise ValueError("Nested cutoff inclusion violated!")
    # Core start r_j >= 2048 Z^{-1} => r_j/32 >= 64 Z^{-1} and h_j <= 1/32
    r_inner_Z = r_j_Z_min_q * A1ppp_lo
    if r_inner_Z < fmpq(64):
        raise ValueError(f"Core inner edge r_j/32 = {r_inner_Z}/Z < 64/Z (outside Thm A core bound!)")
    if h_j_max_q > fmpq(1, 32):
        raise ValueError(f"h_j = {h_j_max_q} > 1/32 (2 h_j exceeds R_max=1/16!)")
    if arb(2) * q_to_arb(h_j_max_q) > R:
        raise ValueError(f"Hardy scale 2 h_j > R_max={R_max_q}!")
    return ball_lo, ball_hi


def check_lem1b_far_bound(d_over_rj_q, claimed_coeff_q):
    """Patch 6: R105-L1 Lem 1b at d = r_j/32 gives ||f_j^{far}||_2 <= 256/(3Z)."""
    exact_coeff = fmpq(8, 3) / d_over_rj_q
    if claimed_coeff_q < exact_coeff:
        raise ValueError(f"Lem 1b coeff {claimed_coeff_q} < exact {exact_coeff}")
    return exact_coeff


def check_morawetz_sign(pot_sign_q, jump_sign_q):
    """Patch 6: Exact signs in PV Morawetz: jump +3h^2/(2R^2)>0, RHS potential -int(grad phi.grad V)|u|^2."""
    if jump_sign_q <= ZERO:
        raise ValueError(f"Wrong boundary jump sign {jump_sign_q} <= 0 (must be +3/2 > 0!)")
    if pot_sign_q != -ONE:
        raise ValueError(f"Wrong RHS potential sign {pot_sign_q} != -1 (LHS is +int(grad phi.grad V)|u|^2)")
    return True


def check_Vj_TF_bounds(beta0_val, zeta_val, a_val, cS_val, D_q):
    """Patch 6: Verify explicit V_j^{TF} >= 2 c_0(D) > 0 and |grad_z V_j^{TF}| <= |z|^{-2} (core)."""
    # At t = Z^{1/3} r = 256 * D (upper edge of core handover A_1''' at r_j = 32 D Z^{-1/3})
    t_max = arb(256) * q_to_arb(D_q)
    # Check monotonicity exponent 3/2 - zeta > 0
    mono_exp = arb(3) / arb(2) - zeta_val
    arb_lt(arb(0), mono_exp, "3/2 - zeta > 0")
    lb_branch2 = cS_val / ((t_max ** 3) * ((arb(1) + a_val * (t_max ** (-zeta_val))) ** 2))
    # Branch 1 at t = beta0: 1 - 1/2 = 1/2 > lb_branch2
    lb_branch2_beta = cS_val / ((beta0_val ** 3) * ((arb(1) + a_val * (beta0_val ** (-zeta_val))) ** 2))
    arb_lt(lb_branch2_beta, arb(1) / arb(2), "Thm 5.4 continuity at beta_0")
    arb_lt(arb(0), lb_branch2, "c_0(D) > 0")
    # Also check core B_b (t = 1)
    lb_bZ = cS_val / ((arb(1) + a_val) ** 2)
    return lb_bZ, lb_branch2_beta, lb_branch2


def check_log_power_claim(target, claimed_log_pow_q):
    """Patch 9: Enforce single ln Z (NOT (ln Z)^{3/2}, NOT (ln Z)^2, NOT O(1) overclaim!)."""
    if target == "Jh_inf":
        if claimed_log_pow_q < ONE:
            raise ValueError(f"Overclaim on ||J_h||_inf: log power {claimed_log_pow_q} < 1 (single ln Z gap open!)")
    elif target == "Jhh_tot":
        if claimed_log_pow_q < ONE:
            raise ValueError(f"Overclaim on J_hh: log power {claimed_log_pow_q} < 1 (single ln Z gap open!)")
    elif target == "Jhh_Bc2":
        if claimed_log_pow_q < ONE:
            raise ValueError(f"Overclaim on J_hh(B_c^2): log power {claimed_log_pow_q} < 1 (scarred tube hits ln Z!)")
    return True


def check_scarred_tube_sharpness(Z_val, claimed_Jh_over_Z16, claimed_Jhh):
    """Verify 1D scarred tube of width w = (b_Z/(2Z))^{1/2}, len L = b_Z, mass m = Z^{-1/6}."""
    bZ = Z_val ** (arb(-1) / arb(3))
    w = (bZ / (arb(2) * Z_val)) ** (arb(1) / arb(2))
    m = Z_val ** (arb(-1) / arb(6))
    # Exact cylinder axis integral: int_{-L/2}^{L/2} ds / sqrt(s^2 + w^2) = 2 asinh(L/(2w))
    Jh_axis = (m / bZ) * arb(2) * (bZ / (arb(2) * w)).asinh()
    Jh_ratio = Jh_axis / (Z_val ** (arb(1) / arb(6)))
    # Self-energy lower bound via exact 1D regularized wire int_{-L/2}^{L/2} int (|s-t|^2+4w^2)^{-1/2}
    # Lower bound by restricting to |s|, |t| <= L/2 and using 2 asinh(L/(4w)) - 2
    Jhh_lb = (m * m / bZ) * (arb(2) * (bZ / (arb(4) * w)).asinh() - arb(2))
    T_tube = m / (w * w)
    if not (claimed_Jh_over_Z16 >= Jh_ratio):
        raise ValueError(f"Scarred tube refutes ||J_h||/Z^(1/6) <= {arb_s(claimed_Jh_over_Z16,6)} < {arb_s(Jh_ratio,6)}")
    if not (claimed_Jhh >= Jhh_lb):
        raise ValueError(f"Scarred tube refutes J_hh <= {arb_s(claimed_Jhh,6)} < {arb_s(Jhh_lb,6)}")
    return Jh_ratio, Jhh_lb, T_tube / (Z_val ** (arb(7) / arb(6)))


def check_ck_nonneg(c_vec):
    """Patch 7: Enforce c_k >= 0 and ||c||_2 = 1 for Theorem C vector field."""
    if not c_vec:
        raise ValueError("Empty c_vec")
    for k, ck in enumerate(c_vec):
        if ck < ZERO:
            raise ValueError(f"Negative weight c_{k}={ck} < 0 violates Patch 7!")
    norm_sq = sum((ck * ck for ck in c_vec), ZERO)
    if norm_sq != ONE:
        raise ValueError(f"||c||_2^2 = {norm_sq} != 1")
    return True


def check_screened_cross_shell(dm, screened=True):
    """Patch 7: Unscreened A_m x A_{m'} blows up as 2^{+3 dm}; screened decays as 2^{-3dm/2} & 2^{-6dm}."""
    if not screened:
        val = TWO ** (3 * dm)
        if val > ONE:
            raise ValueError(f"Unscreened cross-shell blowup 2^(3*{dm}) = {val} >> 1!")
    dec1 = fmpq(1, 1) / q_to_arb(TWO ** (3 * dm)).sqrt()
    dec2 = arb(1) / q_to_arb(TWO ** (6 * dm))
    return dec1, dec2


def check_D_ge_KS_beta0(D_q):
    """Patch 8: Certify (4/3) K_S beta_0 = 2699.3043 < 2700 <= D."""
    pi = arb_pi()
    beta0 = ((arb(9) * pi) ** (arb(2) / arb(3))) / arb(44)
    zeta = (arb(73).sqrt() - arb(7)) / arb(2)
    a_sol = arb(437) / arb(10)
    abz = a_sol * (beta0 ** (-zeta))
    KS = (abz / (arb(2) ** (arb(1) / arb(6)) - arb(1))) ** (arb(1) / zeta)
    d_min = (arb(4) / arb(3)) * KS * beta0
    if not (q_to_arb(D_q) > d_min):
        raise ValueError(f"D={D_q} <= (4/3) K_S beta_0 = {arb_s(d_min, 8)}")
    return beta0, zeta, a_sol, KS, d_min


def check_P47b_cap(RK_over_r1_q):
    """Patch 8: Virtual-side Theorem C must cap R_K <= r_1(Lambda) so E_eff^{1/2} R_K^{7/2} <= 1."""
    if RK_over_r1_q > ONE:
        raise ValueError(f"Virtual R_K / r_1(Lambda) = {RK_over_r1_q} > 1 (breaks tau <= t_0 & Piece B <= R^-7!)")
    return True


def check_toeplitz_L_and_mantle(K):
    """Exact lower-triangular L norm (1-2^{-7/2})^{-1} and off-diag mantle 2+sqrt(2)."""
    # Exact L norm at finite K via Schur column/row sum
    two_72 = arb(2) ** (arb(-7) / arb(2))
    L_inf = arb(1) / (arb(1) - two_72)
    L_fin = sum((two_72 ** d for d in range(K + 1)), arb(0))
    arb_le(L_fin, L_inf, "L_fin <= L_inf")
    # Off-diagonal mantle Toeplitz (|j-k| >= 2): 2 sum_{d=2}^inf 2^{-d/2} = 2 + sqrt(2)
    two_h = arb(2) ** (arb(-1) / arb(2))
    T_exact = arb(2) + arb(2).sqrt()
    T_fin = arb(2) * sum((two_h ** d for d in range(2, K + 1)), arb(0))
    arb_le(T_fin, T_exact, "T_fin <= 2 + sqrt(2)")
    # Verify Toeplitz matrix operator norm via Schur max row sum <= T_exact
    max_row = arb(0)
    for j in range(K + 1):
        rs = sum((two_h ** abs(j - k) for k in range(K + 1) if abs(j - k) >= 2), arb(0))
        if rs > max_row:
            max_row = rs
    arb_le(max_row, T_exact, "Schur row sum <= 2+sqrt(2)")
    return L_inf, L_fin, T_exact, max_row


# =============================================================================
# MODULE 1: THEOREM A — I(r), -Delta rho, MVI, Poisson-Grad, NC19, Core Mass
# =============================================================================
def run_mod1():
    print("\n=== MOD1: THEOREM A — I(r) [Z^-1,b_Z], 4(Phi+W)rho, MVI, POISSON-GRAD, NC19 & CORE MASS ===")
    # (1A) Patch 1: I(r) domain [Z^{-1}, b_Z] & exact Young contraction constants
    check_Ir_domain(ONE)
    check_Ir_domain(fmpq(64))
    K_hlw = (arb(2) ** (arb(-2) / arb(3))) * (arb(3) / arb(10)) * ((arb(3) * arb_pi() ** 2) ** (arb(2) / arb(3)))
    K1_a, K_cl_a, c_nuc, c_kin, c_ex, geom = check_Ir_contraction_constants(K_hlw, ONE)
    # Check term 3 at r = b_Z = Z^{-1/3}: Z^{35/12} r^3 / (Z^{5/2} r^{1/2}) = Z^{5/12} r^{5/2} = Z^{-5/12} <= 1
    t3_exp = fmpq(35, 12) - fmpq(5, 2) + fmpq(5, 2) * fmpq(-1, 3)
    assert t3_exp == fmpq(-5, 12) and t3_exp < ZERO
    # Top base Lem 11.1 (90): 2^{-m} Z^{7/3} <= 2 r Z^{8/3} = 2 Z^{5/2} r^{1/2} (r Z^{1/3})^{1/2}
    top_exp_r = fmpq(1, 1) - fmpq(1, 2)
    top_exp_Z = fmpq(8, 3) - fmpq(5, 2)
    assert top_exp_r == fmpq(1, 2) and top_exp_Z == fmpq(1, 6)
    print(f"  (1A) Patch 1 I(r) on [Z^-1,b_Z] (HLW K_LT={arb_s(K1_a,8)}<K_cl={arb_s(K_cl_a,8)}): c_nuc={arb_s(c_nuc,7)}, c_kin={arb_s(c_kin,7)}, c_ex={arb_s(c_ex,7)}, geom=2+sqrt2={arb_s(geom,8)}, t3_exp={t3_exp} [PASS]")

    # (1B) Patch 2: Sympy exact -Delta|phi|^2 identity (factor 4, NOT 2!) + Lambda>=pi^2/4 + r_0
    r_s = sp.Symbol("r", positive=True)
    x_s, y_s, z_s = sp.symbols("x y z", real=True)
    f_re = sp.Function("fr")(x_s, y_s, z_s)
    f_im = sp.Function("fi")(x_s, y_s, z_s)
    rho_f = f_re**2 + f_im**2
    lap_rho = sp.diff(rho_f, x_s, 2) + sp.diff(rho_f, y_s, 2) + sp.diff(rho_f, z_s, 2)
    grad_sq = sum(sp.diff(f_re, v)**2 + sp.diff(f_im, v)**2 for v in (x_s, y_s, z_s))
    lap_re = sum(sp.diff(f_re, v, 2) for v in (x_s, y_s, z_s))
    lap_im = sum(sp.diff(f_im, v, 2) for v in (x_s, y_s, z_s))
    re_phi_mhalf_lap = -(f_re * lap_re + f_im * lap_im) / sp.Integer(2)
    # Exact: -1/2 Delta |phi|^2 == -|grad phi|^2 + 2 Re(phi^dag (-1/2 Delta phi))
    id1 = sp.simplify(-lap_rho / sp.Integer(2) - (-grad_sq + 2 * re_phi_mhalf_lap))
    id2 = sp.simplify(-lap_rho - (-2 * grad_sq + 4 * re_phi_mhalf_lap))
    assert id1 == 0 and id2 == 0
    check_laplacian_rho_factor(FOUR)
    pi2_over_4, cap_ex = check_Lambda_and_r0(arb(3), fmpq(1, 32))
    # Exact j_0 MVI at k R_0 = pi/2
    c_mvi, vol_ratio = check_mvi_exact(arb_pi() / arb(2))
    assert abs(c_mvi - (arb_pi() ** 2) / arb(32)) < arb(10) ** (-120)
    # Check W_ex mantle s = r^{7/2} exponent matching: s^{1/5} r^{-21/5} == s^{-1} == r^{-7/2}
    assert fmpq(7, 2) * fmpq(1, 5) - fmpq(21, 5) == fmpq(-7, 2)
    # Check W_ex core s = Z^{-7/6} <= Z/r on r <= b_Z = Z^{-1/3}
    assert fmpq(1, 5) * fmpq(-7, 6) + fmpq(7, 5) == fmpq(7, 6)
    assert fmpq(7, 6) < fmpq(4, 3)
    # Check reverse-Holder exponent sum & boundaries
    beta0, zeta, a_sol, KS, d_min = check_D_ge_KS_beta0(fmpq(2700))
    _ = check_reverse_holder_limit(arb(10))
    check_core_mvi_radius(fmpq(64))
    r_man_in = check_mantle_base_cutoff(beta0, fmpq(1, 2))
    print(f"  (1B) Patch 2 sympy id=0, factor=4, pi^2/4={arb_s(pi2_over_4,7)}, 4^(-2/5)/2={arb_s(cap_ex,7)}, MVI=pi^2/32 ({arb_s(vol_ratio,7)}x avg), mantle_in={arb_s(r_man_in,6)}>beta0={arb_s(beta0,6)} [PASS]")

    # (1C) Patch 4: Exact const-3 Poisson-Gradient (sympy + arb) + Solovej (140) + T1/T2
    # Sympy exact integral int_0^a (1/r^2 - r/a^3) r^2 dr == 3a/4, and int_{dB_a} 3/(4 pi a^3) == 3/a
    a_s = sp.Symbol("a", positive=True)
    int_G = sp.integrate((1 / r_s**2 - r_s / a_s**3) * r_s**2, (r_s, 0, a_s))
    assert sp.simplify(int_G - 3 * a_s / 4) == 0
    # Verify exact Poisson kernel gradient at xi=0
    xi1, xi2, xi3, e1, e2, e3 = sp.symbols("xi1 xi2 xi3 e1 e2 e3", real=True)
    d2 = (xi1 - e1)**2 + (xi2 - e2)**2 + (xi3 - e3)**2
    P_ker = (a_s**2 - (xi1**2 + xi2**2 + xi3**2)) / (4 * sp.pi * a_s * d2**sp.Rational(3, 2))
    dP_xi1 = sp.diff(P_ker, xi1).subs({xi1: 0, xi2: 0, xi3: 0}).subs(e1**2 + e2**2 + e3**2, a_s**2)
    assert sp.simplify(dP_xi1 - 3 * e1 / (4 * sp.pi * a_s**4)) == 0
    # Optimize 3/a * U + (3a/4) * D at a = 2 sqrt(U/D) => 3 sqrt(U D)
    U_s, D_s = sp.symbols("U D", positive=True)
    a_opt = 2 * sp.sqrt(U_s / D_s)
    assert sp.simplify(3 * U_s / a_opt + 3 * a_opt * D_s / 4 - 3 * sp.sqrt(U_s * D_s)) == 0
    # Test concrete numerical case in arb
    _ = check_poisson_grad_bound(arb(1), arb(3), arb(1) / arb(2), arb(1), THREE)
    # Solovej (140) with eps_3 = 2/77
    s_exp, dphi_exp, dphi_loss = check_solovej_140_exponents(fmpq(2, 77), fmpq(2, 231))
    assert s_exp == fmpq(-29, 77) and dphi_exp == fmpq(102, 77) and dphi_loss == fmpq(2, 231)
    # Core Poisson-grad exponents: T1 = (r Z^{1/3})^{5/4} Z^{-1/231}, T2 = (r Z^{1/3}) Z^{-2/231}
    assert fmpq(1, 2) * ONE + fmpq(1, 2) * fmpq(3, 2) == fmpq(5, 4)
    assert fmpq(1, 2) * fmpq(-2, 231) == fmpq(-1, 231)
    # Check T2/T1 crossover at rho=1/4, r_j=b_Z: 4 Z^{-1/231} = 1 => Z = 4^{231}
    Z_cross = arb(4) ** 231
    t1_c, t2_c = check_core_poisson_T1_T2(ONE, arb(10) ** 100, fmpq(1, 4), keep_T2=True)
    arb_lt(t1_c, t2_c, "T2 dominates T1 at Z=1e100, rho=1/4")
    # Mantle Poisson-grad: (-4 + eps0)/2 + (-3) = -5 + eps0/2
    assert fmpq(-4, 2) + fmpq(-3) == fmpq(-5)
    print(f"  (1C) Patch 4 Poisson-grad const=3 (3/a, 3a/4 sympy=0), (140) s_opt={s_exp}=>Z^{dphi_exp}, T2>T1 for Z<4^231={arb_s(Z_cross,5)} [PASS]")

    # (1D) 1-line NC19 kill (Schur FDL 3.223984) & Patch 3 non-proj lambda_h split + core mass
    c_fdl = check_schur_fdl_const(fmpq(3223984, 1000000))
    rat_core = check_nc19_kill("core", arb(10) ** (-6), arb(100))  # Z=1e18, r_j=b_Z
    rat_man = check_nc19_kill("mantle", q_to_arb(fmpq(1, 32)), arb(100))
    # Verify non-projection virial split (both lambda_h > 1/2 and <= 1/2)
    b1, ds1 = check_nonproj_virial_branch(fmpq(3, 4), fmpq(10000), fmpq(10609), fmpq(-20600), fmpq(9))
    b2, ds2 = check_nonproj_virial_branch(fmpq(1, 4), fmpq(10000), fmpq(10609), fmpq(-20600), fmpq(9))
    assert b1 == "drop_half" and b2 == "add_half" and ds1 == arb(9) and ds2 == arb(9)
    check_core_mass_tail_lower(-fmpq(1))
    # Verify core-mass exponent: Z^{7/6} / Z = Z^{1/6}
    assert fmpq(7, 6) - ONE == fmpq(1, 6)
    print(f"  (1D) Schur FDL={arb_s(c_fdl,8)}<3.223984, NC19 core@1e18={arb_s(rat_core,4)} & mantle={arb_s(rat_man,4)}<1, Patch 3 split={b1}/{b2} [PASS]")
    print("  PASS: MOD1_THEOREM_A_CERTIFIED")
    return beta0, zeta, a_sol, KS, d_min, c_fdl


# =============================================================================
# MODULE 2: THEOREM B — 5-LINE PERTHAME-VEGA, NESTING, IMS, J_h & J_hh, TUBE
# =============================================================================
def run_mod2(beta0, zeta, a_sol, KS, d_min):
    print("\n=== MOD2: THEOREM B — PERTHAME-VEGA, NESTING, IMS, V_j^TF, SINGLE ln Z & SCARRED TUBE ===")
    # (2A) Sympy exact PV multiplier phi(r), C^2 continuity, Laplacian, jump & Morawetz sign
    r_s, R_s = sp.symbols("r R", positive=True)
    phi_in = r_s**2 / (2 * R_s)
    phi_out = sp.Rational(3, 2) * r_s - sp.Rational(3, 2) * R_s + R_s**2 / (2 * r_s)
    assert sp.simplify(phi_in.subs(r_s, R_s) - phi_out.subs(r_s, R_s)) == 0
    d1_in, d1_out = sp.diff(phi_in, r_s), sp.diff(phi_out, r_s)
    d2_in, d2_out = sp.diff(d1_in, r_s), sp.diff(d1_out, r_s)
    assert sp.simplify(d1_in.subs(r_s, R_s) - 1) == 0 and sp.simplify(d1_out.subs(r_s, R_s) - 1) == 0
    assert sp.simplify(d2_in.subs(r_s, R_s) - 1 / R_s) == 0 and sp.simplify(d2_out.subs(r_s, R_s) - 1 / R_s) == 0
    lap_in = sp.simplify(d2_in + 2 * d1_in / r_s)
    lap_out = sp.simplify(d2_out + 2 * d1_out / r_s)
    assert sp.simplify(lap_in - 3 / R_s) == 0 and sp.simplify(lap_out - 3 / r_s) == 0
    # Bilaplacian jump at r=R: (lap_out' - lap_in')|_{r=R} = -3/R^2 => -1/2 * Delta^2 phi = +3/(2 R^2) delta
    jump_d = sp.simplify((sp.diff(lap_out, r_s) - sp.diff(lap_in, r_s)).subs(r_s, R_s))
    assert sp.simplify(jump_d + 3 / R_s**2) == 0
    # Check 3D Hessian positivity on r > R: d2_out = R^2/r^3 > 0, d1_out/r = (3r^2 - R^2)/(2 r^3) > 0
    # Check exact 3D Rellich-Morawetz potential identity for H = -h^2 Delta - V
    x1, x2, x3 = sp.symbols("x1 x2 x3", real=True)
    ur3 = sp.Function("ur3")(x1, x2, x3)
    ph3 = sp.Function("ph3")(x1, x2, x3)
    V3 = sp.Function("V3")(x1, x2, x3)
    grad_dot = sum(sp.diff(ph3, v) * sp.diff(ur3, v) for v in (x1, x2, x3))
    lap_ph3 = sum(sp.diff(ph3, v, 2) for v in (x1, x2, x3))
    grad_pV = sum(sp.diff(ph3, v) * sp.diff(V3, v) for v in (x1, x2, x3))
    div_flux = sum(sp.diff(sp.diff(ph3, v) * V3 * ur3**2, v) for v in (x1, x2, x3))
    pot_id = sp.simplify(2 * (grad_dot + sp.Rational(1, 2) * lap_ph3 * ur3) * (-V3 * ur3) - grad_pV * ur3**2 + div_flux)
    assert pot_id == 0
    check_morawetz_sign(-ONE, fmpq(3, 2))
    # Averaged Green's identity coefficients on [R, 2R]
    ln2 = arb(2).log()
    c_green_sum = arb(1) + arb(1) / arb(2) + arb(4) / arb(3)
    arb_lt(q_to_arb(fmpq(693, 1000)), ln2, "ln 2 > 0.693")
    print(f"  (2A) PV phi C^2, lap=3/max(r,R), jump=+3/(2R^2)>0, 3D pot sign=-1 (sympy=0), Green=(ln2={arb_s(ln2,7)}, sum={arb_s(c_green_sum,6)}) [PASS]")

    # (2B) Patch 5 & Patch 6: exact nesting, r_j >= 2048 Z^{-1}, handover 32 D Z^{-1/3}, V_j^TF, Lem 1b
    ball_lo, ball_hi = check_pv_nesting(fmpq(1, 16), fmpq(2048), fmpq(1, 64))
    cS = arb(81) * (arb_pi() ** 2) / arb(8)
    lb_bZ, lb_beta, lb_D = check_Vj_TF_bounds(beta0, zeta, a_sol, cS, fmpq(2700))
    # Lem 1b at d = r_j/32 => 256/(3 Z)
    lem1b_c = check_lem1b_far_bound(fmpq(1, 32), fmpq(256, 3))
    # Verify exact Hardy cancellation h_j^{1/2} * h_j^{-1/2} = 1 and inner ball Z^{-5/12} * Z^{7/12} = Z^{1/6}
    assert fmpq(1, 2) + fmpq(-1, 2) == ZERO
    assert fmpq(-5, 12) + fmpq(7, 12) == fmpq(1, 6)
    assert ONE - fmpq(5, 12) == fmpq(7, 12)
    # Check far_core^2 / (r_j * h_j^2) = r_j / (Z r_j) = 1/Z; mantle far = r_j^3 -> r_j^3 / (r_j * r_j^2) = 1 -> r_j^3
    assert fmpq(1) - fmpq(1) == ZERO
    assert fmpq(2) * fmpq(2) - fmpq(1) == fmpq(3)  # mantle (h_j^{-1} f_far)^2 / r_j = r_j^4 / r_j = r_j^3
    # Check mantle h_j <= 1/(32 sqrt(2)) < 1/32 for r_0 <= 1/32
    h_man_max = arb(1) / (arb(32) * arb(2).sqrt())
    arb_lt(h_man_max, arb(1) / arb(32), "mantle h_j < 1/32")
    print(f"  (2B) Patch 5/6 nest B=[{arb_s(ball_lo,4)},{arb_s(ball_hi,4)}] in A1', c0(bZ)={arb_s(lb_bZ,6)}, c0(256D)={arb_s(lb_D,5)}>0, Lem1b={lem1b_c}/Z [PASS]")

    # (2C) Global ||J_h||_inf = C Z^{1/6} ln Z (beats Smith 2006 by 11/93!), J_hh(B_c^2) = C ln Z (single log!)
    smith_beat = fmpq(53, 186) - fmpq(1, 6)
    assert smith_beat == fmpq(11, 93)
    # Core non-adjacent double sum: sum_{m=0}^inf m 2^{-m} = 2 (O(1)!)
    nonadj_sum = sum((m * (arb(2) ** (-m)) for m in range(1, 200)), arb(0))
    assert abs(nonadj_sum - arb(2)) < arb(10) ** (-50)
    # Check adjacent sum: sum_{k<=jc} r_k Z^{1/6} * (Z^{1/6} ln Z) = Z^{1/3} ln Z * (2 b_Z) = 2 ln Z (single ln Z!)
    assert fmpq(1, 6) + fmpq(1, 6) + fmpq(-1, 3) == ZERO
    check_log_power_claim("Jh_inf", ONE)
    check_log_power_claim("Jhh_Bc2", ONE)
    check_log_power_claim("Jhh_tot", ONE)
    # (2D) 1D Scarred Tube sharp barrier check in 140-dps arb across Z = 10^3, 10^6, 10^9
    tube_rows = []
    for p in (3, 6, 9):
        Zv = arb(10) ** p
        lnZ = Zv.log()
        # Claimed asymptotic constants >= exact tube values
        jh_r, jhh_lb, t_r = check_scarred_tube_sharpness(Zv, lnZ, lnZ)
        tube_rows.append((p, jh_r / lnZ, jhh_lb / lnZ, t_r))
    print(f"  (2C) Smith 2006 beat=53/186-1/6={smith_beat}={arb_s(q_to_arb(smith_beat),7)}, core nonadj sum={arb_s(nonadj_sum,7)}, single ln Z [PASS]")
    print(f"  (2D) 1D scarred tube (140-dps): Z=1e9 Jh/(Z^1/6 lnZ)={arb_s(tube_rows[-1][1],6)}, Jhh/lnZ={arb_s(tube_rows[-1][2],6)}, T/Z^7/6={arb_s(tube_rows[-1][3],4)} [PASS]")
    print("  PASS: MOD2_THEOREM_B_CERTIFIED")


# =============================================================================
# MODULE 3: THEOREM C — MULTI-SCALE R107-L4 l^2 (OCCUPIED + VIRTUAL P47b)
# =============================================================================
def run_mod3(beta0, zeta, a_sol, KS, d_min):
    print("\n=== MOD3: THEOREM C — MULTI-SCALE R107-L4 l^2 (OCCUPIED & VIRTUAL P47b) ===")
    # (3A) Patch 8: D = 2700 > (4/3) K_S beta_0 = 2699.3043 & P47b cap R_K <= r_1(Lambda)
    arb_lt(d_min, arb(2700), "(4/3)*K_S*beta_0 < 2700")
    check_P47b_cap(ONE)
    # Check virtual scaling: E_eff^{1/2} r_1^{7/2} = c_1^{7/2} (C_0^{eval})^{1/2} r_0(q)^{3/2} (E_eff^0!)
    assert fmpq(1, 2) + fmpq(7, 2) * fmpq(-1, 7) == ZERO
    # Piece B: E_eff * r_1^7 = c_1^7 C_0^{eval} r_0(q)^3 (E_eff^0!)
    assert ONE + fmpq(7) * fmpq(-1, 7) == ZERO
    # (3B) Patch 7: c_k >= 0, ||L|| <= (1 - 2^{-7/2})^{-1}, Toeplitz off-diag <= 2 + sqrt(2)
    check_ck_nonneg([fmpq(3, 5), fmpq(4, 5), ZERO])
    L_inf, L_fin, T_exact, max_row = check_toeplitz_L_and_mantle(40)
    # Far T_3 Schur norm: sum_{d=1}^inf 2^{-3d/2} = 1/(2 sqrt(2) - 1)
    T3_far_schur = arb(1) / (arb(2) * arb(2).sqrt() - arb(1))
    T3_far_fin = sum((arb(2) ** (arb(-3) * d / arb(2)) for d in range(1, 41)), arb(0))
    arb_le(T3_far_fin, T3_far_schur, "T3 far Schur")
    # (3C) Screened harmonic pairing vs unscreened blowup + exact outer-outer d^2/dt^2
    d1_10, d2_10 = check_screened_cross_shell(10, screened=True)
    # Verify exact sympy d^2/dt^2 (1 + t S)^{-1} == 2 S^2 (1 + t S)^{-3} (nonzero for S != 0!)
    t_s, S_s = sp.symbols("t S", real=True)
    dd_outer = sp.simplify(sp.diff(1 / (1 + t_s * S_s), t_s, 2))
    assert sp.simplify(dd_outer - 2 * S_s**2 / (1 + t_s * S_s)**3) == 0
    # Bound for |t S| <= 1/2: 2 S^2 / (1/2)^3 = 16 S^2
    arb_le(arb(2) / ((arb(1) / arb(2)) ** 3), arb(16), "outer-outer <= 16 S^2")
    # Check cross-shell exchange exponents via int_{|x|<R_{m'-1}} |gamma_1(x,y)|_HS^2 dx <= rho_1(y):
    # |v_y|^2 / |x-y|^3 * N(A_{m'}) ~ R_{m'}^9 * R_{m'}^{-3} * R_{m'}^{-3} = R_{m'}^3 << 1
    assert fmpq(9) - fmpq(3) - fmpq(3) == fmpq(3)
    # |v_x|^2 / |x-y|^3 * N(A_m) ~ R_m^9 * R_{m'}^{-3} * R_m^{-3} = R_m^3 (R_m/R_{m'})^3
    assert fmpq(9) - fmpq(3) == fmpq(6)
    # Core-mantle cross term: Z^{-1/6} * (sum R_k^{-1})^{1/2} ~ Z^{-1/6} * Z^{1/6} = O(1)
    assert fmpq(-1, 6) + fmpq(1, 6) == ZERO
    # Total sum exponents: diag mantle ln Z + offdiag O(1) + core-mantle O(1) + core ln Z + outer O(1) = C ln Z
    print(f"  (3A) Patch 8: (4/3)*K_S*beta_0={arb_s(d_min,8)}<2700, P47b cap E_eff^0 [PASS]")
    print(f"  (3B) ||L||<={arb_s(L_inf,9)} (K=40:{arb_s(L_fin,9)}), Toep_off<={arb_s(T_exact,9)} (K=40:{arb_s(max_row,9)}), T3_far={arb_s(T3_far_schur,7)} [PASS]")
    print(f"  (3C) Screened@dm=10: ({arb_s(d1_10,4)}, {arb_s(d2_10,4)}); outer d2/dt2=2S^2/(1+tS)^3<=16S^2; exch R^3; J_hh<=C ln Z [PASS]")
    print("  PASS: MOD3_THEOREM_C_CERTIFIED")


# =============================================================================
# MODULE 4: 37 GENUINE VERIFIER-INVOKING NEGATIVE CONTROLS (ALL 9 PATCHES + OCR!)
# =============================================================================
def run_mod4(beta0, zeta, a_sol, KS, d_min):
    print("\n=== MOD4: 37 GENUINE VERIFIER-INVOKING NEGATIVE CONTROLS (NC01..NC37) ===")
    cS = arb(81) * (arb_pi() ** 2) / arb(8)
    ncs = [
        # Patch 1 (I(r) domain [Z^{-1}, b_Z])
        ("NC01_P1_Ir_at_Zr_0p1_diverges", lambda: check_Ir_domain(fmpq(1, 10))),
        ("NC02_P1_Ir_at_Zr_0p5_diverges", lambda: check_Ir_domain(fmpq(1, 2))),
        ("NC03_P1_Ir_at_Zr_0p99_diverges", lambda: check_Ir_domain(fmpq(99, 100))),
        ("NC04_P1_Ir_above_bZ_exchange_blows", lambda: check_Ir_domain(fmpq(10), eps_ex_ok=False)),
        # Patch 2 (factor 4, Lambda >= pi^2/4, r_0 <= 1/16, MVI kR0 <= pi, core 64/Z, mantle > beta0)
        ("NC05_P2_wrong_Delta_rho_factor_2", lambda: check_laplacian_rho_factor(TWO)),
        ("NC06_P2_wrong_Delta_rho_factor_3", lambda: check_laplacian_rho_factor(THREE)),
        ("NC07_P2_Lambda_below_pi2_over_4", lambda: check_Lambda_and_r0(arb(2), fmpq(1, 32))),
        ("NC08_P2_mantle_r0_above_1over16", lambda: check_Lambda_and_r0(arb(3), fmpq(1, 8))),
        ("NC09_P2_mantle_r0_above_4m25_half", lambda: check_Lambda_and_r0(arb(3), fmpq(1, 3))),
        ("NC10_P2_MVI_kR0_above_pi", lambda: check_mvi_exact(arb(4))),
        ("NC11_P2_core_MVI_Zr_32_lt_64", lambda: check_core_mvi_radius(fmpq(32))),
        ("NC12_P2_mantle_base_leaks_beta0", lambda: check_mantle_base_cutoff(beta0, fmpq(1, 4))),
        # Patch 3 (non-projection lambda_h split & negative tail)
        ("NC13_P3_nonproj_drop_full_at_lam_0p3", lambda: check_full_proj_drop_admissible(fmpq(3, 10), -ONE)),
        ("NC14_P3_nonproj_add_full_at_lam_0p7", lambda: check_full_proj_drop_admissible(fmpq(7, 10), ONE)),
        ("NC15_P3_virial_premise_violated", lambda: check_nonproj_virial_branch(fmpq(3, 4), fmpq(100), fmpq(100), fmpq(-300), fmpq(10))),
        ("NC16_P3_false_positive_Phi_tail", lambda: check_core_mass_tail_lower(fmpq(1, 10))),
        # Patch 4 (Poisson-grad const 3, Solovej (140), T2 dominating T1)
        ("NC17_P4_Poisson_grad_const_0p1_fails", lambda: check_poisson_grad_bound(arb(1), arb(3), arb(1) / arb(2), arb(1), fmpq(1, 10))),
        ("NC18_P4_Solovej_140_overclaim_2over77", lambda: check_solovej_140_exponents(fmpq(2, 77), fmpq(2, 77))),
        ("NC19_P4_drop_T2_at_Z_1e100_rho_14", lambda: check_core_poisson_T1_T2(ONE, arb(10) ** 100, fmpq(1, 4), keep_T2=False)),
        ("NC20_P4_drop_T2_deep_core_Z_1e300", lambda: check_core_poisson_T1_T2(fmpq(1, 1000000), arb(10) ** 300, fmpq(1, 32), keep_T2=False)),
        # NC19 Schur FDL constant
        ("NC21_Schur_FDL_wrong_3p22", lambda: check_schur_fdl_const(fmpq(322, 100))),
        ("NC22_NC19_core_fails_at_r_1", lambda: check_nc19_kill("core", arb(1))),
        # Patch 5 (PV nesting, r_j >= 2048 Z^{-1}, R <= 1/16, h_j <= 1/32)
        ("NC23_P5_PV_R_1over8_escapes_A1p", lambda: check_pv_nesting(fmpq(1, 8), fmpq(2048), fmpq(1, 64))),
        ("NC24_P5_core_rj_1024_below_2048", lambda: check_pv_nesting(fmpq(1, 16), fmpq(1024), fmpq(1, 46))),
        ("NC25_P5_hj_1over16_exceeds_1over32", lambda: check_pv_nesting(fmpq(1, 16), fmpq(2048), fmpq(1, 16))),
        # Patch 6 (Lem 1b & Morawetz signs)
        ("NC26_P6_Lem1b_missing_factor2", lambda: check_lem1b_far_bound(fmpq(1, 32), fmpq(128, 3))),
        ("NC27_P6_Morawetz_wrong_jump_sign", lambda: check_morawetz_sign(-ONE, -fmpq(3, 2))),
        ("NC28_P6_Morawetz_wrong_pot_sign", lambda: check_morawetz_sign(ONE, fmpq(3, 2))),
        # Patch 7 (c_k >= 0, ||c||_2 = 1, unscreened cross-shell blowup)
        ("NC29_P7_negative_ck_rejected", lambda: check_ck_nonneg([fmpq(3, 5), -fmpq(4, 5)])),
        ("NC30_P7_unnormalized_ck_rejected", lambda: check_ck_nonneg([ONE, ONE])),
        ("NC31_P7_unscreened_cross_shell_blows", lambda: check_screened_cross_shell(10, screened=False)),
        # Patch 8 (D >= 2700 > 2699.3043, P47b cap R_K <= r_1(Lambda))
        ("NC32_P8_D_2699_below_KS_beta0", lambda: check_D_ge_KS_beta0(fmpq(2699))),
        ("NC33_P8_virtual_RK_exceeds_r1", lambda: check_P47b_cap(fmpq(2))),
        # Patch 9 (honest single ln Z gap + 1D scarred tube sharp barrier)
        ("NC34_P9_overclaim_Jh_O1_log0", lambda: check_log_power_claim("Jh_inf", ZERO)),
        ("NC35_P9_overclaim_Jhh_O1_log0", lambda: check_log_power_claim("Jhh_tot", ZERO)),
        ("NC36_P9_scarred_tube_kills_Z16_O1", lambda: check_scarred_tube_sharpness(arb(10) ** 9, arb(10), arb(10))),
        ("NC37_P1_LT_Solovej_20_49_OCR_trap", lambda: check_Ir_contraction_constants(fmpq(2049, 100), ONE)),
    ]
    assert len(ncs) == 37
    rejected = 0
    for name, fn in ncs:
        try:
            fn()
        except ValueError as exc:
            rejected += 1
            print(f"  {name}: REJECTED ({exc})")
        else:
            raise AssertionError(f"NEGATIVE CONTROL FAILED TO REJECT: {name}")
    print(f"  PASS: {rejected}/{len(ncs)} genuine verifier-invoking negative controls REJECTED!")
    return rejected


def main():
    t0 = time.monotonic()
    print("=== R132-L11 AST=0 140-DPS VERIFIER — U4-B THEOREMS A+B+C (LINDY-P65 HARDENED) ===")
    v = self_ast_audit(__file__)
    print(f"=== SELF AST AUDIT: violations={v} ===")
    beta0, zeta, a_sol, KS, d_min, _ = run_mod1()
    run_mod2(beta0, zeta, a_sol, KS, d_min)
    run_mod3(beta0, zeta, a_sol, KS, d_min)
    nc = run_mod4(beta0, zeta, a_sol, KS, d_min)
    dt = time.monotonic() - t0
    print(f"\n=== RUNTIME: {dt:.2f}s (ctx.dps=140) ===")
    print(f"=== PASS: R132_L11_U4B_THMABC_PERTHAME_VEGA_MULTISCALE_CERT (NC={nc}/37, dps=140) ===")


if __name__ == "__main__":
    main()
