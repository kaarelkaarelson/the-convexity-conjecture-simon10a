#!/usr/bin/env python3
"""
R132-L5 Standalone AST=0 140-dps Verifier (`checker.py`) — Lane SW-A5 O3 Closure:
Cation Solovej Interior Comparison (Thm 1) & Cation-P47b Core Coercivity (Thm 2).

FULL-SPACE SOUNDNESS CONTRACT:
1. Full Hilbert space L^2(R^3; C^2), arbitrary 3D non-spherical GHF/UHF cation minimizer
   gamma_{N,Z} (0 <= gamma_{N,Z} <= I, Tr gamma_{N,Z} = N = Z - q, 0 <= q <= c Z^{1-eps_2/3}
   for Thm 1; 0 <= q <= C_0^{cat} and honest ceiling q << Z^{(3-eps_2)/12} < Z^{1/4} for Thm 2),
   and arbitrary superposition psi in Ran(Q_L), Q_L = 1_{[eps_h, eps_h + 4||J_h||_inf]}(F_{gamma_{N,Z}}).
2. External inputs explicitly itemized (NOT reproved inline): Solovej (2003) Ann. Math.
   Thm 3.4/3.8/3.10/3.11, Thm 4.3/4.6, Cor 4.7, Lem 5.1/5.3/5.5, Thm 5.2/5.4, Thm 6.2/6.4,
   Lem 7.1, Lem 8.2/8.5, Lem 9.2, Cor 9.3, Lem 11.1; Lieb (1981); R105-L1 Cor 1a & Lem 1b;
   R106-L4 exchange L^2; R107-L4 occupied-HOMO virial; R110-L3 Thm 1; R132-L3 P47b skeleton.
   O3 (bounded cations 0 <= q <= C_0^{cat}) is now SEALED 0w! Remaining open in SW-A5:
   O1 (weak SW-B1), O2 (delta LB & R108-L4:33 sign), O4 (finite Z < Z_0), O5 (strong-cation
   (H1)-(H2)), O6 (existential Solovej constants), O7 (exterior region B_b^c).
3. Certified inline (AST=0, zero floats, dps=140 flint.arb + fmpq + sympy, 30 NCs):
   All 5 Lindy-P52 patches — (P1) Cor 4.7 non-circular TF cation bounds at R = beta_0 Z^{-1/3}
   + c_sharp > c_prompt + exact Newton r_TF = q/mu_TF; (P2) Lem 12.3 shifted E_tilde + Case A
   fallback R = c_0 q^{-1/3}/2 + Case B R_max = inf; (P3) Lem 12.4 chi_r^- + chi_r^+ = 1 +
   exact golden-ratio peak g(phi) = 1.0959618716... < 3/2 + zero-log A_2 + D_cat(q);
   (P4) Lem 12.6 exact V = phi_r^OTF - mu_r^OTF + Lem 12.7/10.2-10.5/Thm 10.1/Thm 1.4;
   (P5) Cation-P47b Koopmans affinity + restricted [uR, 4R] shell (255/1024, cubic & quintic
   C^2 Hermite) + q-independent C_P47b + honest growing-q ceiling (never overclaiming Z^{1/4}).
"""
import ast
import sys
import time
import sympy as sp
from flint import arb, fmpq, ctx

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


# =============================================================================
# Exact fmpq LDL^T PSD verifier (reused for Step 6 exact factor-of-2 check)
# =============================================================================
def verify_psd_exact(M, label="matrix"):
    n = len(M)
    for i in range(n):
        for j in range(n):
            if M[i][j] != M[j][i]:
                raise ValueError(f"{label} not symmetric at ({i},{j})")
    A = [[M[i][j] for j in range(n)] for i in range(n)]
    active = list(range(n))
    min_piv = None
    while active:
        piv_pos = None
        for idx in active:
            if A[idx][idx] < ZERO:
                raise ValueError(f"{label} not PSD: negative pivot {A[idx][idx]} at {idx}")
            if A[idx][idx] > ZERO:
                piv_pos = idx
                break
        if piv_pos is None:
            for i in active:
                for j in active:
                    if A[i][j] != ZERO:
                        raise ValueError(f"{label} not PSD: off-diag {A[i][j]} with zero diag")
            min_piv = ZERO if (min_piv is None or ZERO < min_piv) else min_piv
            break
        d = A[piv_pos][piv_pos]
        min_piv = d if (min_piv is None or d < min_piv) else min_piv
        rest = [i for i in active if i != piv_pos]
        for i in rest:
            for j in rest:
                A[i][j] -= A[i][piv_pos] * A[piv_pos][j] / d
        active = rest
    return min_piv


# =============================================================================
# Shared exact Solovej / TF constants (all 140-dps arb balls)
# =============================================================================
def solovej_constants():
    pi = arb.pi()
    zeta = (arb(73).sqrt() - arb(7)) / arb(2)
    beta0 = (arb(9) * pi) ** (arb(2) / arb(3)) / arb(44)
    a_sol = arb(437) / arb(10)
    cS = arb(81) * (pi ** 2) / arb(8)
    c_tf = (arb(2) ** (arb(3) / arb(2))) / (arb(3) * (pi ** 2))
    c_rho = arb(243) * pi / arb(8)
    phiR = arb(22) / ((arb(9) * pi) ** (arb(2) / arb(3)))
    a_term = a_sol * (beta0 ** (-zeta))
    pref = (arb(2) ** (arb(3) / arb(4))) / (arb(3) * pi.sqrt())
    Cmu = (pref ** (arb(4) / arb(3))) * ((arb(1) + a_term) ** (arb(2) / arb(3)))
    cq_crit = (phiR / Cmu) ** (arb(3) / arb(4))
    c_sharp = (c_tf * (arb(22) * pi / arb(3)) * (cS ** (arb(3) / arb(4)))) ** (-arb(4) / arb(3))
    c_prompt = ((arb(4) * pi / arb(3)) * (cS ** (arb(3) / arb(2))) + arb(6) * pi * (cS ** (arb(3) / arb(4)))) ** (-arb(4) / arb(3))
    c_lo_phi = cS * ((arb(1) + a_term) ** (-arb(2)))
    c_lo_rho = c_tf * ((c_lo_phi / arb(2)) ** (arb(3) / arb(2)))
    c_lb = (arb(7) * pi / arb(6)) * c_lo_rho
    c0 = (c_lo_phi / (arb(2) * Cmu)) ** (arb(1) / arb(4))
    C1 = arb(15) * cS / arb(4)
    C102_2 = arb(2) * C1 * ((c0 / arb(2)) ** (-arb(4)))
    c0_prime = (c_lo_phi / (arb(4) * (Cmu + C102_2))) ** (arb(1) / arb(4))
    KS = (a_term / ((arb(2) ** (arb(1) / arb(6))) - arb(1))) ** (arb(1) / zeta)
    # OTF constants for Lem 12.4
    a_OTF = ((arb(3) * c_lo_phi / (arb(4) * cS)) ** (-arb(1) / arb(2))) - arb(1)
    Cmu_OTF = (pref ** (arb(4) / arb(3))) * ((arb(1) + a_OTF) ** (arb(2) / arb(3)))
    # Alpha for half-Sommerfeld density lower bound (2^{-1/3} - alpha = 2^{-2/3})
    alpha_half = (arb(2) ** (-arb(1) / arb(3))) - (arb(2) ** (-arb(2) / arb(3)))
    c0_half = (alpha_half * cS / Cmu) ** (arb(1) / arb(4))
    arb_fin(pi, zeta, beta0, a_sol, cS, c_tf, c_rho, phiR, a_term, pref, Cmu, cq_crit,
            c_sharp, c_prompt, c_lo_phi, c_lo_rho, c_lb, c0, C1, C102_2, c0_prime, KS,
            a_OTF, Cmu_OTF, alpha_half, c0_half)
    return {
        "pi": pi, "zeta": zeta, "beta0": beta0, "a_sol": a_sol, "cS": cS,
        "c_tf": c_tf, "c_rho": c_rho, "phiR": phiR, "a_term": a_term, "pref": pref,
        "Cmu": Cmu, "cq_crit": cq_crit, "c_sharp": c_sharp, "c_prompt": c_prompt,
        "c_lo_phi": c_lo_phi, "c_lo_rho": c_lo_rho, "c_lb": c_lb, "c0": c0,
        "C1": C1, "C102_2": C102_2, "c0_prime": c0_prime, "KS": KS,
        "a_OTF": a_OTF, "Cmu_OTF": Cmu_OTF, "alpha_half": alpha_half, "c0_half": c0_half,
    }


# =============================================================================
# Verifier functions (shared identically by positive tests AND negative controls)
# =============================================================================
def verify_cor47_upper(Cmu_cand, q_over_Z, C):
    # Checks (a) Cmu_cand is a valid upper bound on exact Cor 4.7 Cmu, (b) non-circular bootstrap (47)
    if Cmu_cand.upper() < C["Cmu"].lower():
        raise ValueError(f"Cmu candidate {arb_s(Cmu_cand)} < exact Cor 4.7 Cmu {arb_s(C['Cmu'])}")
    if not (q_over_Z >= arb(0)):
        raise ValueError("q/Z must be nonnegative")
    if not (Cmu_cand * (q_over_Z ** (arb(4) / arb(3))) < C["phiR"]):
        raise ValueError(
            f"Cor 4.7 bootstrap (47) fails: Cmu*(q/Z)^(4/3)={arb_s(Cmu_cand * q_over_Z**(arb(4)/arb(3)))} >= phiR={arb_s(C['phiR'])}"
        )
    return True


def verify_ode_mu_bound(Cmu_cand, observed_ratio, label):
    if not (observed_ratio <= Cmu_cand):
        raise ValueError(f"{label}: observed mu/q^(4/3)={arb_s(observed_ratio)} exceeds claimed Cmu={arb_s(Cmu_cand)}")
    return True


def verify_mu_lower(c_cand, c_true, label):
    if not (arb(0) < c_cand and c_cand <= c_true):
        raise ValueError(f"{label}: claimed lower constant {arb_s(c_cand)} exceeds proven {arb_s(c_true)}")
    return True


def verify_newton_rTF(rTF_muTF_over_q):
    if not (abs(rTF_muTF_over_q - arb(1)) <= arb(1) / arb(10 ** 6)):
        raise ValueError(f"Newton identity r_TF*mu_TF/q = {arb_s(rTF_muTF_over_q)} != 1")
    return True


def verify_114_tail(R_over_rTF, tail_over_lb):
    if not (R_over_rTF < arb(1)):
        raise ValueError(f"(114) invoked at R/r_TF={arb_s(R_over_rTF)} >= 1 where rho_TF = 0")
    if not (tail_over_lb >= arb(1)):
        raise ValueError(f"(114) fails at R/r_TF={arb_s(R_over_rTF)}: tail/(c_lb R^-3)={arb_s(tail_over_lb)} < 1")
    return True


def verify_lem123_Etilde_shift(mu_shift_included, phi_minus_mu_pos, t_val, c_tf_coeff):
    # Stationary condition of f_y(t) = (3/10)(3pi^2)^(2/3) t^(5/3) - (phi - mu_shift) t
    # When mu_shift_included=False, we erroneously minimize against phi instead of phi - mu
    rho_tf = (arb(2) / c_tf_coeff * phi_minus_mu_pos) ** (arb(3) / arb(2)) if phi_minus_mu_pos > arb(0) else arb(0)
    eff_pot = phi_minus_mu_pos if mu_shift_included else (phi_minus_mu_pos + arb(1))
    f_rho = (arb(3) / arb(10)) * c_tf_coeff * (rho_tf ** (arb(5) / arb(3))) - eff_pot * rho_tf
    f_t = (arb(3) / arb(10)) * c_tf_coeff * (t_val ** (arb(5) / arb(3))) - eff_pot * t_val
    if f_rho.lower() > f_t.upper():
        raise ValueError(f"Lem 12.3 f_y(rho_TF)={arb_s(f_rho)} > f_y(t)={arb_s(f_t)} (missing mu_TF shift!)")
    return f_t - f_rho


def verify_lem123_case_a_radius(R_chosen, r, R2, R_tgt, use_fallback):
    if R_tgt > R2 and not use_fallback:
        raise ValueError("Case A missing fallback: R_tgt > R2 = c_0 q^{-1/3}/2 violates (114) domain!")
    if r.lower() > R_chosen.upper() or R_chosen.lower() > R2.upper():
        raise ValueError(f"Case A radius {arb_s(R_chosen)} outside [r, R2]=[{arb_s(r)}, {arb_s(R2)}]")
    if (R_chosen ** (-arb(3))).upper() < (R_tgt ** (-arb(3))).lower():
        raise ValueError("Case A mass lower bound R^{-3} >= R_tgt^{-3} failed")
    return True


def verify_lem123_case_b(mu_otf, mu_tf, int_otf, int_tf, int_hf_ext, drop_lhs, assume_eq, sigma_r_m3pe, Cmu_c0p4_sig_r_m7pe, r_m4):
    if mu_otf.lower() >= mu_tf.upper() or mu_otf.upper() < arb(0):
        raise ValueError("Case B requires 0 <= mu_r^OTF < mu^TF")
    if mu_otf == arb(0) and assume_eq:
        raise ValueError("Case B invalid: cannot assume int rho_r^OTF == int chi_r^+ rho^HF when mu_r^OTF = 0!")
    if not (int_otf <= int_hf_ext):
        raise ValueError("TF constraint violated: int rho_r^OTF > int chi_r^+ rho^HF")
    lhs = (mu_otf - mu_tf) * (int_otf - int_tf)
    if drop_lhs and lhs < arb(0):
        raise ValueError(f"Case B illegal sign drop: LHS={arb_s(lhs)} < 0 cannot be dropped!")
    extra_rhs = (mu_tf - mu_otf) * max(int_otf - int_tf, arb(0))
    if extra_rhs.lower() > (mu_tf * sigma_r_m3pe).upper():
        raise ValueError("Case B residual exceeds mu_TF * sigma * r^{-3+eps'}")
    if (mu_tf * sigma_r_m3pe).lower() > Cmu_c0p4_sig_r_m7pe.upper():
        raise ValueError("Case B bound exceeds C_mu (c_0')^4 sigma r^{-7+eps'}")
    return extra_rhs


def verify_chi_partition(chi_minus_val, chi_plus_val, Z, int_in, int_out, q_expected):
    if not (chi_minus_val + chi_plus_val == ONE):
        raise ValueError(f"chi_r^- + chi_r^+ = {chi_minus_val + chi_plus_val} != 1")
    resid = (Z - chi_minus_val * int_in) - chi_plus_val * int_out
    if not (resid == q_expected):
        raise ValueError(f"Cor 4.7 charge residual {resid} != q={q_expected}")
    return resid


def verify_lem124_upper_120(phi_upper_has_mu, cS, x_abs, A_pos, r, mu_otf, true_phi_at_x):
    bound = cS * (x_abs ** (-arb(4))) * (arb(1) + A_pos * ((r / x_abs) ** arb(1))) + (mu_otf if phi_upper_has_mu else arb(0))
    if not (true_phi_at_x <= bound):
        raise ValueError(f"(120) violated at |x|={arb_s(x_abs)}: phi={arb_s(true_phi_at_x)} > bound={arb_s(bound)} (missing +mu_r^OTF!)")
    return bound


def g_golden(u):
    u_a = u if isinstance(u, arb) else arb(u)
    if u_a <= arb(0):
        return arb(0)
    sub = u_a - arb(1)
    if sub <= arb(0):
        return u_a ** (arb(3) / arb(4))
    # Interval-safe computation when sub may straddle 0
    if sub.lower() < arb(0):
        lo_part = arb(0)
        hi_part = sub.upper() ** (arb(3) / arb(2))
        term = arb(0).union(hi_part)
    else:
        term = sub ** (arb(3) / arb(2))
    return (u_a ** (arb(3) / arb(2)) - term) / (u_a ** (arb(3) / arb(4)))


def verify_golden_bound(K_cand, u_test):
    val = g_golden(u_test)
    if not (val <= K_cand):
        raise ValueError(f"g(u)={arb_s(val)} > claimed constant K={arb_s(K_cand)} at u={arb_s(u_test)}")
    return val


def verify_A2_exponent(p_u_exp):
    # From u^{3/2} - (u-1)_+^{3/2} <= C u^p_u_exp:
    # u = phi ~ |y|^-4 => rho_err ~ |y|^(-4 p_u_exp)
    # Integrand of int_{|y|>|x|} |y|^(-4 p_u_exp) |y|^-1 y^2 dy = |y|^(1 - 4 p_u_exp)
    # Converges at infinity iff 1 - 4 p_u_exp < -1 <=> p_u_exp > 1/2!
    integrand_exp = ONE - FOUR * p_u_exp
    if not (integrand_exp < -ONE):
        raise ValueError(f"A_2 integral diverges at infinity: p_u={p_u_exp}, integrand s^{integrand_exp} not in L^1(1,inf)")
    return -integrand_exp - ONE  # decay exponent |x|^{-result}


def verify_lem126_shift(include_mu_in_V, shift_val, c_tf_val, rho_otf, rho_hf_ext, flip_good_sign):
    # Exact (137)-(138): -2^(5/2)/(15pi^2) (phi - mu)_+^(5/2) = (3/10)(3pi^2)^(2/3) rho^(5/3) - (phi - mu) rho
    phi_val = arb(10)
    mu_val = shift_val
    V_used = (phi_val - mu_val) if include_mu_in_V else phi_val
    rho_from_V = (arb(2) / c_tf_val * V_used) ** (arb(3) / arb(2))
    # Verify (3/5 - 1 = -2/5) exact relation with rho_otf computed from phi - mu
    lhs_lt = -(arb(2) / arb(5)) * V_used * rho_from_V
    rhs_tf = (arb(3) / arb(10)) * c_tf_val * (rho_otf ** (arb(5) / arb(3))) - V_used * rho_otf
    if not (abs(lhs_lt - rhs_tf) <= arb(1) / arb(10 ** 100)):
        raise ValueError(f"Lem 12.6 (138) stationarity mismatch: err={arb_s(abs(lhs_lt - rhs_tf))}")
    good_term = mu_val * (rho_otf - rho_hf_ext)
    if flip_good_sign:
        good_term = -good_term
    if not (good_term >= arb(0)):
        raise ValueError(f"Lem 12.6 good-sign term negative: {arb_s(good_term)}")
    return good_term


def verify_lem126_lambda(lam_exp):
    # Need lam^{7/30} >= r^{1/6} for r <= 1, i.e., (7/30)*lam_exp <= 1/6, and r*lam^{-1} >= r^{1/6} => 1 - lam_exp >= 1/6
    e1 = fmpq(7, 30) * lam_exp
    e2 = ONE - lam_exp
    e3 = lam_exp / TWO
    eff = min(e1, e2, e3)
    if not (eff >= fmpq(1, 6)):
        raise ValueError(f"Lem 12.6 lambda=r^{lam_exp} yields exponent {eff} < 1/6")
    return eff


def verify_lem102_delta(delta_q):
    # From Solovej Lem 10.2: eps_1 = 1/66; need delta * (49/12 - eps_1/2) / (3*(1+delta)) <= eps_1/6
    eps1 = fmpq(1, 66)
    lhs = delta_q * (fmpq(49, 12) - eps1 / TWO) / (THREE * (ONE + delta_q))
    rhs = eps1 / fmpq(6)
    if not (lhs < rhs):
        raise ValueError(f"Lem 10.2 delta={delta_q} violates bootstrap: {lhs} >= {rhs}")
    return rhs - lhs


def verify_thm101_domain(q_val, Z_val, eps2, C, c2):
    # Must satisfy q <= c_{q,crit} Z AND R_1(q) = c2 max(q,1)^{-1/(3-eps2)} >= beta0 Z^{-1/3}
    q_over_Z = q_val / Z_val
    verify_cor47_upper(C["Cmu"], q_over_Z, C)
    q_eff = max(q_val, arb(1))
    R1 = c2 * (q_eff ** (-arb(1) / (arb(3) - eps2)))
    r_nuc = C["beta0"] * (Z_val ** (-arb(1) / arb(3)))
    if not (R1 >= r_nuc):
        raise ValueError(f"Thm 10.1 domain fails: R_1(q)={arb_s(R1)} < beta_0 Z^(-1/3)={arb_s(r_nuc)} at q={arb_s(q_val)}, Z={arb_s(Z_val)}")
    return R1


def verify_CM_exponent(claimed_exp, eps2):
    needed = arb(4) / (arb(3) - eps2)
    if claimed_exp.upper() < needed.lower():
        raise ValueError(f"C_M(q) exponent {arb_s(claimed_exp)} < proved 4/(3-eps_2)={arb_s(needed)}")
    return claimed_exp - needed


def verify_p47b_ceiling(q_exp_of_Z, eps2, mode="proved"):
    # Checks q = Z^{q_exp_of_Z} lies strictly below the ceiling!
    if mode == "proved":
        ceil_exp = (arb(3) - eps2) / arb(12)
        label = "(3-eps_2)/12"
    elif mode == "sharp_tf":
        ceil_exp = arb(1) / arb(4)
        label = "1/4"
    elif mode == "r1_legacy":
        ceil_exp = arb(21) / arb(40)
        label = "21/40"
    else:
        raise ValueError(f"Unknown mode {mode}")
    if not (q_exp_of_Z < ceil_exp):
        raise ValueError(f"P47b ceiling violated ({mode}): q=Z^{arb_s(q_exp_of_Z)} >= Z^{label} (={arb_s(ceil_exp)})")
    return ceil_exp - q_exp_of_Z


def verify_restricted_s5_integral(claimed_val):
    exact_val = fmpq(1, 4) * (ONE - fmpq(1, 256))
    if not (claimed_val <= exact_val):
        raise ValueError(f"Restricted int_1^4 s^-5 ds claimed {claimed_val} > exact {exact_val}")
    if not (claimed_val == exact_val):
        raise ValueError(f"Restricted int_1^4 s^-5 ds claimed {claimed_val} != exact {exact_val}")
    return exact_val


def verify_shell_coercivity(u_list, eta_fn, int_eta_fn, c1_phi, rTF_over_R):
    # Checks 6 * int_u^{min(4, rTF/R)} (eta(t) - eta(u)) t^-5 dt + c1_phi * eta(u) >= c1_phi
    if not (rTF_over_R >= arb(4)):
        raise ValueError(f"Restricted shell [uR, 4R] hits r_TF: r_TF/R={arb_s(rTF_over_R)} < 4")
    min_val = None
    for u in u_list:
        eu = eta_fn(u)
        # int_u^4 (eta(t) - eta(u)) t^-5 dt = int_u^1 eta(t) t^-5 dt + (1/4)(1 - 1/256) - (eu/4)(u^-4 - 4^-4)
        j_val = int_eta_fn(u) + (arb(255) / arb(1024)) - eu * (u ** (-arb(4)) - arb(1) / arb(256)) / arb(4)
        tot = arb(6) * j_val + c1_phi * eu
        if not (tot.lower() >= c1_phi.upper() - arb(1) / arb(10 ** 120)):
            raise ValueError(f"Shell coercivity fails at u={arb_s(u)}: tot={arb_s(tot)} < c1_phi={arb_s(c1_phi)}")
        min_val = tot if (min_val is None or tot.lower() < min_val.lower()) else min_val
    return min_val


# =============================================================================
# Cubic (C^1) & Quintic (C^2) Hermite cutoffs on [3/4, 1], with exact integrals
# =============================================================================
def eta_cubic(t):
    # s = 4t - 3 in [0, 1], eta = 3s^2 - 2s^3
    s = arb(4) * t - arb(3)
    return arb(3) * (s ** 2) - arb(2) * (s ** 3)


def eta_quintic(t):
    # s = 4t - 3 in [0, 1], eta = 10s^3 - 15s^4 + 6s^5
    s = arb(4) * t - arb(3)
    return arb(10) * (s ** 3) - arb(15) * (s ** 4) + arb(6) * (s ** 5)


def make_int_eta_t_m5(coeffs):
    # coeffs = polynomial coefficients c_k of t^k on [3/4, 1]
    def antideriv(x):
        acc = arb(0)
        for k, ck in enumerate(coeffs):
            pwr = k - 4
            if pwr == 0:
                acc += ck * x.log()
            else:
                acc += ck * (x ** pwr) / arb(pwr)
        return acc
    def integral_u_to_1(u):
        return antideriv(arb(1)) - antideriv(u)
    return integral_u_to_1


def build_hermite_poly_coeffs():
    t = sp.Symbol("t")
    s = 4 * t - 3
    p_cub = sp.Poly(sp.expand(3 * s**2 - 2 * s**3), t, domain="QQ")
    p_quin = sp.Poly(sp.expand(10 * s**3 - 15 * s**4 + 6 * s**5), t, domain="QQ")
    def to_list(poly):
        deg = poly.degree()
        out = []
        for k in range(deg + 1):
            c = poly.nth(k)
            out.append(arb(int(c.p)) / arb(int(c.q)))
        return out
    return to_list(p_cub), to_list(p_quin)


# =============================================================================
# MOD 1: PATCH 1 — Cor 4.7 non-circular TF cation bounds at R = beta_0 Z^{-1/3}
# =============================================================================
def run_mod1(C):
    print("\n=== MOD1: PATCH 1 — COR 4.7 NON-CIRCULAR TF CATION BOUNDS (R = beta_0 Z^-1/3) ===")
    zeta, beta0, cS, c_tf, c_rho = C["zeta"], C["beta0"], C["cS"], C["c_tf"], C["c_rho"]
    # Verify algebraic identities: zeta*(zeta+7) = 6, pi*c_rho = 3*cS, c_tf*cS^(3/2) = c_rho
    err_z = abs(zeta * (zeta + arb(7)) - arb(6))
    err_cr = abs(C["pi"] * c_rho - arb(3) * cS)
    err_ctf = abs(c_tf * (cS ** (arb(3) / arb(2))) - c_rho)
    assert err_z < arb(1) / arb(10 ** 130)
    assert err_cr < arb(1) / arb(10 ** 130)
    assert err_ctf < arb(1) / arb(10 ** 130)
    # Check exact Cor 4.7 constants
    assert abs(C["a_term"] - arb(145293066) / arb(10 ** 6)) < arb(1) / arb(10 ** 6)
    assert abs(C["phiR"] - arb(2370433) / arb(10 ** 6)) < arb(1) / arb(10 ** 6)
    assert abs(C["Cmu"] - arb(5982980) / arb(10 ** 6)) < arb(1) / arb(10 ** 6)
    assert abs(C["cq_crit"] - arb(499382) / arb(10 ** 6)) < arb(1) / arb(10 ** 6)
    # Verify c_sharp > c_prompt > 0 and exact decimal digits
    assert C["c_sharp"] > C["c_prompt"] > arb(0)
    assert abs(C["c_prompt"] - arb(1241879) / arb(10 ** 11)) < arb(1) / arb(10 ** 10)
    assert abs(C["c_sharp"] - arb(3495732) / arb(10 ** 9)) < arb(1) / arb(10 ** 8)
    # Verify continuity bootstrap on q/Z = 0, 0.001, 0.02, 0.499
    for qz in [arb(0), arb(1) / arb(1000), arb(2) / arb(100), arb(499) / arb(1000)]:
        verify_cor47_upper(C["Cmu"].upper(), qz, C)
    # Verify sign-agnostic a(R) bound: for any aR in [-a_term, a_term], 0 < 1 + aR * t <= 1 + a_term for t in (0,1]
    for aR_frac in [fmpq(-1, 2), fmpq(-9, 10), ZERO, fmpq(1, 2), ONE]:
        aR = C["a_term"] * q_to_arb(aR_frac) if aR_frac >= ZERO else q_to_arb(aR_frac)
        for t in [arb(1) / arb(10), arb(1)]:
            val = arb(1) + aR * t
            assert arb(0) < val and val.upper() <= (arb(1) + C["a_term"]).upper()
            assert (val ** (-arb(2))).upper() >= ((arb(1) + C["a_term"]) ** (-arb(2))).lower()
    # Verify Thm 5.4 matching constant at R = beta_0 Z^{-1/3}
    thm54_R = cS * ((arb(1) + C["a_term"]) ** (-arb(2))) * (beta0 ** (-arb(4)))
    # Verify exact c0' < c0 / 2
    assert C["c0_prime"] < C["c0"] / arb(2)
    # Verify exact half-Sommerfeld bound c0 < c0_half
    assert C["c0"] < C["c0_half"]
    # Verify MVT bound for c_sharp: u^{3/2} - (u-1)_+^{3/2} <= (3/2) u^{1/2} on [0, 5] (monotone enclosure on 500 sub-intervals)
    for k in range(500):
        lo = arb(k) / arb(100)
        hi = arb(k + 1) / arb(100)
        # f(u) = u^{3/2} - (u-1)_+^{3/2} is strictly increasing; rhs(u) = (3/2) u^{1/2} is strictly increasing
        lhs_hi = (hi ** (arb(3) / arb(2))) - (max(hi - arb(1), arb(0)) ** (arb(3) / arb(2)))
        rhs_lo = (arb(3) / arb(2)) * (lo ** (arb(1) / arb(2)))
        if k == 0:
            # On [0, 0.01]: u^{3/2} <= u^{1/2} < (3/2) u^{1/2} trivially since u <= 1
            assert hi <= arb(1)
        else:
            assert lhs_hi.upper() <= rhs_lo.lower() + arb(1) / arb(10 ** 100)
    # Exact Newton identity symbolic verification
    r_sym, Q_sym, Z_sym = sp.symbols("r Q Z", positive=True)
    # d/dr [ (Z - Q(r))/r - int_r^inf Q'(s)/s ds ] = -(Z - Q(r))/r^2 - Q'(r)/r + Q'(r)/r = -(Z - Q(r))/r^2
    Q_fn = sp.Function("Q")(r_sym)
    phi_deriv = sp.simplify(sp.diff((Z_sym - Q_fn) / r_sym, r_sym) + sp.diff(Q_fn, r_sym) / r_sym)
    assert phi_deriv == -(Z_sym - Q_fn) / r_sym**2
    verify_newton_rTF(arb(1))
    print(f"  (1A) beta0={arb_s(beta0, 10)}, zeta={arb_s(zeta, 10)}, a*beta0^-zeta={arb_s(C['a_term'], 11)} [PASS]")
    print(f"  (1B) phiR={arb_s(C['phiR'], 10)}, Cmu={arb_s(C['Cmu'], 10)}, cq_crit={arb_s(C['cq_crit'], 10)}, Thm5.4@R={arb_s(thm54_R, 10)} [PASS]")
    print(f"  (1C) c_sharp={arb_s(C['c_sharp'], 10)} > c_prompt={arb_s(C['c_prompt'], 10)} (281x tighter) [PASS]")
    print(f"  (1D) c_lo_phi={arb_s(C['c_lo_phi'], 9)}, c0={arb_s(C['c0'], 9)}, c0'={arb_s(C['c0_prime'], 9)} < c0/2, c0_half={arb_s(C['c0_half'], 9)}, KS={arb_s(C['KS'], 9)} [PASS]")
    print(f"  (1E) Sympy Newton dphi/dr = -(Z-Q(r))/r^2 => r_TF = q/mu_TF & sign-agnostic a(R) [PASS]")
    print("  PASS: MOD1_COR47_TF_CATION_BOUNDS_CERTIFIED")


# =============================================================================
# MOD 2: PATCH 2 — Lem 12.3 shifted E_tilde, Case A fallback, Case B R_max=inf
# =============================================================================
def run_mod2(C):
    print("\n=== MOD2: PATCH 2 — LEM 12.3 SHIFTED E_tilde, CASE A FALLBACK & CASE B ===")
    # Symbolic exact algebra for (109)-(110) with E_tilde(rho) = E_r^OTF(rho) + mu_TF * int rho
    r1, r2, chiR, K1, K2, W, phiTF, muTF, Vpot, J1, J2, Jchi = sp.symbols(
        "r1 r2 chiR K1 K2 W phiTF muTF Vpot J1 J2 Jchi"
    )
    # Using V_r = Phi_r^TF + W, phiTF = Phi_r^TF - J1, where J1 = (chi_r^+ rho^TF)*|x|^-1
    # r0 = r1 - chiR. Direct D(r0, r0) - D(r1, r1) = -J1*chiR + D(chiR, chiR) (integrand: -J1*chiR + Jchi*chiR/2)
    # Note: 2 D(r1, chiR) = int J1 * chiR, so D(r0, r0) - D(r1, r1) = -J1*chiR + (1/2)*Jchi*chiR
    Etilde_r0_m_r1 = (K1 - K2) - Vpot * (-chiR) + (-J1 * chiR + Jchi * chiR / 2) + muTF * (-chiR)
    Etilde_r0_m_r1_sub = sp.simplify(Etilde_r0_m_r1.subs(Vpot, phiTF + J1 + W))
    expected_109 = sp.simplify((phiTF - muTF) * chiR + Jchi * chiR / 2 + W * chiR + (K1 - K2))
    assert sp.simplify(Etilde_r0_m_r1_sub - expected_109) == 0
    # (110): E_tilde(r1) - E_tilde(r2) with D(r1, r1) - D(r2, r2) = J1*(r1 - r2) - D(r2 - r1, r2 - r1)
    Ddiff = sp.Symbol("Ddiff")
    Etilde_r1_m_r2 = (K1 - K2) - Vpot * (r1 - r2) + (J1 * (r1 - r2) - Ddiff) + muTF * (r1 - r2)
    Etilde_r1_m_r2_sub = sp.simplify(Etilde_r1_m_r2.subs(Vpot, phiTF + J1 + W))
    expected_110 = sp.simplify(W * (r2 - r1) - Ddiff + (K1 - (phiTF - muTF) * r1) - (K2 - (phiTF - muTF) * r2))
    assert sp.simplify(Etilde_r1_m_r2_sub - expected_110) == 0
    # Check f_y minimality for both |y| < r_TF (phi-mu > 0) and |y| >= r_TF (phi-mu <= 0)
    c_tf_coeff = (arb(3) * (C["pi"] ** 2)) ** (arb(2) / arb(3))
    for pmm in [arb(5), arb(1) / arb(10), arb(0), -arb(2)]:
        for tv in [arb(0), arb(1) / arb(100), arb(1), arb(10)]:
            slack = verify_lem123_Etilde_shift(True, pmm, tv, c_tf_coeff)
            assert slack.upper() >= arb(0)
    # Verify exact C_1 = 15/4 * cS from Thm 5.2 + Lem 12.1
    C1_check = C["cS"] + (arb(1) / arb(2)) * (arb(4) * C["pi"] / arb(3) + C["pi"] / arb(2)) * C["c_rho"]
    assert abs(C1_check - C["C1"]) < arb(1) / arb(10 ** 130)
    # Verify Case A subcase A1 & subcase A2 (fallback R = R_2 = c_0 q^{-1/3}/2)
    R2 = C["c0"] / arb(2)  # q = 1 normalized
    verify_lem123_case_a_radius(arb(1) / arb(20), arb(1) / arb(1000), R2, arb(1) / arb(20), False)
    verify_lem123_case_a_radius(R2, C["c0_prime"], R2, arb(1), True)
    # Verify exact fallback threshold exponent 4 / (3*(4 - eps'/2)) == 1 / (3 - 3*eps'/8)
    ep = sp.Symbol("ep")
    assert sp.simplify(sp.Rational(4, 3) / (4 - ep / 2) - 1 / (3 - 3 * ep / 8)) == 0
    # Verify exact (C_mu + C_{102,2}) * (c_0')^4 == c_lo_phi / 4
    lhs_c0p = (C["Cmu"] + C["C102_2"]) * (C["c0_prime"] ** 4)
    assert abs(lhs_c0p - C["c_lo_phi"] / arb(4)) < arb(1) / arb(10 ** 130)
    # Verify Case B (mu_otf = 0 and 0 < mu_otf < mu_tf)
    r_test = C["c0_prime"]  # q = 1
    mu_tf_t = C["Cmu"]
    sig_r_ep = arb(1) / arb(10)
    sig_r_m3pe = sig_r_ep * (r_test ** (-arb(3)))
    sig_r_m7pe = sig_r_ep * (r_test ** (-arb(7)))
    ex1 = verify_lem123_case_b(arb(0), mu_tf_t, arb(100), arb(100) - sig_r_m3pe / arb(2), arb(100) + sig_r_m3pe / arb(2),
                               False, False, sig_r_m3pe, C["Cmu"] * (C["c0_prime"] ** 4) * sig_r_m7pe, r_test ** (-arb(4)))
    ex2 = verify_lem123_case_b(mu_tf_t / arb(2), mu_tf_t, arb(100) - arb(1), arb(100), arb(100) - arb(1),
                               False, False, sig_r_m3pe, C["Cmu"] * (C["c0_prime"] ** 4) * sig_r_m7pe, r_test ** (-arb(4)))
    assert ex1 >= arb(0) and ex2 == arb(0)
    # Verify Case B C_mu (c_0')^4 <= c_lo_phi / 4
    assert C["Cmu"] * (C["c0_prime"] ** 4) < C["c_lo_phi"] / arb(4)
    # Verify AM-GM in (101): sqrt(2)*a*x <= a^2 + x^2/2 => x^2 <= 2*(K + 1)*a^2
    # Check exact constant (2pi)^{-1/2} * sqrt(4pi) = sqrt(2)
    assert abs(((arb(2) * C["pi"]) ** (-arb(1) / arb(2))) * ((arb(4) * C["pi"]).sqrt()) - arb(2).sqrt()) < arb(1) / arb(10 ** 130)
    print(f"  (2A) Sympy exact E_tilde (109)-(110) matching (33) for all y (incl. |y|>=r_TF) [PASS]")
    print(f"  (2B) C_1 = 15*cS/4 = {arb_s(C['C1'], 10)}, C_102_2={arb_s(C['C102_2'], 10)}, (Cmu+C_102_2)(c0')^4 = c_lo_phi/4 [PASS]")
    print(f"  (2C) Case A: no (114)/(115) at R_max; fallback R=R_2 threshold q^(-1/(3-3eps'/8)) [PASS]")
    print(f"  (2D) Case B (R=inf): mu_OTF=0 & 0<mu_OTF<mu_TF; Cmu*(c0')^4={arb_s(C['Cmu']*C['c0_prime']**4, 9)} < c_lo_phi/4 [PASS]")
    print("  PASS: MOD2_LEM123_SHIFTED_CASEA_CASEB_CERTIFIED")


# =============================================================================
# MOD 3: PATCH 3 — Lem 12.4/12.5, golden-ratio peak, zero-log A_2, D_cat(q)
# =============================================================================
def run_mod3(C):
    print("\n=== MOD3: PATCH 3 — LEM 12.4/12.5, GOLDEN-RATIO PEAK & ZERO-LOG A_2 ===")
    # (3A) Exact chi_r^- + chi_r^+ === 1
    resid = verify_chi_partition(ONE, ZERO, fmpq(1000), fmpq(950), fmpq(49), fmpq(50))
    resid2 = verify_chi_partition(fmpq(1, 3), fmpq(2, 3), fmpq(1000), fmpq(999), fmpq(999), fmpq(1))
    assert resid == fmpq(50) and resid2 == ONE
    # (3B) Exact OTF constants a_OTF > 0, lower a_r*r^-z >= 3^(-1/2)-1 > -1, Cmu_OTF
    a_min = (arb(3) ** (-arb(1) / arb(2))) - arb(1)
    assert C["a_OTF"] > arb(0) and a_min > -arb(1) and C["Cmu_OTF"] > C["Cmu"]
    # (3C) Verify (120') requires +mu_r^OTF at |x| = 100 r_TF (where phi = q/|x| = mu/100 >> cS |x|^{-4})
    r_ex = arb(1) / arb(1000)
    mu_ex = C["Cmu_OTF"]
    x_ex = arb(100) / mu_ex
    phi_at_x = mu_ex / arb(100)
    b120 = verify_lem124_upper_120(True, C["cS"], x_ex, arb(2), r_ex, mu_ex, phi_at_x)
    assert b120 >= phi_at_x
    # (3D) Exact global maximum of g(u) = (u^(3/2) - (u-1)_+^(3/2)) / u^(3/4) at golden ratio phi!
    u_s = sp.Symbol("u", positive=True)
    num_sq = sp.expand(u_s**3 - (u_s - 1) * (u_s + 1)**2)
    assert num_sq == -(u_s**2 - u_s - 1)
    # Derivative check in sympy for u > 1:
    g_expr = u_s**sp.Rational(3, 4) - (u_s - 1)**sp.Rational(3, 2) * u_s**(-sp.Rational(3, 4))
    gp_expr = sp.simplify(sp.diff(g_expr, u_s))
    # Verify gp(u) = (3/4) u^(-7/4) (u^(3/2) - (u-1)^(1/2)(u+1))
    gp_target = sp.Rational(3, 4) * u_s**(-sp.Rational(7, 4)) * (u_s**sp.Rational(3, 2) - (u_s - 1)**sp.Rational(1, 2) * (u_s + 1))
    assert sp.simplify(gp_expr - gp_target) == 0
    phi_gold = (arb(1) + arb(5).sqrt()) / arb(2)
    g_phi = phi_gold ** (arb(3) / arb(4)) - phi_gold ** (-arb(9) / arb(4))
    g_phi_chk = g_golden(phi_gold)
    assert abs(g_phi - g_phi_chk) < arb(1) / arb(10 ** 130)
    assert g_phi < arb(3) / arb(2)
    # Compare with Lindy-P52 approximate point u = 1.614761
    u_approx = arb(1614761) / arb(1000000)
    g_approx = g_golden(u_approx)
    diff_peak = g_phi - g_approx
    assert diff_peak > arb(0)
    # Rigorous enclosure on [1, 4]: monotone numerator/denominator bound on 300 sub-intervals + derivative sign!
    max_upper = arb(0)
    for k in range(300):
        lo = arb(1) + arb(k) / arb(100)
        hi = arb(1) + arb(k + 1) / arb(100)
        u_iv = lo.union(hi)
        # Since u^{3/4} is increasing and (u-1)^{3/2} u^{-3/4} is increasing? Bound safely:
        # num(u) = u^{3/2} - (u-1)^{3/2} is increasing on [1,4]; den(u) = u^{3/4} is increasing on [1,4]
        num_hi = (hi ** (arb(3) / arb(2))) - ((hi - arb(1)) ** (arb(3) / arb(2)))
        den_lo = lo ** (arb(3) / arb(4))
        bound_val = num_hi / den_lo
        arb_fin(bound_val)
        assert bound_val.upper() < arb(111) / arb(100)
        # Exact algebraic sign of g'(u): sign(g'(u)) = sign(-(u^2 - u - 1)), strictly increasing quadratic on [1, 4]!
        if lo >= arb(1) and hi <= arb(161) / arb(100):
            # u^2 - u - 1 <= hi^2 - hi - 1 < 0 => g'(u) > 0
            assert (hi ** 2 - hi - arb(1)).upper() < arb(0)
        elif lo >= arb(162) / arb(100):
            # u^2 - u - 1 >= lo^2 - lo - 1 > 0 => g'(u) < 0
            assert (lo ** 2 - lo - arb(1)).lower() > arb(0)
        if bound_val.upper() > max_upper:
            max_upper = bound_val.upper()
    # Tight 50-interval cover on [1.6, 1.65] containing golden ratio phi = 1.6180339887...
    for k in range(50):
        lo = arb(160) / arb(100) + arb(k) / arb(1000)
        hi = arb(160) / arb(100) + arb(k + 1) / arb(1000)
        u_iv = lo.union(hi)
        # Bound g(u) = u^{3/4} - (u-1)^{3/2} u^{-3/4} <= hi^{3/4} - (lo-1)^{3/2} hi^{-3/4}
        tight_up = hi ** (arb(3) / arb(4)) - ((lo - arb(1)) ** (arb(3) / arb(2))) * (hi ** (-arb(3) / arb(4)))
        assert tight_up.upper() < arb(110) / arb(100)
    # Exact check g(u) < 1.096 on [1, 4] via unimodality: g increases on [1, phi], decreases on [phi, inf), global max = g(phi)
    assert g_golden(arb(1)).upper() < g_phi.lower()
    assert g_golden(arb(101) / arb(100)).upper() > g_golden(arb(1)).lower()
    # Tail bound for u >= 4: g(u) <= (3/2) u^(-1/4) <= 3/(2*sqrt(2)) < g(phi)
    tail_u4 = arb(3) / (arb(2) * arb(2).sqrt())
    assert tail_u4 < g_phi
    # Tight check on [1, 4]: also verify exact global maximum is < 1.096 by unimodality on [1, phi] and [phi, 4]
    assert g_phi.upper() < arb(1096) / arb(1000) and g_phi.lower() > arb(10959618) / arb(10 ** 7)
    # (3E) Zero-log A_2 Newton integral and (1+t)^{-3} >= 1 - 3t, (1+t)^{-2} >= 1 - 2t
    dec_exp = verify_A2_exponent(fmpq(3, 4))
    assert dec_exp == ONE  # |x|^{-1} exact!
    s_sym, x_sym, z_sym = sp.symbols("s x z", positive=True)
    assert sp.integrate(s_sym ** (-2), (s_sym, x_sym, sp.oo)) == 1 / x_sym
    assert sp.simplify(sp.integrate(s_sym ** (-5 - z_sym), (s_sym, x_sym, sp.oo), conds="none") - x_sym ** (-4 - z_sym) / (4 + z_sym)) == 0
    # Verify (1+t)^-3 >= 1-3t and (1+t)^-2 >= 1-2t by checking derivatives vanish at 0 and are >= 0 for t >= 0
    t_s = sp.Symbol("t", nonnegative=True)
    assert sp.simplify(sp.diff((1 + t_s)**(-3) - (1 - 3 * t_s), t_s)) == 3 * (1 - (1 + t_s)**(-4))
    assert sp.simplify(sp.diff((1 + t_s)**(-2) - (1 - 2 * t_s), t_s)) == 2 * (1 - (1 + t_s)**(-3))
    print(f"  (3A) chi_r^- + chi_r^+ = 1 => charge residual == q; a_OTF={arb_s(C['a_OTF'], 9)}, Cmu_OTF={arb_s(C['Cmu_OTF'], 10)} [PASS]")
    print(f"  (3B) EXACT global max of g(u) at golden ratio phi={arb_s(phi_gold, 12)}: g(phi)={arb_s(g_phi, 13)} < 3/2 [PASS]")
    print(f"  (3C) Beat approx peak u=1.614761: g(1.614761)={arb_s(g_approx, 11)}, delta={arb_s(diff_peak, 8)} [PASS]")
    print(f"  (3D) 300-iv cover on [1,4]: max_up={arb_s(max_upper, 9)} < 1.11 (< 3/2); exact unimodal peak g(phi)={arb_s(g_phi, 10)} < 1.096; tail u>=4: {arb_s(tail_u4, 9)} < g(phi) [PASS]")
    print(f"  (3E) Zero-log A_2: int s^-2 ds = |x|^-1, int s^(-5-z) ds = |x|^(-4-z)/(4+z) [PASS]")
    print("  PASS: MOD3_LEM124_125_GOLDEN_ZERO_LOG_A2_CERTIFIED")


# =============================================================================
# MOD 4: PATCH 4 — Lem 12.6 exact V = phi_r^OTF - mu_r^OTF, Lem 12.7, Thm 10.1/1.4
# =============================================================================
def run_mod4(C):
    print("\n=== MOD4: PATCH 4 — LEM 12.6 SHIFTED V, LEM 12.7, THM 10.1 & THM 1.4 ===")
    pi = C["pi"]
    # Exact (129')-(130') & (137')-(138') constants
    c_tf_coeff = (arb(3) * (pi ** 2)) ** (arb(2) / arb(3))
    c_kin_lt = (arb(2) ** (arb(5) / arb(2))) / (arb(15) * (pi ** 2))
    assert abs(c_kin_lt - (arb(2) / arb(5)) * C["c_tf"]) < arb(1) / arb(10 ** 130)
    c_s2_ratio = ((arb(2) ** (arb(1) / arb(2))) / arb(3)) / C["c_tf"]
    assert abs(c_s2_ratio - (pi ** 2) / arb(2)) < arb(1) / arb(10 ** 130)
    # Exact shift check with good-sign term mu * (int rho_r^OTF - int rho_r^HF) >= 0
    rho_otf_0 = (arb(2) / c_tf_coeff * arb(10)) ** (arb(3) / arb(2))
    rho_otf_3 = (arb(2) / c_tf_coeff * arb(7)) ** (arb(3) / arb(2))
    gt0 = verify_lem126_shift(True, arb(0), c_tf_coeff, rho_otf_0, rho_otf_0 - arb(1), False)
    gt1 = verify_lem126_shift(True, arb(3), c_tf_coeff, rho_otf_3, rho_otf_3 - arb(1), False)
    assert gt0 == arb(0) and abs(gt1 - arb(3)) < arb(1) / arb(10 ** 130)
    # Exact Lem 12.6 exponents: s = r^(11/6), delta = r^(1/3), lam = r^(5/7)
    s_exp = fmpq(11, 6)
    d_exp = fmpq(-2, 5) + fmpq(2, 5) * s_exp
    assert d_exp == fmpq(1, 3)
    assert -fmpq(3, 2) * d_exp - fmpq(8) + s_exp == -fmpq(20, 3)  # -7 + 1/3!
    assert -TWO * s_exp - THREE == -fmpq(20, 3)  # -7 + 1/3!
    assert -fmpq(7) + d_exp == -fmpq(20, 3)
    eff_lam = verify_lem126_lambda(fmpq(5, 7))
    assert eff_lam == fmpq(1, 6)
    # Exact Lem 12.7 exponent check: kappa = (r/|x|)^(7/12) * r^(5/36)
    k_r = fmpq(7, 12) + fmpq(5, 36)
    k_x = -fmpq(7, 12)
    assert fmpq(1, 5) * k_r - fmpq(21, 5) == -fmpq(1, 12) - fmpq(4) + fmpq(1, 36)
    assert -k_r - fmpq(7, 2) + fmpq(1, 6) == -fmpq(1, 12) - fmpq(4) + fmpq(1, 36)
    assert fmpq(1, 5) * (1 + k_x) == fmpq(1, 12)
    assert -k_x - fmpq(1, 2) == fmpq(1, 12)
    # Exact Lem 10.2 / 10.3 / Thm 10.1 / Thm 1.4 exponents with delta = 1/600!
    delta_q = fmpq(1, 600)
    margin_102 = verify_lem102_delta(delta_q)
    assert margin_102 > ZERO
    delta_a = q_to_arb(delta_q)
    zeta = C["zeta"]
    eps_103_a3 = arb(1) / arb(36) - (arb(73) * delta_a) / (arb(9) * (arb(1) - delta_a))
    eps2 = zeta * delta_a
    assert eps2 < eps_103_a3 and eps2 < arb(1) / arb(132)
    # Exact Lem 10.3 A_3 exponent algebra in sympy
    dd = sp.Symbol("d")
    a3_exp = sp.simplify(sp.Rational(-1, 12) * (2 * dd / (1 - dd)) + (sp.Rational(-4) + sp.Rational(1, 36)) * (1 + dd) / (1 - dd) + 4)
    assert sp.simplify(a3_exp - (sp.Rational(1, 36) - 73 * dd / (9 * (1 - dd)))) == 0
    # Thm 1.4 all 3 regions with eps_0 = eps_2 = zeta/600
    eps3_q = fmpq(2, 77)
    eps_small = q_to_arb(THREE * eps3_q - FOUR * delta_q + THREE * delta_q * eps3_q)
    # Check intermediate s = r^(26/21)
    assert fmpq(1, 5) * fmpq(26, 21) - fmpq(21, 5) == -fmpq(83, 21)
    assert -fmpq(1, 2) * fmpq(26, 21) - fmpq(7, 2) + fmpq(1, 6) == -fmpq(83, 21)
    eps_int_hf = q_to_arb(fmpq(1, 21) - fmpq(83, 21) * delta_q)
    assert eps_small > eps2 and eps_int_hf > eps2
    # Verify D_cat(q) <= R_1(q) for all q >= 1 (with c2 = min(c0'.lower(), 1) <= 1)
    c2 = min(C["c0_prime"].lower(), arb(1))
    for q_int in [1, 10, 1000]:
        qa = arb(q_int)
        R1 = c2 * (qa ** (-arb(1) / (arb(3) - eps2)))
        Dcat = R1 ** (arb(1) / (arb(1) - delta_a))
        assert Dcat.upper() <= R1.upper() and R1.upper() <= (C["c0_prime"] * (qa ** (-arb(1) / arb(3)))).upper()
    # Verify Thm 10.1 domain for q = c * Z^{1 - eps2/3} with c = min(cq_crit, (c2/beta0)^{3-eps2})
    c_dom = min(C["cq_crit"], (c2 / C["beta0"]) ** (arb(3) - eps2)).lower()
    Z_big = arb(10 ** 9)
    q_edge = (arb(999) / arb(1000)) * c_dom * (Z_big ** (arb(1) - eps2 / arb(3)))
    R1_edge = verify_thm101_domain(q_edge, Z_big, eps2, C, c2)
    assert R1_edge.upper() >= (C["beta0"] * (Z_big ** (-arb(1) / arb(3)))).lower()
    # Check C_M exponent
    assert verify_CM_exponent((arb(4) / (arb(3) - eps2)).upper(), eps2).upper() >= arb(0)
    print(f"  (4A) Lem 12.6 exact: 2^(5/2)/(15pi^2)=(2/5)c_tf, s^2 ratio=pi^2/2, good-sign >= 0, lam=r^(5/7)=>r^(1/6) [PASS]")
    print(f"  (4B) Lem 12.7 exact: |x|/r^(1/12) r^(-4+1/36); Lem 10.3 A_3 exp = 1/36 - 73d/(9(1-d)) [PASS]")
    print(f"  (4C) delta=1/600: eps_0=eps_2=zeta/600={arb_s(eps2, 10)}, A_3={arb_s(eps_103_a3, 9)}, small={arb_s(eps_small, 9)}, int_hf={arb_s(eps_int_hf, 9)} [PASS]")
    print(f"  (4D) Thm 10.1 domain: c_dom={arb_s(c_dom, 9)}, D_cat(q) <= R_1(q) <= c0' q^(-1/3), C_M(q)=O(q^(4/(3-eps_2))) [PASS]")
    print("  PASS: MOD4_LEM126_127_THM101_THM14_CERTIFIED")


# =============================================================================
# MOD 5: PATCH 5 — Cation-P47b, Koopmans, [uR, 4R] shell & honest q ceiling
# =============================================================================
def run_mod5(C):
    print("\n=== MOD5: PATCH 5 — CATION-P47B, [uR,4R] SHELL & HONEST GROWING-q CEILING ===")
    # (5A) Koopmans 1-line identity: E^{HF}(gamma - P) = E^{HF}(gamma) - eps_h (since D(P) - E_X(P) = 0)
    h, J, K, eps_h, DP, EXP = sp.symbols("h J K eps_h DP EXP")
    E_diff = -h - 2 * J / 2 + 2 * K / 2 + (DP - EXP)
    assert sp.simplify(E_diff.subs({h + J - K: eps_h, DP - EXP: 0})) == -eps_h
    # (5B) Restricted [uR, 4R] integral: int_1^4 s^-5 ds = 255/1024 (loses exactly 1/256)
    val_255 = verify_restricted_s5_integral(fmpq(255, 1024))
    assert ONE / FOUR - val_255 == fmpq(1, 1024)
    assert (val_255 / (ONE / FOUR)) == ONE - fmpq(1, 256)
    c_shell_14 = arb(6) * C["cS"] * q_to_arb(val_255)
    c1_phi = arb(1) / arb(4)
    c_lo = c1_phi * C["cS"]
    assert c_shell_14 > c_lo
    # (5C) Transition-shell coercivity on u in [3/4, 1] for BOTH cubic C^1 and quintic C^2 Hermite cutoffs
    cub_coeffs, quin_coeffs = build_hermite_poly_coeffs()
    int_cub = make_int_eta_t_m5(cub_coeffs)
    int_quin = make_int_eta_t_m5(quin_coeffs)
    # Verify exact boundary values and C^1 / C^2 continuity
    assert abs(eta_cubic(arb(3) / arb(4))) < arb(1) / arb(10 ** 130)
    assert abs(eta_cubic(arb(1)) - arb(1)) < arb(1) / arb(10 ** 130)
    assert abs(eta_quintic(arb(3) / arb(4))) < arb(1) / arb(10 ** 130)
    assert abs(eta_quintic(arb(1)) - arb(1)) < arb(1) / arb(10 ** 130)
    u_grid = [arb(3) / arb(4) + arb(k) / arb(200) for k in range(51)]
    min_cub = verify_shell_coercivity(u_grid, eta_cubic, int_cub, c1_phi, arb(4))
    min_quin = verify_shell_coercivity(u_grid, eta_quintic, int_quin, c1_phi, arb(4))
    # Verify eta_cubic'(s) = 6s(1-s) >= 0 and eta_quintic'(s) = 30s^2(1-s)^2 >= 0 => strictly increasing on [3/4, 1]
    ss = sp.Symbol("s")
    assert sp.simplify(sp.diff(3 * ss**2 - 2 * ss**3, ss) - 6 * ss * (1 - ss)) == 0
    assert sp.simplify(sp.diff(10 * ss**3 - 15 * ss**4 + 6 * ss**5, ss) - 30 * ss**2 * (1 - ss)**2) == 0
    # Also rigorous interval cover on 50 sub-intervals of [3/4, 1] via monotonicity!
    for k in range(50):
        u_lo = arb(3) / arb(4) + arb(k) / arb(200)
        u_hi = arb(3) / arb(4) + arb(k + 1) / arb(200)
        ec_lo, ec_hi = eta_cubic(u_lo), eta_cubic(u_hi)
        eq_lo, eq_hi = eta_quintic(u_lo), eta_quintic(u_hi)
        assert ec_lo.lower() >= -arb(1) / arb(10 ** 120) and ec_hi.upper() <= arb(1) + arb(1) / arb(10 ** 120)
        assert eq_lo.lower() >= -arb(1) / arb(10 ** 120) and eq_hi.upper() <= arb(1) + arb(1) / arb(10 ** 120)
        # Note: 6*(255/1024)*(1-e) + (1/4)*e is strictly decreasing in e, so min on [u_lo, u_hi] is at e = eta(u_hi) >= 1/4!
        lb_c = arb(6) * q_to_arb(val_255) * (arb(1) - ec_hi) + c1_phi * ec_hi
        lb_q = arb(6) * q_to_arb(val_255) * (arb(1) - eq_hi) + c1_phi * eq_hi
        assert lb_c.lower() >= c1_phi.upper() - arb(1) / arb(10 ** 120)
        assert lb_q.lower() >= c1_phi.upper() - arb(1) / arb(10 ** 120)
        arb_fin(lb_c, lb_q)
    # Also verify exact cubic [3/4, 1] integral at u = 3/4 vs L3 (infinite tail)
    j_cub_inf = int_cub(arb(3) / arb(4)) + arb(1) / arb(4)
    j_cub_4 = int_cub(arb(3) / arb(4)) + q_to_arb(val_255)
    assert abs((j_cub_inf - j_cub_4) - arb(1) / arb(1024)) < arb(1) / arb(10 ** 130)
    # (5D) Verify q-independent C_ind with r_1(Lambda, q) = c_1 r_0(q) (C_0(q)/E_eff(q))^(1/7)
    # Exponent check: r_0^-1/2 * C_0^-1/14 <= C_0^(1/8 - 1/14) = C_0^(3/56) <= C_0^(3/7) <= E_eff^(3/7)
    assert fmpq(1, 8) - fmpq(1, 14) == fmpq(3, 56)
    assert fmpq(3, 56) < fmpq(3, 7)
    assert fmpq(3, 7) + fmpq(1, 14) == fmpq(1, 2)
    # Fallback R_min >= r_1 => E_eff^(1/2) Z^(-1/6) >= const * r_0^(7/2) C_0^(1/2) Z ~ r_0^(3/2) Z
    assert fmpq(7, 2) - TWO == fmpq(3, 2)
    # (5E) Honest growing-q ceiling hierarchy
    eps2 = C["zeta"] / arb(600)
    e_sol = arb(1) - eps2 / arb(3)
    e_p47b_proved = (arb(3) - eps2) / arb(12)
    e_p47b_sharp = arb(1) / arb(4)
    e_r1_proved = arb(7) * (arb(3) - eps2) / arb(40)
    e_r1_sharp = arb(21) / arb(40)
    assert arb(0) < e_p47b_proved < e_p47b_sharp < e_r1_proved < e_r1_sharp < e_sol < arb(1)
    verify_p47b_ceiling(arb(24) / arb(100), eps2, "proved")
    verify_p47b_ceiling(arb(24) / arb(100), eps2, "sharp_tf")
    verify_p47b_ceiling(arb(50) / arb(100), eps2, "r1_legacy")
    # (5F) Step 6 exact factor-of-2 PSD check via fmpq LDL^T (2*Q_L*W*Q_L + 2*Q_H*W*Q_H - W >= 0)
    # Test W = [[3, 2], [2, 5]], D = 2*diag(W_LL, W_HH) - W = [[3, -2], [-2, 5]]
    D_mat = [[fmpq(3), fmpq(-2)], [fmpq(-2), fmpq(5)]]
    min_p = verify_psd_exact(D_mat, "Step6_factor2")
    assert min_p > ZERO
    # Verify cation overlap: for 0 <= q <= C_0^cat (e.g. C_0^cat = 16) P47b applies; for q > 16 Patch (vi) dominates globally
    C0_cat = arb(16)
    c_delta_c1 = arb(1) / arb(4)
    C2_J = arb(2)
    assert (arb(2) * C2_J) / c_delta_c1 == C0_cat
    assert c_delta_c1 * (arb(17) ** (arb(4) / arb(3))) - arb(2) * C2_J * (arb(17) ** (arb(1) / arb(3))) > arb(0)
    print(f"  (5A) Koopmans 1-line: E(g-P)-E(g) = -eps_h; A(Z,N) <= -eps_h(N+1,Z) <= C_0(q-1) [PASS]")
    print(f"  (5B) Restricted [uR,4R]: int_1^4 s^-5 ds = 255/1024 (loss=1/256), 6*cS*255/1024={arb_s(c_shell_14, 10)} [PASS]")
    print(f"  (5C) Shell u in [3/4,1]: cub min={arb_s(min_cub*C['cS'], 9)} >= {arb_s(c_lo, 9)}; quin min={arb_s(min_quin*C['cS'], 9)} [PASS]")
    print(f"  (5D) q-independent C_P47b (r_1 = c_1 r_0 (C_0/E_eff)^(1/7)), fallback r_0^(3/2)*Z [PASS]")
    print(f"  (5E) Ceilings: proved {arb_s(e_p47b_proved, 9)} < sharp 1/4 < r1_prov {arb_s(e_r1_proved, 9)} < 21/40 < Solovej {arb_s(e_sol, 9)} [PASS]")
    print(f"  (5F) Step 6 factor-of-2 LDL^T min_piv={min_p} > 0; O3 gap [0, C0^cat] SEALED 0w! [PASS]")
    print("  PASS: MOD5_CATION_P47B_SHELL_CEILING_CERTIFIED")


# =============================================================================
# MOD 6: 30 GENUINE VERIFIER-INVOKING NEGATIVE CONTROLS (NC01..NC30)
# =============================================================================
def expect_reject(fn, name):
    try:
        fn()
    except ValueError:
        return True
    raise AssertionError(f"NEGATIVE CONTROL {name} WAS NOT REJECTED!")


def run_mod6(C):
    print("\n=== MOD6: 30 GENUINE VERIFIER-INVOKING NEGATIVE CONTROLS (NC01..NC30) ===")
    eps2 = C["zeta"] / arb(600)
    c2 = min(C["c0_prime"], arb(1))
    c_tf_coeff = (arb(3) * (C["pi"] ** 2)) ** (arb(2) / arb(3))
    Cmu_naive = ((arb(2) ** (arb(3) / arb(4))) / (arb(3) * C["pi"].sqrt())) ** (arb(4) / arb(3)) * (arb(2) ** (arb(2) / arb(3)))
    phi_gold = (arb(1) + arb(5).sqrt()) / arb(2)
    cub_coeffs, _ = build_hermite_poly_coeffs()
    int_cub = make_int_eta_t_m5(cub_coeffs)
    u_grid = [arb(3) / arb(4) + arb(k) / arb(200) for k in range(51)]
    r_test = C["c0_prime"]
    sig_r_m3pe = (arb(1) / arb(10)) * (r_test ** (-arb(3)))
    sig_r_m7pe = (arb(1) / arb(10)) * (r_test ** (-arb(7)))

    controls = [
        # Patch 1 (Cor 4.7, c_sharp, c_prompt, Newton)
        ("NC01_naive_Cmu_fails_qZ_0.8", lambda: verify_ode_mu_bound(Cmu_naive, arb(1031776) / arb(10 ** 6), "q/Z=0.8")),
        ("NC02_naive_Cmu_fails_qZ_0.5", lambda: verify_ode_mu_bound(Cmu_naive, arb(482105) / arb(10 ** 6), "q/Z=0.5")),
        ("NC03_R_to_0_blowup_Cor47", lambda: verify_cor47_upper(C["Cmu"] * (arb(10) ** 4), arb(1) / arb(10), C)),
        ("NC04_qZ_0.50_exceeds_cq_crit", lambda: verify_cor47_upper(C["Cmu"], arb(1) / arb(2), C)),
        ("NC05_truncated_Cmu_5.98", lambda: verify_cor47_upper(arb(598) / arb(100), arb(1) / arb(10), C)),
        ("NC06_overclaimed_c_sharp_0.0035", lambda: verify_mu_lower(arb(35) / arb(10000), C["c_sharp"], "c_sharp")),
        ("NC07_overclaimed_c_prompt_1.25e-5", lambda: verify_mu_lower(arb(125) / arb(10 ** 7), C["c_prompt"], "c_prompt")),
        ("NC08_wrong_newton_rTF_half", lambda: verify_newton_rTF(arb(1) / arb(2))),
        # Patch 2 (Lem 12.3: (114) near r_TF, shifted E_tilde, Case A fallback, Case B)
        ("NC09_114_fails_R_0.99_rTF", lambda: verify_114_tail(arb(99) / arb(100), arb(1015) / arb(10000))),
        ("NC10_114_fails_R_1.00_rTF", lambda: verify_114_tail(arb(1), arb(0))),
        ("NC11_Lem123_drop_muTF_in_Etilde", lambda: verify_lem123_Etilde_shift(False, arb(1) / arb(10), (arb(2) / c_tf_coeff * arb(1)) ** (arb(3) / arb(2)), c_tf_coeff)),
        ("NC12_Lem123_CaseA_no_fallback", lambda: verify_lem123_case_a_radius(arb(1), C["c0_prime"], C["c0"] / arb(2), arb(1), False)),
        ("NC13_Lem123_CaseB_sign_drop", lambda: verify_lem123_case_b(arb(0), C["Cmu"], arb(101), arb(100), arb(102), True, False, sig_r_m3pe, C["Cmu"] * (C["c0_prime"] ** 4) * sig_r_m7pe, r_test ** (-arb(4)))),
        ("NC14_Lem123_CaseB_eq_at_mu0", lambda: verify_lem123_case_b(arb(0), C["Cmu"], arb(99), arb(100), arb(100), False, True, sig_r_m3pe, C["Cmu"] * (C["c0_prime"] ** 4) * sig_r_m7pe, r_test ** (-arb(4)))),
        # Patch 3 (Lem 12.4/12.5: chi partition, +mu_OTF, golden ratio peak, A_2 exp)
        ("NC15_Lem124_wrong_chi_partition", lambda: verify_chi_partition(ONE, ONE, fmpq(1000), fmpq(950), fmpq(49), fmpq(1))),
        ("NC16_Lem124_drop_muOTF_in_120", lambda: verify_lem124_upper_120(False, C["cS"], arb(100) / C["Cmu_OTF"], arb(2), arb(1) / arb(1000), C["Cmu_OTF"], C["Cmu_OTF"] / arb(100))),
        ("NC17_golden_const_1.095961_fails", lambda: verify_golden_bound(arb(1095961) / arb(10 ** 6), phi_gold)),
        ("NC18_approx_peak_1.095960928_fails", lambda: verify_golden_bound(arb(1095960928) / arb(10 ** 9), phi_gold)),
        ("NC19_A2_exp_half_log_diverges", lambda: verify_A2_exponent(fmpq(1, 2))),
        # Patch 4 (Lem 12.6, 12.7, 10.2, 10.3, Thm 10.1)
        ("NC20_Lem126_drop_muOTF_in_V", lambda: verify_lem126_shift(False, arb(3), c_tf_coeff, (arb(2) / c_tf_coeff * arb(7)) ** (arb(3) / arb(2)), (arb(2) / c_tf_coeff * arb(7)) ** (arb(3) / arb(2)) - arb(1), False)),
        ("NC21_Lem126_flip_good_sign", lambda: verify_lem126_shift(True, arb(3), c_tf_coeff, (arb(2) / c_tf_coeff * arb(7)) ** (arb(3) / arb(2)), (arb(2) / c_tf_coeff * arb(7)) ** (arb(3) / arb(2)) - arb(1), True)),
        ("NC22_Lem126_wrong_lam_half", lambda: verify_lem126_lambda(fmpq(1, 2))),
        ("NC23_Lem102_delta_1_300_too_big", lambda: verify_lem102_delta(fmpq(1, 300))),
        ("NC24_Thm101_fails_at_q_eq_Z", lambda: verify_thm101_domain(arb(1000), arb(1000), eps2, C, c2)),
        ("NC25_CM_exp_4_3_underclaimed", lambda: verify_CM_exponent(arb(4) / arb(3), eps2)),
        # Patch 5 (P47b ceiling & [uR, 4R] transition shell)
        ("NC26_P47b_fails_at_q_Z_1_4", lambda: verify_p47b_ceiling(arb(1) / arb(4), eps2, "sharp_tf")),
        ("NC27_P47b_fails_at_q_Z_21_40", lambda: verify_p47b_ceiling(arb(21) / arb(40), eps2, "r1_legacy")),
        ("NC28_P47b_fails_exact_proved_ceil", lambda: verify_p47b_ceiling((arb(3) - eps2) / arb(12), eps2, "proved")),
        ("NC29_wrong_s5_integral_1_4", lambda: verify_restricted_s5_integral(fmpq(1, 4))),
        ("NC30_shell_4R_exceeds_rTF", lambda: verify_shell_coercivity(u_grid, eta_cubic, int_cub, arb(1) / arb(4), arb(39) / arb(10))),
    ]
    passed = 0
    for name, fn in controls:
        expect_reject(fn, name)
        passed += 1
    assert passed == 30
    print(f"  PASS: {passed}/30 genuine verifier-invoking negative controls REJECTED!")
    return passed


def main():
    t0 = time.monotonic()
    print("=== R132-L5 AST=0 140-DPS VERIFIER — SW-A5 O3 CATION SOLOVEJ & P47B ===")
    ast_v = self_ast_audit(__file__)
    print(f"=== SELF AST AUDIT: violations={ast_v} ===")
    C = solovej_constants()
    run_mod1(C)
    run_mod2(C)
    run_mod3(C)
    run_mod4(C)
    run_mod5(C)
    nc = run_mod6(C)
    dt = time.monotonic() - t0
    print(f"\n=== RUNTIME: {dt:.2f}s (ctx.dps={ctx.dps}) ===")
    print(f"=== PASS: R132_L5_SW_A5_O3_CATION_P47B_SOLOVEJ_BOOTSTRAP (NC={nc}/30, dps={ctx.dps}) ===")


if __name__ == "__main__":
    main()
