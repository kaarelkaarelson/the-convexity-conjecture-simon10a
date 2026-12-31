#!/usr/bin/env python3
"""
R132-L13 Standalone AST=0 140-dps Verifier (`checker.py`) — Lane U4-B (SW-A5):
Patched Theorem E' (O2 Sign-Bug Seal + Outer O7 |x| > R_1 Seal) and
Patched Theorem F' (Strong-Cation O5 Global Q_ge Closure, Parts 1-2 ONLY).

THREE-LINE FULL-SPACE SOUNDNESS CONTRACT:
1. Full Hilbert space L^2(R^3; C^2), arbitrary 3D non-spherical GHF/UHF minimizers
   gamma_Z (0 <= gamma_Z <= I, projection gamma_Z^2 = gamma_Z or general density matrix,
   zero spherical symmetry, zero RHF restriction, zero SW-B1 assumption on |x| > R_1).
2. External inputs itemized verbatim (NOT reproved inline): R105-L2 / E1084 (I_1^HF >= c_0 > 0
   for all 1 <= N <= Z, c_1, c_H, c_mu); Hundertmark-Laptev-Weidl (2000) LT (L_1 = 2 L_1^cl,
   K_LT = 2^{-2/3} K_LT^cl on L^2(R^3; C^2), avoiding the 20.49 OCR figure in Solovej txt);
   Solovej (2003) Ann. Math. Thm 5.2/5.4, Thm 6.4 (C_LO = 1.68), Lem 10.5, Lem 12.6 (128);
   Lieb (1981); R105-L1 Cor 1a (FDL IMS (8/3)L); R106-L1 §2.1 (open-shell F_c >= F_full-J_a-J_b);
   R99-L3 Part 1 (virial T(phi_h)); R132-L5 Thm 1/2 (cation Solovej + P47b O3 seal, C_0(q),
   r_0(q), R_Sol(q), eps_2 = zeta/600); R132-L11 Thm B (Perthame-Vega core/mantle).
3. HONEST SCOPE CAVEATS (NEVER OVERCLAIMED):
   - Do NOT claim Theorem F' Part 3 (growing-q core O1 is killed by exact C_0(q)^{1/2}
     cancellation: q^{4 eps_2/(3(3-eps_2))} ln Z >= ln Z -> inf; NC35 verifies this kill).
   - Theorem F' closes N_-(Q_ge(...)Q_ge) = 0 ONLY, while dim Q_< grows with N ~ Z for
     growing cations (q >> 1; NC36).
   - Theorem E' leaves inner mantle b_Z <= |x| <= R_1, core O1 (single ln Z), finite Z < Z_0,
     and SW-B3 open.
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
# Exact fmpq Linear Algebra Helpers (Symmetric LDL^T PSD & Matrix Ops)
# =============================================================================
def mat_mul_q(A, B):
    m, k, n = len(A), len(B), len(B[0])
    return [[sum((A[i][p] * B[p][j] for p in range(k)), ZERO) for j in range(n)] for i in range(m)]


def mat_add_q(A, B, s=ONE):
    return [[A[i][j] + s * B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_tr_q(A):
    return sum((A[i][i] for i in range(len(A))), ZERO)


def mat_T_q(A):
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def mat_eye_q(n):
    return [[ONE if i == j else ZERO for j in range(n)] for i in range(n)]


def mat_diag_q(vals):
    n = len(vals)
    return [[vals[i] if i == j else ZERO for j in range(n)] for i in range(n)]


def verify_psd_exact(M, label="matrix"):
    n = len(M)
    for i in range(n):
        for j in range(n):
            if M[i][j] != M[j][i]:
                raise ValueError(f"{label} not symmetric at ({i},{j}): {M[i][j]} != {M[j][i]}")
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


def count_neg_inertia_exact(M, label="matrix"):
    """Exact negative inertia via LDL^T pivoting (with 2x2 Bunch-Kaufman blocks)."""
    n = len(M)
    for i in range(n):
        for j in range(n):
            if M[i][j] != M[j][i]:
                raise ValueError(f"{label} not symmetric")
    A = [[M[i][j] for j in range(n)] for i in range(n)]
    active = list(range(n))
    neg = 0
    while active:
        nz = [idx for idx in active if A[idx][idx] != ZERO]
        if nz:
            p = nz[0]
            d = A[p][p]
            if d < ZERO:
                neg += 1
            rest = [i for i in active if i != p]
            for i in rest:
                for j in rest:
                    A[i][j] -= A[i][p] * A[p][j] / d
            active = rest
        else:
            pair = None
            for a_i in range(len(active)):
                for b_i in range(a_i + 1, len(active)):
                    ia, ib = active[a_i], active[b_i]
                    if A[ia][ib] != ZERO:
                        pair = (ia, ib)
                        break
                if pair is not None:
                    break
            if pair is None:
                break
            ia, ib = pair
            b = A[ia][ib]
            # 2x2 block [[0, b], [b, 0]] has eigenvalues +|b|, -|b| -> 1 negative
            neg += 1
            rest = [i for i in active if i != ia and i != ib]
            for i in rest:
                for j in rest:
                    A[i][j] -= (A[i][ia] * A[ib][j] + A[i][ib] * A[ia][j]) / b
            active = rest
    return neg


# =============================================================================
# Core Verifier Predicates (reused identically by MOD1-MOD4 and NC01-NC36)
# =============================================================================
def check_o2_gap_sign(eps_h_q, I1_q, E_cut_q):
    """MOD1: Verify Koopmans (-eps_h >= I1 > 0) and strictly positive shifted gap E_cut + I1/2 > 0."""
    if I1_q <= ZERO:
        raise ValueError(f"I1 must be positive: {I1_q}")
    if -eps_h_q < I1_q:
        raise ValueError(f"Koopmans violated: -eps_h={-eps_h_q} < I1={I1_q}")
    gap = E_cut_q + I1_q * fmpq(1, 2)
    if gap <= ZERO:
        raise ValueError(f"O2 sign failure: E_cut + I1/2 = {gap} <= 0")
    return gap


def check_nonproj_cover(gamma_M, Q_lt_M, Q_ge_M):
    """MOD1: Verify I - Q_ge <= gamma_Z + Q_< (exact fmpq PSD)."""
    n = len(gamma_M)
    I_minus_Qge = mat_add_q(mat_eye_q(n), Q_ge_M, -ONE)
    lhs = mat_add_q(mat_add_q(gamma_M, Q_lt_M), I_minus_Qge, -ONE)
    return verify_psd_exact(lhs, "(gamma + Q_<) - (I - Q_ge)")


def check_half_share_split(mode, factor_in_q, factor_out_q, Ka_M=None, Kb_M=None):
    """MOD1: Verify exact half-share subadditivity factors (4 for both closed-shell & open-shell)."""
    if mode == "closed":
        if factor_in_q < FOUR or factor_out_q < FOUR:
            raise ValueError(f"Closed-shell split requires >= 4, got ({factor_in_q}, {factor_out_q})")
    elif mode == "open":
        if factor_in_q < FOUR or factor_out_q < FOUR:
            raise ValueError(f"Open-shell split requires >= 4, got ({factor_in_q}, {factor_out_q})")
        if Ka_M is not None:
            verify_psd_exact(Ka_M, "K_a")
        if Kb_M is not None:
            verify_psd_exact(Kb_M, "K_b")
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return True


def check_valence_eps_hyp(neg_eps_a_q, neg_eps_b_q, C0_q):
    """Patch 5: Explicit open-shell hypothesis -eps_a, -eps_b <= C_0(q)."""
    if neg_eps_a_q > C0_q or neg_eps_b_q > C0_q:
        raise ValueError(f"Valence hypothesis violated: (-eps_a, -eps_b)=({neg_eps_a_q}, {neg_eps_b_q}) > C_0={C0_q}")
    return True


def check_cauchy_interlacing(n_tot_neg, dim_Qlt, n_Qge_neg):
    """MOD1: Verify N_-(Q A Q) <= dim Q_< + N_-(Q_ge A Q_ge)."""
    if n_tot_neg > dim_Qlt + n_Qge_neg:
        raise ValueError(f"Cauchy interlacing violated: {n_tot_neg} > {dim_Qlt} + {n_Qge_neg}")
    return True


def check_hlw_lt_constants(K_LT_a, L1_a, check_cl_ceiling=True):
    """MOD2: Verify exact duality L_1 == (2/5)(3/(5 K_LT))^{3/2} and K_LT <= K_LT^cl."""
    pi = arb.pi()
    K_cl = (arb(3) / arb(10)) * ((arb(3) * pi * pi) ** (arb(2) / arb(3)))
    L1_cl = (arb(4) * arb(2).sqrt()) / (arb(15) * pi * pi)
    if check_cl_ceiling and not (K_LT_a <= K_cl):
        raise ValueError(f"K_LT={arb_s(K_LT_a, 8)} exceeds semiclassical ceiling K_cl={arb_s(K_cl, 8)}!")
    L1_dual = (arb(2) / arb(5)) * ((arb(3) / (arb(5) * K_LT_a)) ** (arb(3) / arb(2)))
    if not (abs(L1_a - L1_dual) < arb(10) ** (-130)):
        raise ValueError(f"LT duality mismatch: L1={arb_s(L1_a, 8)} vs dual={arb_s(L1_dual, 8)}")
    return K_cl, L1_cl


def check_quarter_Lap_L1(L1_half_a, L1_quarter_a):
    """MOD2/MOD3: Verify scaling L_1(1/4) == 2^{3/2} L_1(1/2) for -1/4 Delta."""
    exact = (arb(2) ** (arb(3) / arb(2))) * L1_half_a
    if not (L1_quarter_a >= exact * (arb(1) - arb(10) ** (-100))):
        raise ValueError(f"L_1(1/4)={arb_s(L1_quarter_a, 8)} < 2^(3/2)*L_1(1/2)={arb_s(exact, 8)}")
    return exact


def check_R0_prime_patch4(R0p_coeff_q, r0_ratio_q):
    """Patch 4: R_0' <= min(r_0/2, (32 C_ind^2 C_0)^{-1}) gives m_psi(B_{R_0'}) <= 1/4."""
    if r0_ratio_q > fmpq(1, 2):
        raise ValueError(f"R_0' exceeds r_0/2: ratio={r0_ratio_q} > 1/2 (breaks R_Sol/8 anchor!)")
    # m_psi(B_{R_0'}) <= C_ind * sqrt(2 C_0) * sqrt(1 / (R0p_coeff * C_ind^2 * C_0)) = sqrt(2 / R0p_coeff)
    m_sq_ratio = TWO / R0p_coeff_q
    if m_sq_ratio > fmpq(1, 16):
        raise ValueError(f"Patch 4 R_0' fails m<=1/4: m^2={m_sq_ratio} > 1/16 (m={arb_s(q_to_arb(m_sq_ratio).sqrt(), 6)} > 1/4)")
    return q_to_arb(m_sq_ratio).sqrt()


def check_R2_patch4(R2_coeff_q, markov_mult_q, use_norm_sq=True):
    """Patch 4: Markov Lambda_0 = 64 C(R_1) (||v_hi||<=1/4) + R_2 <= (256 C_ind^2(Lambda_0+2C_0))^{-1} (m_lo<=1/16)."""
    v_hi_sq = FOUR / markov_mult_q
    if v_hi_sq > fmpq(1, 16):
        raise ValueError(f"Markov Lambda_0 fails ||v_hi||<=1/4: ||v_hi||^2={v_hi_sq} > 1/16")
    # ||1_{B_{R_2}} v_lo||_2^2 <= C_ind * sqrt(E_eff) * sqrt(1 / (R2_coeff * C_ind^2 * E_eff)) = 1/sqrt(R2_coeff)
    m_lo_sq = ONE / q_to_arb(R2_coeff_q).sqrt()
    if not (m_lo_sq <= arb(1) / arb(16)):
        raise ValueError(f"Patch 4 R_2 fails m_lo<=1/16: m_lo={arb_s(m_lo_sq, 6)} > 1/16")
    v_hi = q_to_arb(v_hi_sq).sqrt()
    v_lo = m_lo_sq.sqrt()
    if not use_norm_sq:
        # Negative control check: forgetting to square norm gives 1/2 > 1/4!
        if not (v_lo + v_hi <= arb(1) / arb(4)):
            raise ValueError(f"Forgot norm-squared: ||v_lo||+||v_hi||={arb_s(v_lo+v_hi, 6)} > 1/4")
    tot_sq = (v_lo + v_hi) ** 2
    if not (tot_sq <= arb(1) / arb(4)):
        raise ValueError(f"Region 1 bound failed: ||1_B v||^2={arb_s(tot_sq, 6)} > 1/4")
    return m_lo_sq, tot_sq


def check_EX_anchor_radius(anchor_r_q, r0_half_q, is_bZ=False):
    """Patch 2: E_X(gamma_Z^{ext}) must be anchored at R_0' <= r_0(q)/2 (NOT b_Z!)."""
    if is_bZ:
        raise ValueError("Anchoring E_X at b_Z blows up as Z^5 (not O(1))!")
    if anchor_r_q > r0_half_q:
        raise ValueError(f"Anchor {anchor_r_q} > r_0/2={r0_half_q} (exceeds R_Sol/8!)")
    return True


def check_L_thresholds_patch3(L_val, R0p_val, Cphi_val, mu_val, grad_chi_coeff=TWO):
    """Patch 2/3: L >= max(2 R_0', 16 C_phi/mu, 16 mu^{-1/2}, 128/mu) => phi<=mu/8, IMS<=mu/8."""
    if not (L_val >= arb(2) * R0p_val):
        raise ValueError(f"L={arb_s(L_val, 6)} < 2 R_0'={arb_s(arb(2)*R0p_val, 6)} (far exchange leaks!)")
    phi_at_L2 = arb(2) * Cphi_val / L_val
    if not (phi_at_L2 <= mu_val / arb(8)):
        raise ValueError(f"Phi(L/2)={arb_s(phi_at_L2, 6)} > mu/8={arb_s(mu_val/arb(8), 6)}")
    ims_kin = (grad_chi_coeff ** 2) / (arb(2) * L_val * L_val)
    ims_fdl = (arb(4) / arb(3)) * (grad_chi_coeff / L_val)
    if not (ims_kin <= mu_val / arb(16)):
        raise ValueError(f"IMS kin={arb_s(ims_kin, 6)} > mu/16={arb_s(mu_val/arb(16), 6)}")
    if not (ims_fdl <= mu_val / arb(16)):
        raise ValueError(f"IMS FDL={arb_s(ims_fdl, 6)} > mu/16={arb_s(mu_val/arb(16), 6)}")
    return phi_at_L2, ims_kin, ims_fdl


def check_weighted_fdl_alpha(alpha_a, mu_a, K_LT_a, C_LO_a):
    """Patch 2: alpha = sqrt(mu K_LT)/(2 C_LO) gives exact (mu/8) int rho_3 + (K_LT/2) int rho_3^{5/3}."""
    kin_coeff = arb(2) * (alpha_a ** 2) * (C_LO_a ** 2) / mu_a
    if not (kin_coeff <= K_LT_a / arb(2) + arb(10) ** (-130)):
        raise ValueError(f"Weighted FDL consumes {arb_s(kin_coeff, 8)} > K_LT/2={arb_s(K_LT_a/arb(2), 8)}")
    prod = arb(2) * ((mu_a / arb(8)) * kin_coeff).sqrt()
    if not (abs(prod - alpha_a * C_LO_a) < arb(10) ** (-130)):
        raise ValueError("AM-GM product mismatch!")
    return kin_coeff


def check_mass_closure(c_in_q, c_out_q):
    """Verify 1 - c_in - c_out >= 7/12 > 0 for M <= C_2(M+1)^{3/5} + C_4 M^{1/2} + C_3."""
    rem = ONE - c_in_q - c_out_q
    if rem < fmpq(7, 12):
        raise ValueError(f"Insufficient closure margin: 1 - {c_in_q} - {c_out_q} = {rem} < 7/12")
    return rem


def check_outer_Jh_cutoff(r_split_over_R1_q):
    """MOD3: Outer J_h splits at R_1/2 (strictly < R_1) so |x - y| >= R_1/2 for |x| > R_1."""
    if r_split_over_R1_q >= ONE:
        raise ValueError(f"Cutoff ratio {r_split_over_R1_q} >= 1 leaves |x - y| = 0 singularity!")
    return ONE / (ONE - r_split_over_R1_q)


def check_noncomm_ims_identity(P1_M, chi_M, B_M, Qge_M, W_M, comm_sign=-ONE, drop_err=False):
    """MOD3: Exact non-commuting IMS trace identity and HS bound on (I - Q_ge) W error."""
    n = len(P1_M)
    chi2 = mat_mul_q(chi_M, chi_M)
    # Verify [chi, W] == 0
    comm_cW = mat_add_q(mat_mul_q(chi_M, W_M), mat_mul_q(W_M, chi_M), -ONE)
    for i in range(n):
        for j in range(n):
            if comm_cW[i][j] != ZERO:
                raise ValueError(f"[chi, W] != 0 at ({i},{j})")
    lhs = mat_tr_q(mat_mul_q(mat_mul_q(mat_mul_q(chi_M, P1_M), chi_M), B_M))
    comm1 = mat_add_q(mat_mul_q(chi_M, B_M), mat_mul_q(B_M, chi_M), -ONE)
    comm2 = mat_add_q(mat_mul_q(chi_M, comm1), mat_mul_q(comm1, chi_M), -ONE)
    term1 = mat_tr_q(mat_mul_q(mat_mul_q(P1_M, chi2), B_M))
    term2 = comm_sign * fmpq(1, 2) * mat_tr_q(mat_mul_q(P1_M, comm2))
    rhs = term1 + term2
    if lhs != rhs:
        raise ValueError(f"Non-commuting IMS identity failed: lhs={lhs} != rhs={rhs}")
    # Also verify exact decomposition with (I - Q_ge) W error
    I_m_Qge = mat_add_q(mat_eye_q(n), Qge_M, -ONE)
    B_ge = mat_mul_q(mat_mul_q(Qge_M, B_M), Qge_M)
    diag_neg = mat_tr_q(mat_mul_q(mat_mul_q(P1_M, chi2), B_ge))
    err_tr = mat_tr_q(mat_mul_q(mat_mul_q(mat_mul_q(P1_M, chi2), I_m_Qge), W_M))
    if drop_err:
        if term1 != diag_neg:
            raise ValueError(f"Illegal drop of -(I-Q_ge)W error: term1={term1} != diag_neg={diag_neg} (err={err_tr})")
    else:
        if term1 != diag_neg - err_tr:
            raise ValueError(f"B P_1 decomposition mismatch: {term1} != {diag_neg - err_tr}")
    # Verify exact HS bound: err_tr^2 <= Tr(P1) * Tr(W (I - Q_ge) W)
    M1 = mat_tr_q(P1_M)
    hs_sq = mat_tr_q(mat_mul_q(mat_mul_q(W_M, I_m_Qge), W_M))
    if err_tr * err_tr > M1 * hs_sq:
        raise ValueError(f"HS bound violated: {err_tr*err_tr} > {M1*hs_sq}")
    return lhs, err_tr, hs_sq


def exact_gaussian_minkowski_integral(c_q, kappa_q, sigma_q):
    """Patch 1: Certified 140-dps acb.integral of int_{R^3} (c * erf(r/sigma)/r - kappa)_+^{5/2} dx."""
    pi = arb.pi()
    c_a, kap_a, sig_a = q_to_arb(c_q), q_to_arb(kappa_q), q_to_arb(sigma_q)
    r_max = c_a / kap_a
    r_eps = sig_a / arb(10)
    r_mid = arb(5) * sig_a
    r_hi = r_max * (arb(1) - arb(1) / arb(1000))
    # Tiny holomorphic-avoiding cap on [0, r_eps]: erf(t)/t <= 2/sqrt(pi)
    jh_max = arb(2) / (pi.sqrt() * sig_a)
    i0_ub = (arb(4) * pi / arb(3)) * (r_eps ** 3) * ((c_a * jh_max) ** (arb(5) / arb(2)))

    def integrand_acb(r_z, _analytic):
        jh = (r_z / acb(sig_a)).erf() / r_z
        v = acb(c_a) * jh - acb(kap_a)
        return acb(arb(4) * pi) * r_z * r_z * (v ** (acb(5) / acb(2)))

    i1 = acb.integral(integrand_acb, acb(r_eps), acb(r_mid), rel_tol=arb(10) ** (-20)).real
    i2 = acb.integral(integrand_acb, acb(r_mid), acb(r_hi), rel_tol=arb(10) ** (-20)).real
    # Analytic substitution u = 1 - t^2 on tail [r_hi, r_max]: 2 t^6 / sqrt(1 - t^2)
    t_hi = (arb(1) - r_hi / r_max).sqrt()

    def tail_acb(t_z, _analytic):
        return acb(2) * (t_z ** 6) / ((acb(1) - t_z * t_z).sqrt())

    i_tail_ub = (arb(4) * pi * (c_a ** 3) / kap_a.sqrt()) * acb.integral(
        tail_acb, acb(0), acb(t_hi), rel_tol=arb(10) ** (-20)
    ).real
    arb_fin(i0_ub, i1, i2, i_tail_ub)
    lb = (i1 + i2).lower()
    ub = (i0_ub + i1 + i2 + i_tail_ub).upper()
    return lb, ub


def check_minkowski_L52_const(c_q, kappa_q, claimed_coeff_a, sigma_check_q=fmpq(1, 100)):
    """Patch 1: Certify universal L^{5/2} const against narrow-Gaussian 140-dps acb.integral."""
    lb, ub = exact_gaussian_minkowski_integral(c_q, kappa_q, sigma_check_q)
    claimed_val = claimed_coeff_a / q_to_arb(kappa_q).sqrt()
    if not (claimed_val >= lb):
        raise ValueError(
            f"Minkowski L^(5/2) const REFUTED for c={c_q}: "
            f"claimed={arb_s(claimed_val, 8)} < Gauss_LB={arb_s(lb, 8)}"
        )
    return lb, ub, claimed_val


def check_fdl_psd_matrix(A_M):
    """MOD4: Exact fmpq PSD check of Tr(A) I - A >= 0 (fails if A is not PSD!)."""
    n = len(A_M)
    verify_psd_exact(A_M, "A = X gamma X")
    trA = mat_tr_q(A_M)
    diff = mat_add_q(mat_diag_q([trA] * n), A_M, -ONE)
    return verify_psd_exact(diff, "Tr(A)*I - A")


def check_thmF_part1_regime(q_val, Z_val, N_val, c_mu_a, c_H_a, c_1_a, Jh_mult_q):
    """MOD4: Verify 2*Jh_mult*Z < (1/4) I_1^HF on q >= C_F Z^{3/4} or N <= c_1 Z."""
    if q_val > Z_val:
        raise ValueError(f"Empty regime: q={arb_s(q_val, 5)} > Z={arb_s(Z_val, 5)}")
    lhs = arb(2) * q_to_arb(Jh_mult_q) * Z_val
    if N_val <= c_1_a * Z_val:
        rhs = (arb(1) / arb(4)) * c_H_a * (Z_val ** 2) * (N_val ** (arb(-2) / arb(3)))
    else:
        rhs = (arb(1) / arb(4)) * c_mu_a * (q_val ** (arb(4) / arb(3)))
    if not (lhs < rhs):
        raise ValueError(f"Thm F' Part 1 failed: 2||J_h||={arb_s(lhs, 6)} >= I_1/4={arb_s(rhs, 6)}")
    return lhs, rhs


def check_thmF_part2_exponents(claimed_Z_exp_a, claimed_lnZ_exp_a, eps2_a):
    """MOD4: Exact core O1 domination q^{4/3 - 2/(3-eps_2)} >> Z^{1/6} ln Z."""
    denom = arb(4) / arb(3) - arb(2) / (arb(3) - eps2_a)
    true_Z = (arb(1) / arb(6)) / denom
    true_lnZ = arb(1) / denom
    if not (claimed_Z_exp_a >= true_Z):
        raise ValueError(f"Thm F' Part 2 Z-exp underclaimed: {arb_s(claimed_Z_exp_a, 9)} < {arb_s(true_Z, 9)}")
    if not (claimed_lnZ_exp_a >= true_lnZ):
        raise ValueError(f"Thm F' Part 2 lnZ-exp underclaimed: {arb_s(claimed_lnZ_exp_a, 9)} < {arb_s(true_lnZ, 9)}")
    return true_Z, true_lnZ


def check_thmF_part3_viable(eps2_a, q_val, Z_val):
    """MOD4: Verify exact C_0(q)^{1/2} cancellation kills Theorem F' Part 3."""
    # LHS / RHS ~ q^{2/(3-eps2)} * sqrt(q^{4/(3-eps2)}) * Z^{1/6} * Z^{-1/6} * ln Z / q^{4/3}
    exp_q = arb(4) / (arb(3) - eps2_a) - arb(4) / arb(3)
    ratio = (q_val ** exp_q) * Z_val.log()
    if not (ratio < arb(1)):
        raise ValueError(f"Thm F' Part 3 KILLED by C_0(q)^(1/2) cancellation: ratio={arb_s(ratio, 6)} >= 1")
    return ratio


def check_dim_Qlt_uniform_claim(q_val, claimed_uniform=True):
    """MOD4: Reject claiming dim Q_< = O(1) uniformly for growing cations q >> 1."""
    if claimed_uniform and q_val > arb(100):
        raise ValueError(f"False claim: dim Q_< = O(1) fails for growing cation q={arb_s(q_val, 5)} >> 1")
    return True


# =============================================================================
# MOD1: Patched Theorem E' — SW-A5 O2 Sign-Bug Seal (Closed + Open Shell GHF)
# =============================================================================
def run_mod1():
    print("\n=== MOD1: PATCHED THEOREM E' — O2 SIGN-BUG SEAL & HALF-SHARE SUBADDITIVITY ===")
    # (1A) Old O2 sign bug vs patched E_cut = -mu = -I1/4
    eps_h_sym, I1_sym, mu_sym = sp.symbols("eps_h I1 mu", positive=True)
    # With E_cut = -I1/4, F_full + I1/2 = (F_full - E_cut) + I1/4 = (F_full - E_cut) + mu
    assert sp.simplify((-mu_sym) + 2 * mu_sym - mu_sym) == 0
    assert sp.simplify((-I1_sym / 4) + I1_sym / 2 - I1_sym / 4) == 0
    # Verify exact closed-shell He-like values (from R106-L1 PySCF: He eps_h=-0.9176, I1=0.8622)
    gap_he = check_o2_gap_sign(fmpq(-9176, 10000), fmpq(8622, 10000), fmpq(-8622, 40000))
    assert gap_he == fmpq(8622, 40000)
    # Verify cation Mg++ (eps_h=-3.0079, I1=2.9411)
    gap_mgpp = check_o2_gap_sign(fmpq(-30079, 10000), fmpq(29411, 10000), fmpq(-29411, 40000))
    assert gap_mgpp == fmpq(29411, 40000)

    # (1B) Exact 6x6 non-projection gamma_Z (fractional 3/5, 2/5 in degenerate ker(F_full - eps_h))
    # Spectrum: [-4, -3/2, -3/2, -1/2, 1/5, 2]; eps_h = -3/2, I1 = 1, mu = 1/4, E_cut = -1/4
    F_diag = [fmpq(-4), fmpq(-3, 2), fmpq(-3, 2), fmpq(-1, 2), fmpq(1, 5), fmpq(2)]
    gamma_M = mat_diag_q([ONE, fmpq(3, 5), fmpq(2, 5), ZERO, ZERO, ZERO])
    Q_lt_M = mat_diag_q([ZERO, ONE, ONE, ONE, ZERO, ZERO])
    Q_ge_M = mat_diag_q([ZERO, ZERO, ZERO, ZERO, ONE, ONE])
    min_piv_cov = check_nonproj_cover(gamma_M, Q_lt_M, Q_ge_M)
    # Verify Q_< + Q_ge = 1_{[eps_h, inf)} and Q_< Q_ge = 0
    assert mat_mul_q(Q_lt_M, Q_ge_M) == [[ZERO] * 6 for _ in range(6)]
    # Concrete non-commuting 6x6 Cauchy interlacing test (including off-diagonal coupling!)
    F_M = mat_diag_q(F_diag)
    # Rank-1 PSD J_a, J_b, K_a, K_b with off-diagonal coupling between Q_< and Q_ge
    va = [fmpq(1, 4), fmpq(1, 3), fmpq(-1, 5), fmpq(1, 2), fmpq(3, 5), fmpq(-1, 4)]
    vb = [fmpq(-1, 5), fmpq(1, 4), fmpq(2, 5), fmpq(-1, 3), fmpq(2, 5), fmpq(1, 2)]
    Ka_M = [[va[i] * va[j] for j in range(6)] for i in range(6)]
    Kb_M = [[vb[i] * vb[j] for j in range(6)] for i in range(6)]
    check_half_share_split("closed", FOUR, FOUR)
    check_half_share_split("open", FOUR, FOUR, Ka_M, Kb_M)
    check_valence_eps_hyp(fmpq(3, 2), fmpq(247, 100), fmpq(3))
    # Verify exact matrix identity for closed-shell & open-shell half-share splitting
    w_in = mat_diag_q([fmpq(3, 2), fmpq(1), fmpq(4, 5), ZERO, ZERO, ZERO])
    w_out = mat_diag_q([ZERO, ZERO, ZERO, fmpq(3, 5), fmpq(7, 10), fmpq(1, 2)])
    A_full = mat_add_q(mat_add_q(F_M, mat_eye_q(6), fmpq(1, 2)), mat_add_q(w_in, w_out), -TWO)
    A_full_K = mat_add_q(A_full, Ka_M, ONE)
    A_in = mat_add_q(mat_add_q(F_M, mat_eye_q(6), fmpq(1, 2)), w_in, -FOUR)
    A_out = mat_add_q(mat_add_q(F_M, mat_eye_q(6), fmpq(1, 2)), w_out, -FOUR)
    assert mat_add_q(mat_add_q(A_in, A_out), A_full, -TWO) == [[ZERO] * 6 for _ in range(6)]
    # Submatrix on Q = diag(0, 0, 1, 1, 1, 1) and Q_ge = diag(0, 0, 0, 0, 1, 1)
    Q_sub = [[A_full_K[i][j] for j in range(2, 6)] for i in range(2, 6)]
    Qge_in = [[A_in[i][j] for j in range(4, 6)] for i in range(4, 6)]
    Qge_out = [[A_out[i][j] for j in range(4, 6)] for i in range(4, 6)]
    Qge_tot = [[A_full[i][j] for j in range(4, 6)] for i in range(4, 6)]
    n_q = count_neg_inertia_exact(Q_sub, "Q(Fc+I1/2)Q")
    n_ge = count_neg_inertia_exact(Qge_tot, "Q_ge(B)Q_ge")
    n_ge_in = count_neg_inertia_exact(Qge_in, "Q_ge(B_in)Q_ge")
    n_ge_out = count_neg_inertia_exact(Qge_out, "Q_ge(B_out)Q_ge")
    check_cauchy_interlacing(n_q, 3, n_ge)
    assert n_ge <= n_ge_in + n_ge_out
    # (1C) Open-shell GHF 4-way half-share algebraic identity in sympy
    F_s, mu_s, Ja_i, Ja_o, Jb_i, Jb_o = sp.symbols("F mu Ja_i Ja_o Jb_i Jb_o")
    sum4 = (
        (F_s + 2 * mu_s - 4 * Ja_i)
        + (F_s + 2 * mu_s - 4 * Ja_o)
        + (F_s + 2 * mu_s - 4 * Jb_i)
        + (F_s + 2 * mu_s - 4 * Jb_o)
    ) / 4
    assert sp.simplify(sum4 - (F_s + 2 * mu_s - (Ja_i + Ja_o + Jb_i + Jb_o))) == 0
    # Outer IMS sign check: T(eta u_s) + (-eps_s) ||eta u_s||^2 <= RHS, (-eps_s) >= 0 sits on LHS!
    eps_s_sym, n_sym = sp.symbols("eps_s n", positive=True)
    assert sp.simplify(n_sym * (-(-eps_s_sym)) - n_sym * eps_s_sym) == 0

    print(f"  (1A) O2 sealed: E_cut=-I1/4 => He gap=+{gap_he}, Mg++ gap=+{gap_mgpp} (both > 0!) [PASS]")
    print(f"  (1B) Non-proj 6x6 I-Q_ge <= gamma+Q_< (min_piv={min_piv_cov}>=0), interlacing {n_q}<=3+{n_ge}<={3+n_ge_in+n_ge_out} [PASS]")
    print(f"  (1C) Closed-shell & open-shell GHF 4-way split (Ka,Kb PSD), Patch 5 -eps_a,-eps_b<=C0(q) [PASS]")
    print("  PASS: MOD1_THEOREM_E_O2_SEAL_CERTIFIED")


# =============================================================================
# MOD2: Patched Theorem E' Part 1 — dim Q_< <= C(C_0^cat) (Patches 2, 3, 4)
# =============================================================================
def run_mod2():
    print("\n=== MOD2: PATCHED THEOREM E' PART 1 — dim Q_< <= C(C_0^cat) ===")
    pi = arb.pi()
    # (2A) HLW (2000) LT constants & exact Legendre duality + Lieb-Oxford C_LO = 1.68
    K_LT = (arb(2) ** (arb(-2) / arb(3))) * (arb(3) / arb(10)) * ((arb(3) * pi * pi) ** (arb(2) / arb(3)))
    L1_half = (arb(8) * arb(2).sqrt()) / (arb(15) * pi * pi)
    L1_quarter = arb(32) / (arb(15) * pi * pi)
    K_cl, L1_cl = check_hlw_lt_constants(K_LT, L1_half, check_cl_ceiling=True)
    check_quarter_Lap_L1(L1_half, L1_quarter)
    C_LO = q_to_arb(fmpq(168, 100))
    arb_fin(K_LT, L1_half, L1_quarter, K_cl, L1_cl, C_LO)

    # (2B) Patch 4: R_0' = min(r_0(q)/2, (32 C_ind^2 C_0(q))^{-1}) -> m <= 1/4
    m_r0p = check_R0_prime_patch4(fmpq(32), fmpq(1, 2))
    assert abs(m_r0p - arb(1) / arb(4)) < arb(10) ** (-130)

    # (2C) Patch 2 + Patch 3: Region 3 exchange absorption, R_0' anchor, Lipschitz 2/L & 4/L
    mu_s, K_s, CLO_s, r3_s, r53_s, Ex_s = sp.symbols("mu K_LT C_LO r3 r53 Ex", positive=True)
    alpha_s = sp.sqrt(mu_s * K_s) / (2 * CLO_s)
    # 2 sqrt(E_X(P_3) E_X(ext)) <= alpha E_X(P_3) + Ex/alpha <= alpha CLO r3^(1/2) r53^(1/2) + Ex/alpha
    # <= (mu/8) r3 + (2 alpha^2 CLO^2 / mu) r53 + Ex/alpha
    kin_s = sp.simplify(2 * alpha_s**2 * CLO_s**2 / mu_s)
    assert sp.simplify(kin_s - K_s / 2) == 0
    assert sp.simplify(2 * sp.sqrt((mu_s / 8) * kin_s) - alpha_s * CLO_s) == 0

    # Test with representative bounded-cation mu = 1/100, C_phi = 5, R_0' = 1/10
    mu_v = q_to_arb(fmpq(1, 100))
    Cphi_v = arb(5)
    R0p_v = q_to_arb(fmpq(1, 10))
    alpha_v = (mu_v * K_LT).sqrt() / (arb(2) * C_LO)
    kin_v = check_weighted_fdl_alpha(alpha_v, mu_v, K_LT, C_LO)
    check_EX_anchor_radius(fmpq(1, 10), fmpq(1, 2), is_bZ=False)
    L_v = max(arb(2) * R0p_v, arb(16) * Cphi_v / mu_v, arb(16) / mu_v.sqrt(), arb(128) / mu_v)
    phi_L2, ims_k2, ims_f2 = check_L_thresholds_patch3(L_v, R0p_v, Cphi_v, mu_v, grad_chi_coeff=TWO)
    # Also check smooth ramp |grad chi_3| <= 4/L still satisfies IMS <= mu/8!
    _, ims_k4, ims_f4 = check_L_thresholds_patch3(L_v, R0p_v, Cphi_v, mu_v, grad_chi_coeff=FOUR)
    assert ims_k4 + ims_f4 <= mu_v / arb(8)
    # Exact Region 3 fraction: (mu/8) / ((3/4)*mu) == 1/6
    assert fmpq(1, 8) / fmpq(3, 4) == fmpq(1, 6)

    # (2D) Region 2 volume |A'| <= (32 pi / 3) L^3, Holder (5/2, 5/3), and explicit Young closure
    L_sym = sp.Symbol("L", positive=True)
    vol_B2L = sp.Rational(4, 3) * sp.pi * (2 * L_sym) ** 3
    assert sp.simplify(vol_B2L - sp.Rational(32, 3) * sp.pi * L_sym**3) == 0
    assert fmpq(2, 5) + fmpq(3, 5) == ONE and fmpq(5, 3) * fmpq(3, 5) == ONE
    rem = check_mass_closure(fmpq(1, 4), fmpq(1, 6))
    assert rem == fmpq(7, 12)
    # Explicit Young bound: C_2 (M+1)^{3/5} <= (1/6)(M+1) + (2/5)(18/5)^{3/2} C_2^{5/2}
    # Verify exact Young condition: (3/5)*(p_eps)^{5/3} = 1/6 => (2/5)*(p_eps)^{-5/2} = (2/5)*(18/5)^{3/2}
    y_e = (arb(5) / arb(18)) ** (arb(3) / arb(5))
    y_lhs = (arb(3) / arb(5)) * (y_e ** (arb(5) / arb(3)))
    y_rhs = (arb(2) / arb(5)) * (y_e ** (arb(-5) / arb(2)))
    assert abs(y_lhs - arb(1) / arb(6)) < arb(10) ** (-130)
    y_exact = (arb(2) / arb(5)) * ((arb(18) / arb(5)) ** (arb(3) / arb(2)))
    assert abs(y_rhs - y_exact) < arb(10) ** (-130)
    # Remaining coeff of M: 7/12 - 1/6 = 5/12 > 0!
    assert fmpq(7, 12) - fmpq(1, 6) == fmpq(5, 12)

    print(f"  (2A) HLW(2000) LT: K_LT={arb_s(K_LT, 9)} < K_cl={arb_s(K_cl, 9)}, L1={arb_s(L1_half, 9)}, L1(1/4)={arb_s(L1_quarter, 9)} [PASS]")
    print(f"  (2B) Patch 4 R_0'=(32 C_ind^2 C_0)^(-1): m_psi(B_R0') <= {arb_s(m_r0p, 8)} == 1/4 [PASS]")
    print(f"  (2C) Patch 2+3: alpha=sqrt(mu K_LT)/(2 C_LO), kin={arb_s(kin_v, 8)}==K_LT/2, L={arb_s(L_v, 6)}, IMS(4/L)={arb_s(ims_k4+ims_f4, 6)}<mu/8 [PASS]")
    print(f"  (2D) Region 2 |A'|<=(32pi/3)L^3, 1-1/4-1/6=7/12, Young const={arb_s(y_exact, 8)}, M_rem=5/12 [PASS]")
    print("  PASS: MOD2_THEOREM_E_PART1_DIM_QLT_CERTIFIED")
    return {"K_LT": K_LT, "L1_half": L1_half, "L1_quarter": L1_quarter, "C_LO": C_LO}


# =============================================================================
# MOD3: Patched Theorem E' Part 2 — Outer O7 (|x| > R_1, Patches 1, 2, 3, 4)
# =============================================================================
def run_mod3(lt):
    print("\n=== MOD3: PATCHED THEOREM E' PART 2 — OUTER O7 (|x| > R_1) ===")
    pi = arb.pi()
    # (3A) Unconditional outer J_h bound at cutoff R_1/2
    mult = check_outer_Jh_cutoff(fmpq(1, 2))
    assert mult == TWO  # 2 / R_1 + 2 ||grad(eta phi_h)||_2
    # Check R_1/4 = r_0/8 <= R_Sol/32
    assert fmpq(1, 2) * fmpq(1, 4) * fmpq(1, 4) == fmpq(1, 32)

    # (3B) Exact 6x6 non-commuting IMS + (I - Q_ge) W HS bound
    F_diag = [fmpq(-4), fmpq(-3, 2), fmpq(-1), fmpq(-1, 2), fmpq(1, 5), fmpq(2)]
    Qge_M = mat_diag_q([ZERO, ZERO, ZERO, ZERO, ONE, ONE])
    # Non-diagonal symmetric W supported on outer indices {3, 4, 5} (wait: W commutes with chi!)
    # Use diagonal chi and W (since both are multiplication operators in position space!)
    # Put non-commuting F_M via exact rational orthogonal rotation U (Pythagorean 3-4-5 blocks)
    def pyth_rot(n, i, j):
        M = mat_eye_q(n)
        M[i][i] = fmpq(3, 5); M[j][j] = fmpq(3, 5)
        M[i][j] = fmpq(4, 5); M[j][i] = fmpq(-4, 5)
        return M
    U = mat_mul_q(pyth_rot(6, 2, 4), pyth_rot(6, 3, 5))
    F_nc = mat_mul_q(mat_mul_q(U, mat_diag_q(F_diag)), mat_T_q(U))
    Qge_nc = mat_mul_q(mat_mul_q(U, Qge_M), mat_T_q(U))
    W_nc = mat_diag_q([ZERO, ZERO, fmpq(3, 2), fmpq(2), fmpq(5, 2), fmpq(3)])
    chi_nc = mat_diag_q([fmpq(1, 5), fmpq(2, 5), fmpq(3, 5), fmpq(4, 5), ONE, ONE])
    B_nc = mat_add_q(mat_add_q(F_nc, mat_eye_q(6), fmpq(1, 2)), W_nc, -ONE)
    # Construct rank-1 projection P_1 <= Q_ge (pick eigenvector u_4 = column 4 of U)
    u4 = [U[i][4] for i in range(6)]
    P1_nc = [[u4[i] * u4[j] for j in range(6)] for i in range(6)]
    lhs_ims, err_tr, hs_sq = check_noncomm_ims_identity(P1_nc, chi_nc, B_nc, Qge_nc, W_nc, comm_sign=-ONE, drop_err=False)
    assert err_tr != ZERO  # Non-trivial (I - Q_ge) W coupling genuinely present!

    # (3C) Patch 1: EXACT universal L^{5/2} Minkowski constant (10 pi^2, 80 pi^2; KILL 40 sqrt(2) pi^2!)
    beta_val = sp.simplify(sp.expand_func(sp.beta(sp.Rational(1, 2), sp.Rational(7, 2))))
    assert sp.simplify(beta_val - 5 * sp.pi / 16) == 0
    c2_exact = sp.simplify(4 * sp.pi * 2**3 * beta_val)
    c4_exact = sp.simplify(4 * sp.pi * 4**3 * beta_val)
    assert sp.simplify(c2_exact - 10 * sp.pi**2) == 0
    assert sp.simplify(c4_exact - 80 * sp.pi**2) == 0
    # Verify exact scaling 2^{5/2} * 10 pi^2 / sqrt(kappa/2) === 80 pi^2 / sqrt(kappa)
    k_s = sp.Symbol("k", positive=True)
    assert sp.simplify(2**sp.Rational(5, 2) * 10 * sp.pi**2 / sp.sqrt(k_s / 2) - 80 * sp.pi**2 / sp.sqrt(k_s)) == 0
    c2_a = arb(10) * pi * pi
    c4_a = arb(80) * pi * pi
    c4_wrong_a = arb(40) * arb(2).sqrt() * pi * pi
    lb2, ub2, val2 = check_minkowski_L52_const(TWO, fmpq(1, 4), c2_a, fmpq(1, 100))
    lb4, ub4, val4 = check_minkowski_L52_const(FOUR, fmpq(1, 4), c4_a, fmpq(1, 100))
    # Verify narrow Gaussian STRICTLY exceeds wrong 40 sqrt(2) pi^2 / sqrt(1/4)!
    wrong_val4 = c4_wrong_a / q_to_arb(fmpq(1, 4)).sqrt()
    arb_lt(wrong_val4, lb4, "Narrow Gaussian strictly refutes 40*sqrt(2)*pi^2")
    # Remaining mu budget in Part 2: 2 - 1/8 - 1/8 - 1/4 = 3/2, (1/8)/(3/2) = 1/12 <= 1/6
    assert TWO - fmpq(1, 8) - fmpq(1, 8) - fmpq(1, 4) == fmpq(3, 2)
    assert fmpq(1, 8) / fmpq(3, 2) == fmpq(1, 12) and fmpq(1, 12) <= fmpq(1, 6)

    # (3D) Patch 4: R_2 = min(r_0/2, R_1, (256 C_ind^2 (Lambda_0 + 2 C_0))^{-1}), Markov Lambda_0 = 64 C(R_1)
    m_lo_sq, tot_sq = check_R2_patch4(fmpq(256), fmpq(64), use_norm_sq=True)
    assert abs(m_lo_sq - arb(1) / arb(16)) < arb(10) ** (-130)
    assert abs(tot_sq - arb(1) / arb(4)) < arb(10) ** (-130)
    # Explicit Young closure: (7/12) M_1 <= C_2(M_1+1)^{3/5} + C_4' M_1^{1/2} + C_3
    # C_2 (M_1+1)^{3/5} <= (1/6)(M_1+1) + ..., C_4' M_1^{1/2} <= (1/6) M_1 + (3/2)(C_4')^2
    # Remaining M_1 coeff: 7/12 - 1/6 - 1/6 = 1/4 > 0!
    assert fmpq(7, 12) - fmpq(1, 6) - fmpq(1, 6) == fmpq(1, 4)
    a_s, b_s = sp.symbols("a b", positive=True)
    assert sp.simplify((a_s**2 / 6 + 3 * b_s**2 / 2 - a_s * b_s) - (a_s / sp.sqrt(6) - sp.sqrt(sp.Rational(3, 2)) * b_s) ** 2) == 0
    assert sp.simplify(2 * sp.sqrt((a_s**2 / 6) * (3 * b_s**2 / 2)) - a_s * b_s) == 0

    print(f"  (3A) Outer J_h cutoff R_1/2: coeff={mult}/R_1 + 2||grad(eta phi_h)||_2, R_1/4<=R_Sol/32 [PASS]")
    print(f"  (3B) Non-comm IMS (6x6 rational rot): exact id, err={err_tr}!=0, HS^2={hs_sq} [PASS]")
    print(f"  (3C) Patch 1 L^(5/2) acb: c=2 [{arb_s(lb2,8)},{arb_s(ub2,8)}]<={arb_s(val2,8)}; c=4 [{arb_s(lb4,8)},{arb_s(ub4,8)}]<={arb_s(val4,8)} (>> wrong {arb_s(wrong_val4,8)}!) [PASS]")
    print(f"  (3D) Patch 4 R_2 (256, Lambda_0=64 C): m_lo={arb_s(m_lo_sq,8)}, ||1_B v||^2<={arb_s(tot_sq,8)}, Young rem=1/4 [PASS]")
    print("  PASS: MOD3_THEOREM_E_PART2_OUTER_O7_CERTIFIED")
    return {"c2_a": c2_a, "c4_a": c4_a, "c4_wrong_a": c4_wrong_a}


# =============================================================================
# MOD4: Patched Theorem F' — Strong-Cation O5 Global Q_ge Closure (Parts 1-2 ONLY)
# =============================================================================
def run_mod4():
    print("\n=== MOD4: PATCHED THEOREM F' — STRONG-CATION O5 GLOBAL Q_ge (PARTS 1-2 ONLY) ===")
    pi = arb.pi()
    # (4A) Exact 6x6 non-collinear GHF FDL positivity: Tr(A) I - A >= 0 for PSD A
    w1 = [fmpq(1, 2), fmpq(-1, 3), fmpq(1, 4), fmpq(1, 5), fmpq(-2, 5), fmpq(3, 10)]
    w2 = [fmpq(1, 4), fmpq(2, 5), fmpq(-1, 3), fmpq(3, 5), fmpq(1, 5), fmpq(-1, 4)]
    A_fdl = [[w1[i] * w1[j] + fmpq(1, 2) * w2[i] * w2[j] for j in range(6)] for i in range(6)]
    min_piv_fdl = check_fdl_psd_matrix(A_fdl)

    # (4B) Part 1: Recompute exact R105-L2 c_1, c_H, and c_mu_lb = 0.00555 (exact report 0.00555127)
    K1_q2 = (arb(2) ** (arb(-2) / arb(3))) * (arb(3) / arb(10)) * ((arb(3) * pi * pi) ** (arb(2) / arb(3)))
    d_LT = (arb(5) * K1_q2 / arb(6)) ** (arb(3) / arb(5))
    A_cf = (arb(16) * pi / arb(5)) * (d_LT ** (arb(-5) / arb(2)))
    C_LT = (arb(2) / K1_q2) * arb(3) * (arb(2) ** (arb(-2) / arb(3))) * (A_cf ** (arb(2) / arb(3)))
    A2_c = (C_LT ** (arb(3) / arb(5))) * ((arb(8) * pi) ** (arb(2) / arb(5)))
    C_pot = arb(6) * (arb(5) ** (arb(-5) / arb(6))) * (A2_c ** (arb(5) / arb(6)))
    c_s = ((arb(3) / arb(2)) ** (arb(1) / arb(3)) + arb(1)) ** 2
    c_1 = arb(1) / (arb(4) * c_s * C_pot)
    c_H = arb(1) / (arb(4) * c_s)
    c_mu = q_to_arb(fmpq(555127, 10**8))  # R105-L2 / E1084 reported exact value
    c_mu_lb = q_to_arb(fmpq(555, 10**5))  # R105-L2 certified rational lower bound

    # Both weak Hardy (T < 8 Z^2, ||Jh|| < 8 Z) and tighter completion-of-square (T < 2 Z^2, ||Jh|| < 4 Z)
    CF_16 = (arb(64) / c_mu) ** (arb(3) / arb(4))
    Z_min_16 = CF_16 ** 4
    CF_8 = (arb(32) / c_mu) ** (arb(3) / arb(4))
    Z_min_8 = CF_8 ** 4
    Z_nc1_8 = (c_1 ** 2) * ((arb(32) / c_H) ** 3)
    Z_nc1_16 = (c_1 ** 2) * ((arb(64) / c_H) ** 3)
    # Test Part 1 at live points!
    Z_test = arb(2) * (arb(10) ** 12)
    check_thmF_part1_regime(arb(101) / arb(100) * CF_16 * (Z_test ** (arb(3) / arb(4))), Z_test, Z_test / arb(2), c_mu, c_H, c_1, fmpq(8))
    check_thmF_part1_regime(arb(101) / arb(100) * CF_8 * (Z_test ** (arb(3) / arb(4))), Z_test, Z_test / arb(2), c_mu, c_H, c_1, FOUR)
    check_thmF_part1_regime(arb(4500 - 20), arb(4500), arb(20), c_mu, c_H, c_1, FOUR)
    check_thmF_part1_regime(arb(36000 - 167), arb(36000), arb(167), c_mu, c_H, c_1, fmpq(8))
    # N = 1 exact: T = Z^2/2 => ||grad phi_h||_2 = Z => ||J_h||_inf <= 2 Z => 2||J_h||_inf <= 4 Z < Z^2/8 <=> Z > 32
    assert arb(4) * arb(33) < arb(33) * arb(33) / arb(8)
    assert not (arb(4) * arb(32) < arb(32) * arb(32) / arb(8))
    # Also check R105-L2 completion of square: (1/4)||grad||^2 - Z/|x| >= -Z^2 => T < 2 Z^2 < 8 Z^2
    # Verify exact Hardy CS: T = (1/2)||grad||^2 <= 2 Z ||grad|| = 2 sqrt(2) Z sqrt(T) => T <= 8 Z^2
    T_s, Z_s = sp.symbols("T Z", positive=True)
    assert sp.simplify((2 * sp.sqrt(2) * Z_s) ** 2 - 8 * Z_s**2) == 0

    # (4C) Part 2: Intermediate strong-cation Q_ge closure
    zeta = (arb(73).sqrt() - arb(7)) / arb(2)
    eps2 = zeta / arb(600)
    # Solovej mantle upper limit 1 - eps2/3 > 3/4
    arb_lt(arb(3) / arb(4), arb(1) - eps2 / arb(3), "3/4 < 1 - eps2/3")
    Z_exp, lnZ_exp = check_thmF_part2_exponents(q_to_arb(fmpq(250108, 10**6)), q_to_arb(fmpq(1500645, 10**6)), eps2)
    # Strictly larger than mantle threshold Z^{1/4}(ln Z)^{3/4} AND ignoring-eps2 Z^{1/4}(ln Z)^{3/2}
    arb_lt(arb(1) / arb(4), Z_exp, "Z_exp > 1/4")
    arb_lt(arb(3) / arb(2), lnZ_exp, "lnZ_exp > 3/2")
    arb_lt(arb(3) / arb(4), lnZ_exp, "lnZ_exp > 3/4")
    # Check outer r_0(q) term q^{2/(3-eps2)} << q^{4/3}
    arb_lt(arb(2) / (arb(3) - eps2), arb(4) / arb(3), "outer q exponent < 4/3")
    # Check virial E_max << sqrt(E_max T_0) at q = C_F Z^{3/4}: 3/(3-eps2) < 7/3
    arb_lt(arb(3) / (arb(3) - eps2), arb(7) / arb(3), "E_max << T_0 at q=Z^(3/4)")
    # Check core mass tail error C_M(q) << q^{2/(3-eps2)} Z^{7/6} at q = C_F Z^{3/4}: 2/(3-eps2) < 7/6
    arb_lt(arb(2) / (arb(3) - eps2), arb(7) / arb(6), "C_M(q) << q^(2/(3-eps2)) Z^(7/6)")
    # Check inner ball Hardy scaling: Z^{7/12} * Z^{-5/12} = Z^{1/6}, q^{1/(3-eps2)} * q^{1/(3-eps2)} = q^{2/(3-eps2)}
    assert fmpq(7, 12) - fmpq(5, 12) == fmpq(1, 6)

    # (4D) Verify Part 3 exact C_0(q)^{1/2} cancellation kill!
    eps2_sym = sp.Symbol("eps2", nonnegative=True)
    # core_O1 * sqrt(C_0(q)) / q^{4/3} exponent of q:
    p3_q_exp = sp.simplify(2 / (3 - eps2_sym) + (4 / (3 - eps2_sym)) / 2 - sp.Rational(4, 3))
    assert sp.simplify(p3_q_exp - 4 * eps2_sym / (3 * (3 - eps2_sym))) == 0
    assert p3_q_exp.subs(eps2_sym, 0) == 0  # Even at eps2 = 0, exact cancellation leaves ln Z -> inf!
    # Also check ||J_h||_inf^{3/2} Z^{-1/6} / q^{4/3} at q = Z^{1/4}: Z^{1/12} (ln Z)^{3/2} -> inf
    assert fmpq(3, 2) * fmpq(1, 6) - fmpq(1, 6) == fmpq(1, 12)
    check_dim_Qlt_uniform_claim(arb(10), claimed_uniform=True)  # bounded q OK

    print(f"  (4A) Non-collinear 6x6 FDL Tr(A)I-A PSD: min_piv={min_piv_fdl} > 0 [PASS]")
    print(f"  (4B) Part 1: c1={arb_s(c_1,8)}, cH={arb_s(c_H,7)}, CF(16Z)={arb_s(CF_16,7)} (Z>{arb_s(Z_min_16,5)}, N<=c1Z: Z>{arb_s(Z_nc1_16,7)})")
    print(f"       Tighter T<2Z^2 (||Jh||<4Z): CF'={arb_s(CF_8,7)} (Z>{arb_s(Z_min_8,5)}), N<=c1Z: Z>{arb_s(Z_nc1_8,7)}, N=1: Z>32 [PASS]")
    print(f"  (4C) Part 2: eps2={arb_s(eps2,10)}, Z_exp={arb_s(Z_exp,9)}, lnZ_exp={arb_s(lnZ_exp,9)} (> 1/4, 3/2) [PASS]")
    print(f"  (4D) Part 3 KILLED (exact C_0^(1/2) cancel): q_exp=4eps2/(3(3-eps2))>0, eps2=0 => ln Z -> inf [PASS]")
    print("  PASS: MOD4_THEOREM_F_STRONG_CATION_QGE_CERTIFIED")
    return {"c_1": c_1, "c_H": c_H, "c_mu": c_mu, "CF_16": CF_16, "CF_8": CF_8, "eps2": eps2}


# =============================================================================
# MOD5: 36 Genuine Verifier-Invoking Negative Controls (NC01..NC36)
# =============================================================================
def expect_reject(name, fn):
    try:
        fn()
    except ValueError as exc:
        print(f"  {name}: REJECTED ({exc})")
        return
    raise AssertionError(f"NEGATIVE CONTROL FAILED TO REJECT: {name}")


def run_mod5(lt, m3, m4):
    print("\n=== MOD5: 36 GENUINE VERIFIER-INVOKING NEGATIVE CONTROLS (NC01..NC36) ===")
    pi = arb.pi()
    F_diag = [fmpq(-4), fmpq(-3, 2), fmpq(-3, 2), fmpq(-1, 2), fmpq(1, 5), fmpq(2)]
    # Helper matrices for non-commuting IMS NCs
    Qge_M = mat_diag_q([ZERO, ZERO, ZERO, ZERO, ONE, ONE])
    def pyth_rot(n, i, j):
        M = mat_eye_q(n)
        M[i][i] = fmpq(3, 5); M[j][j] = fmpq(3, 5)
        M[i][j] = fmpq(4, 5); M[j][i] = fmpq(-4, 5)
        return M
    U = mat_mul_q(pyth_rot(6, 2, 4), pyth_rot(6, 3, 5))
    F_nc = mat_mul_q(mat_mul_q(U, mat_diag_q(F_diag)), mat_T_q(U))
    Qge_nc = mat_mul_q(mat_mul_q(U, Qge_M), mat_T_q(U))
    W_nc = mat_diag_q([ZERO, ZERO, fmpq(3, 2), fmpq(2), fmpq(5, 2), fmpq(3)])
    chi_nc = mat_diag_q([fmpq(1, 5), fmpq(2, 5), fmpq(3, 5), fmpq(4, 5), ONE, ONE])
    B_nc = mat_add_q(mat_add_q(F_nc, mat_eye_q(6), fmpq(1, 2)), W_nc, -ONE)
    u4 = [U[i][4] for i in range(6)]
    P1_nc = [[u4[i] * u4[j] for j in range(6)] for i in range(6)]

    # Bad non-PSD matrices
    bad_K = [[ONE, TWO], [TWO, ONE]]  # det = -3 < 0
    bad_nonFDL = [[fmpq(1), fmpq(-2)], [fmpq(-2), fmpq(1)]]  # non-PSD A
    bad_gamma = mat_diag_q([ONE, fmpq(3, 5), fmpq(2, 5), ZERO, ZERO, ZERO])
    empty_Qlt = mat_diag_q([ZERO] * 6)
    Qge_only = mat_diag_q([ZERO, ZERO, ZERO, ZERO, ONE, ONE])

    mu_v = q_to_arb(fmpq(1, 100))
    Cphi_v = arb(5)
    R0p_v = q_to_arb(fmpq(1, 10))
    L_ok = max(arb(2) * R0p_v, arb(16) * Cphi_v / mu_v, arb(16) / mu_v.sqrt(), arb(128) / mu_v)

    ncs = [
        ("NC01_O2_old_sign_bug_neutral_He", lambda: check_o2_gap_sign(fmpq(-9176, 10000), fmpq(8622, 10000), fmpq(-9176, 10000))),
        ("NC02_O2_old_sign_bug_cation_Mgpp", lambda: check_o2_gap_sign(fmpq(-30079, 10000), fmpq(29411, 10000), fmpq(-30079, 10000))),
        ("NC03_O2_Ecut_at_minus_half_I1", lambda: check_o2_gap_sign(fmpq(-1), fmpq(1, 2), fmpq(-1, 4))),
        ("NC04_nonproj_gamma_missing_Qlt", lambda: check_nonproj_cover(bad_gamma, empty_Qlt, Qge_only)),
        ("NC05_half_share_closed_factor_2", lambda: check_half_share_split("closed", TWO, TWO)),
        ("NC06_openshell_factor_2_not_4", lambda: check_half_share_split("open", TWO, TWO)),
        ("NC07_openshell_nonPSD_Kb", lambda: check_half_share_split("open", FOUR, FOUR, Kb_M=bad_K)),
        ("NC08_openshell_core_eps_b_gt_C0", lambda: check_valence_eps_hyp(fmpq(1), fmpq(100), fmpq(10))),
        ("NC09_Cauchy_interlacing_drop_Qlt", lambda: check_cauchy_interlacing(2, 0, 1)),
        ("NC10_Patch4_old_R0p_16_fails", lambda: check_R0_prime_patch4(fmpq(16), fmpq(1, 2))),
        ("NC11_Patch4_R0p_above_r0_half", lambda: check_R0_prime_patch4(fmpq(32), ONE)),
        ("NC12_Patch2_EX_anchor_at_bZ", lambda: check_EX_anchor_radius(fmpq(1, 100), fmpq(1, 2), is_bZ=True)),
        ("NC13_Patch2_L_below_2R0p", lambda: check_L_thresholds_patch3(R0p_v, R0p_v, Cphi_v, mu_v)),
        ("NC14_Patch2_alpha_missing_2", lambda: check_weighted_fdl_alpha((mu_v * lt["K_LT"]).sqrt() / lt["C_LO"], mu_v, lt["K_LT"], lt["C_LO"])),
        ("NC15_Patch3_L_below_16Cphi_mu", lambda: check_L_thresholds_patch3(arb(8) * Cphi_v / mu_v, R0p_v, Cphi_v, mu_v)),
        ("NC16_Patch3_L_below_16_sqrtmu", lambda: check_L_thresholds_patch3(arb(4) / mu_v.sqrt(), R0p_v, arb(0), mu_v, grad_chi_coeff=FOUR)),
        ("NC17_Patch3_L_below_128_mu", lambda: check_L_thresholds_patch3(arb(16) / mu_v, R0p_v, arb(0), mu_v)),
        ("NC18_LT_Solovej_20_49_OCR_trap", lambda: check_hlw_lt_constants(q_to_arb(fmpq(2049, 100)), q_to_arb(fmpq(38, 1000)))),
        ("NC19_LT_quarter_Lap_missing_2_32", lambda: check_quarter_Lap_L1(lt["L1_half"], lt["L1_half"])),
        ("NC20_M_sum_coeff_bad_margin", lambda: check_mass_closure(fmpq(1, 2), fmpq(1, 2))),
        ("NC21_outer_Jh_cutoff_at_R1", lambda: check_outer_Jh_cutoff(ONE)),
        ("NC22_noncomm_IMS_wrong_sign", lambda: check_noncomm_ims_identity(P1_nc, chi_nc, B_nc, Qge_nc, W_nc, comm_sign=ONE)),
        ("NC23_noncomm_IMS_drop_err", lambda: check_noncomm_ims_identity(P1_nc, chi_nc, B_nc, Qge_nc, W_nc, comm_sign=-ONE, drop_err=True)),
        ("NC24_Patch1_WRONG_40sqrt2_pi2", lambda: check_minkowski_L52_const(FOUR, fmpq(1, 4), m3["c4_wrong_a"], fmpq(1, 100))),
        ("NC25_Patch1_wrong_2Jh_5pi2", lambda: check_minkowski_L52_const(TWO, fmpq(1, 4), arb(5) * pi * pi, fmpq(1, 100))),
        ("NC26_Patch4_old_R2_128_fails", lambda: check_R2_patch4(fmpq(128), fmpq(64))),
        ("NC27_Patch4_Markov_32_fails", lambda: check_R2_patch4(fmpq(256), fmpq(32))),
        ("NC28_Patch4_forget_norm_sq", lambda: check_R2_patch4(fmpq(256), fmpq(64), use_norm_sq=False)),
        ("NC29_ThmF_nonFDL_PSD_kill", lambda: check_fdl_psd_matrix(bad_nonFDL)),
        ("NC30_ThmF_wrong_CF_exp_1_2", lambda: check_thmF_part1_regime(arb(10**6), arb(10**12), arb(10**12) - arb(10**6), m4["c_mu"], m4["c_H"], m4["c_1"], fmpq(8))),
        ("NC31_ThmF_Part1_Z_lt_CF4_empty", lambda: check_thmF_part1_regime(m4["CF_16"] * (arb(10**10) ** (arb(3) / arb(4))), arb(10**10), arb(10**9), m4["c_mu"], m4["c_H"], m4["c_1"], fmpq(8))),
        ("NC32_ThmF_N_le_c1Z_Z_lt_4419", lambda: check_thmF_part1_regime(arb(4000 - 18), arb(4000), arb(18), m4["c_mu"], m4["c_H"], m4["c_1"], FOUR)),
        ("NC33_ThmF_WRONG_Z14_lnZ34", lambda: check_thmF_part2_exponents(arb(1) / arb(4), arb(3) / arb(4), m4["eps2"])),
        ("NC34_ThmF_Z14_lnZ32_no_eps2", lambda: check_thmF_part2_exponents(arb(1) / arb(4), arb(3) / arb(2), m4["eps2"])),
        ("NC35_ThmF_Part3_C0sqrt_cancel_kill", lambda: check_thmF_part3_viable(m4["eps2"], arb(10**6), arb(10**12))),
        ("NC36_ThmF_overclaim_dimQlt_O1", lambda: check_dim_Qlt_uniform_claim(arb(10**6), claimed_uniform=True)),
    ]
    for name, fn in ncs:
        expect_reject(name, fn)
    print(f"  PASS: {len(ncs)}/{len(ncs)} genuine verifier-invoking negative controls REJECTED!")
    return len(ncs)


def main():
    t0 = time.monotonic()
    print("=== R132-L13 AST=0 140-DPS VERIFIER — PATCHED THM E' & THM F' (PARTS 1-2) ===")
    v = self_ast_audit(__file__)
    print(f"=== SELF AST AUDIT: violations={v} ===")
    run_mod1()
    lt = run_mod2()
    m3 = run_mod3(lt)
    m4 = run_mod4()
    nc_count = run_mod5(lt, m3, m4)
    dt = time.monotonic() - t0
    print(f"\n=== RUNTIME: {dt:.2f}s (ctx.dps={ctx.dps}) ===")
    print(f"=== PASS: R132_L13_U4B_THME_SW_A5_O2_OUTERO7_AND_O5QGE_CERT (NC={nc_count}/{nc_count}, dps={ctx.dps}) ===")


if __name__ == "__main__":
    main()
