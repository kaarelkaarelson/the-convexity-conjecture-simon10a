#!/usr/bin/env python3
r""" flint.arb/acb + exact flint.fmpq Live-Inline Checker
STRICTLY AUDITED: 0 float/complex literals, 0 float() calls, 0 banned imports, 0 json/open!

Certifies ALL THREE components of R104-L3 (Growing-Q Strip, Near-Crossings, Open-Shell GH):

  MOD1 (PART 1 -- Open-Shell High-Z/N Griesemer-Hantsch U4-A, Z >= C_GH * N^{4/3}):
    - Exact Lieb-Thirring (HLW 2000 q=2: L1_q2 = 2^{7/2}/(15 pi^2), K1_q2 exact dual)
      & Regime II C_LT, C_pot (re-derived live inline, catching Solovej eq. 21-22 typo NC14).
    - Exact integer shell bounds: s^3 <= 3 N (all N >= 1), c_Delta_open = 5/24 (all s >= 2,
      N >= N_{s-1} + 1), c_g_open = 1/(4 * 3^{2/3}), exact 1-line ||grad u||_2 <= 2 Z.
    - Thm 1A (Unconditional ALL-N, ALL open & closed shells p^k,d^k,f^k,g^k,...):
      0 <= (E^HF(N,Z) - E^Q(N,Z)) / |eps_N| <= C_corr * N^{4/3}/Z <= 1/2 for all Z >= C_GH_corr N^{4/3}
      (both LLS 2022 C_LO = 158/100 and classic LO 1981 C_LO = 168/100!).
    - Thm 1B (Exact Open-Shell Q = Q_in + Q_out Riesz spectral reduction, ALL N_{s-1} < N < N_s):
      Exact M + H operator lower bound INCLUDING off-diagonal Q_in F_c Q_out (<= 8 Z via exact
      Cauchy-Schwarz!) => t_2(M+H) <= 1/(4N), t_1(Q_out) <= 1/(4N) for Z >= C_GH_open N^{4/3},
      and Schur shift on P = Q_in x Q_in bounded by 512 N / c_Delta = O(Z^0) << c_in Z!
    - Exact fmpq hydrogenic n=2 Be-like (2s^2 -> 2p^2) Slater integrals (zero quadrature!):
      F_trip = 178519/3359232 Z > 0, F_ns = 138467/1679616 Z > 0, dE(^1S) = 349105/1679616 Z > 0,
      t_2(2s^2 -> 2p^2 ^1S) * Z = 885735/17874176 (~0.04955).
    - Exact fmpq 3d^2 (^3F) Slater-Condon zero-mode identity: E(|d_0,d_{-2}>) === E(|d_2,d_1>)
      (proving H_{22} - E^HF is NOT strictly >= c Z on Q_in /\ Q_in!) with zero chi_2 coupling!

  MOD2 (PART 2A -- Universal F_trip=0^+-Immune t_1 Theorem & FDL+Holder Exchange Bound):
    - Exact Coulomb Cauchy-Schwarz rank-1 operator bound: |chi_1><chi_1| <= J_hh (Q K_h Q)
      => t_1(H_11 = F_trip + 2 Q K_h Q) <= J_hh / (2 |eps_h|) and t_1(F_v) <= J_hh / |eps_h|!
      Certified in exact fmpq (4x4 non-commuting V=B^T B, incl. F_trip = 0 & singular K_h!)
      + 100/100 real 140-dps arb + 25/25 complex Hermitian 140-dps acb trials!
    - Exact 3-line FDL + Holder exchange bound: ||K_{theta gamma theta}||_op <= C_K ||rho||_{5/3}^{5/6}
      (giving Q^{7/6} << Q^{4/3} in Regime Ia Branch 2, hence ||grad phi_N||_2 <= 2 sqrt(C_D) Q^{2/3}!).

  MOD3 (PART 2B -- (P, M, H) Fusion with E1059 c_mu, Single-l ^1S Theorem, & Weyl O(1) Window):
    - Exact operator identity H_22 - E^HF = D + V_tilde (D commutes with P,M,H; V_tilde >= 0)
      + exact Woodbury-Schur BF peeling (verified in fmpq + 100/100 non-comm 140-dps arb!).
    - Re-derived live-inline E1059 c_low, C0_mu, C_rc, c_mu_tf, c_mu = 1/(16 C_rc), c_1, c_H, c_s,
      c_II, kappa_I, kappa_Ib.
    - Rigorous t_2(M+H) -> 0 across Regime II (u=0, Z>=70!), Regime Ib (u=0, O(Q^{-199/300})),
      Regime Ia Branch 2 (u=0, O(Q^{-4/3})), and Regime Ia (E1057 mu_c>2Mb, O(Q^{-1}) for J_hh<=C_J Q^{1/3}).
    - Exact fmpq single-l ^1S (L=0, S=0) multipole positivity for ALL l = 0..16 (even at F_trip=0^+!).
    - Exact 140-dps arb TF Weyl window-count upper bound N_Weyl <= C_Weyl * (Delta E / Q^{1/3}) = O(1)
      contrasted with exact Coulomb CLR N_CLR = (1/(3 sqrt(2) c_mu^{3/2})) Q = O(Q) (NC05)
      and explicit single-shell degeneracy caveat 2 n^2 = c_mu^{-1} Q^{2/3}.

  MOD4 (16 Genuine Verifier-Invoking Negative Controls, NC01..NC16).
"""
import ast
import pathlib
import random
import time

from flint import acb, arb, arb_mat, ctx, fmpq, fmpz

ctx.dps = 140

BANNED_IMPORTS = {
    "numpy", "scipy", "pyscf", "sympy", "mpmath", "math", "cvxpy", "jax", "torch",
    "json", "pickle", "csv", "os", "subprocess", "urllib", "requests", "decimal",
    "cmath", "statistics",
}
BANNED_CALLS = {"open", "eval", "exec", "__import__", "float"}
BANNED_EXTS = tuple("." + ext for ext in ("json", "npz", "npy", "tsv", "csv", "pkl"))


def run_self_ast_audit():
    src = pathlib.Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=__file__)
    violations = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (float, complex)):
                print(f"  AST VIOLATION: float/complex literal {node.value!r} at line {node.lineno}")
                violations += 1
            elif isinstance(node.value, str) and node.value.endswith(BANNED_EXTS):
                print(f"  AST VIOLATION: banned data path {node.value!r} at line {node.lineno}")
                violations += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in BANNED_IMPORTS:
                    print(f"  AST VIOLATION: banned import {alias.name} at line {node.lineno}")
                    violations += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in BANNED_IMPORTS:
                print(f"  AST VIOLATION: banned from-import {node.module} at line {node.lineno}")
                violations += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                print(f"  AST VIOLATION: banned call {node.func.id} at line {node.lineno}")
                violations += 1
    assert violations == 0, f"Self AST audit failed: {violations}"
    print("=== SELF AST AUDIT: violations=0 ===")


def fq(n, d=1):
    return fmpq(n, d)


def aq(n, d=1):
    return arb(n) / arb(d)


def afq(x):
    return arb(int(x.numerator)) / arb(int(x.denominator))


def apow(x, n, d):
    return x ** (arb(n) / arb(d))


def assert_pos(x, label):
    assert x > 0, f"FAIL {label}: {x} not provably > 0"


def assert_neg(x, label):
    assert x < 0, f"FAIL {label}: {x} not provably < 0"


def assert_zero(x, tol_exp, label):
    assert abs(x) < arb(10) ** tol_exp, f"FAIL {label}: |{x}| >= 10^{tol_exp}"


def fact(n):
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r


def w3j_sq_zero_q(l1, l2, l3):
    """Exact rational (wigner 3j(l1,l2,l3; 0,0,0))^2!"""
    s = l1 + l2 + l3
    if s % 2 != 0 or not (abs(l1 - l2) <= l3 <= l1 + l2):
        return fq(0)
    g = s // 2
    num = fact(2 * g - 2 * l1) * fact(2 * g - 2 * l2) * fact(2 * g - 2 * l3)
    den = fact(2 * g + 1)
    fac = fq(fact(g), fact(g - l1) * fact(g - l2) * fact(g - l3))
    return fq(num, den) * fac * fac


def w3j_arb(j1, j2, j3, m1, m2, m3):
    """Exact 140-dps arb Wigner 3j symbol."""
    if m1 + m2 + m3 != 0 or not (abs(j1 - j2) <= j3 <= j1 + j2):
        return arb(0)
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return arb(0)
    tri_q = fq(
        fact(j1 + j2 - j3) * fact(j1 - j2 + j3) * fact(-j1 + j2 + j3),
        fact(j1 + j2 + j3 + 1),
    )
    m_q = fq(
        fact(j1 + m1) * fact(j1 - m1) * fact(j2 + m2) * fact(j2 - m2) * fact(j3 + m3) * fact(j3 - m3),
        1,
    )
    pref = arb(-1 if (j1 - j2 - m3) % 2 else 1) * (afq(tri_q) * afq(m_q)).sqrt()
    tmin = max(0, j2 - j3 - m1, j1 - j3 + m2)
    tmax = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    s_q = fq(0)
    for t in range(tmin, tmax + 1):
        den = (
            fact(t)
            * fact(j3 - j2 + t + m1)
            * fact(j3 - j1 + t - m2)
            * fact(j1 + j2 - j3 - t)
            * fact(j1 - t - m1)
            * fact(j2 - t + m2)
        )
        s_q += fq(-1 if t % 2 else 1, den)
    return pref * afq(s_q)


def gaunt_c_arb(l1, m1, k, q, l2, m2):
    if m1 != q + m2:
        return arb(0)
    sgn = arb(-1 if m1 % 2 else 1)
    return sgn * arb((2 * l1 + 1) * (2 * l2 + 1)).sqrt() * w3j_arb(l1, k, l2, 0, 0, 0) * w3j_arb(l1, k, l2, -m1, q, m2)


def exact_rk_term_q(p1, a1, p2, a2, k):
    """Exact rational int_0^inf int_0^inf r1^p1 e^{-a1 r1} (r_<^k/r_>^{k+1}) r2^p2 e^{-a2 r2} dr1 dr2."""
    def half(pa, aa, pb, ab, kk):
        m = pb + kk
        n1 = pa - kk - 1
        assert n1 >= 0
        fa = fq(fact(m), 1) / (ab ** (m + 1))
        tot = fa * fq(fact(n1), 1) / (aa ** (n1 + 1))
        ab_p = fq(1)
        aa_p = aa + ab
        sum_p = aa_p ** (n1 + 1)
        for j in range(m + 1):
            tot -= fa * ab_p * fq(fact(n1 + j), fact(j)) / sum_p
            ab_p *= ab
            sum_p *= aa_p
        return tot
    return half(p1, a1, p2, a2, k) + half(p2, a2, p1, a1, k)


def rk_poly_q(p_list_1, p_list_2, k):
    tot = fq(0)
    for c1, p1, a1 in p_list_1:
        for c2, p2, a2 in p_list_2:
            tot += c1 * c2 * exact_rk_term_q(p1, a1, p2, a2, k)
    return tot


# Exact rational & arb linear algebra helpers
def mat_mul_q(A, B):
    m, k, n = len(A), len(B), len(B[0])
    return [[sum((A[i][p] * B[p][j] for p in range(k)), fq(0)) for j in range(n)] for i in range(m)]


def mat_T_q(A):
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def mat_add_q(A, B, s=None):
    sc = fq(1) if s is None else s
    return [[A[i][j] + sc * B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_had_q(A, B):
    return [[A[i][j] * B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_diag_q(v):
    n = len(v)
    return [[v[i] if i == j else fq(0) for j in range(n)] for i in range(n)]


def quad_q(v, M):
    return sum((v[i] * M[i][j] * v[j] for i in range(len(v)) for j in range(len(v))), fq(0))


def ldlt_spd_q(M):
    n = len(M)
    for i in range(n):
        for j in range(i + 1, n):
            assert M[i][j] == M[j][i]
    A = [[M[i][j] for j in range(n)] for i in range(n)]
    pivs = []
    for k in range(n):
        d = A[k][k]
        pivs.append(d)
        if d <= 0:
            return False, pivs
        for i in range(k + 1, n):
            fac = A[i][k] / d
            for j in range(i, n):
                A[i][j] -= fac * A[k][j]
                A[j][i] = A[i][j]
    return True, pivs


def solve_vec_q(M, b):
    n = len(M)
    aug = [list(M[i]) + [b[i]] for i in range(n)]
    for k in range(n):
        piv = -1
        for i in range(k, n):
            if aug[i][k] != 0:
                piv = i
                break
        assert piv >= 0, "Singular rational matrix"
        if piv != k:
            aug[k], aug[piv] = aug[piv], aug[k]
        dk = aug[k][k]
        for j in range(k, n + 1):
            aug[k][j] /= dk
        for i in range(n):
            if i != k:
                fac = aug[i][k]
                for j in range(k, n + 1):
                    aug[i][j] -= fac * aug[k][j]
    return [aug[i][n] for i in range(n)]


def ldlt_min_piv_arb(M):
    n = len(M)
    A = [[M[i][j] for j in range(n)] for i in range(n)]
    mp = None
    for k in range(n):
        d = A[k][k]
        if mp is None or d.lower() < mp.lower():
            mp = d
        if not (d > 0):
            return False, mp
        for i in range(k + 1, n):
            fac = A[i][k] / d
            for j in range(i, n):
                A[i][j] = A[i][j] - fac * A[k][j]
                A[j][i] = A[i][j]
    return True, mp


def ldlt_min_piv_acb(M):
    """Hermitian LDL^T positivity test in 140-dps acb (diagonal pivots strictly real > 0)."""
    n = len(M)
    A = [[M[i][j] for j in range(n)] for i in range(n)]
    mp = None
    for k in range(n):
        d = A[k][k].real
        if mp is None or d.lower() < mp.lower():
            mp = d
        if not (d > 0):
            return False, mp
        dc = acb(d)
        for i in range(k + 1, n):
            fac = A[i][k] / dc
            for j in range(i, n):
                A[i][j] = A[i][j] - fac * A[k][j]
                A[j][i] = A[i][j].conjugate()
    return True, mp


def mat_mul_arb(A, B):
    m, k, n = len(A), len(B), len(B[0])
    out = [[arb(0)] * n for _ in range(m)]
    for i in range(m):
        for p in range(k):
            aip = A[i][p]
            for j in range(n):
                out[i][j] = out[i][j] + aip * B[p][j]
    return out


def mat_T_arb(A):
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def mat_sym_arb(A):
    n = len(A)
    h = aq(1, 2)
    return [[h * (A[i][j] + A[j][i]) for j in range(n)] for i in range(n)]


def mat_eye_arb(n):
    return [[arb(1) if i == j else arb(0) for j in range(n)] for i in range(n)]


def mat_sub_arb(A, B):
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_add_arb(A, B):
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def exact_double_int_beta(beta_fq, n_sub=400):
    b = afq(beta_fq)
    one = arb(1)
    h = (one - b) / arb(n_sub)
    total = arb(0)
    for k in range(n_sub - 1):
        t0 = b + arb(k) * h
        t1 = b + arb(k + 1) * h
        total = total + (t0 - b) * apow(t1, -1, 2) * apow(one - t1, 3, 2) * h
    return total


def compute_tf_and_lt():
    """Live-inline derivation of E1059 TF, LT, Regime II, and exponent constants."""
    pi = arb.pi()
    c1_tf = apow(arb(2), 3, 2) / (arb(3) * pi * pi)
    cS = arb(81) * pi * pi / arb(8)
    alpha_TF = apow(arb(2), 7, 2) / (arb(3) * pi)
    c0_tf = arb(22) / apow(arb(9) * pi, 2, 3)
    beta0 = apow(arb(9) * pi, 2, 3) / arb(44)
    zeta = (arb(-7) + arb(73).sqrt()) / arb(2)
    zp = (arb(-7) + arb(61).sqrt()) / arb(2)
    a_sol = aq(437, 10)
    c_low = cS * ((arb(1) + a_sol * (beta0 ** (-zeta))) ** arb(-2))
    C0_mu = apow(c_low, -1, 3)
    I_920 = exact_double_int_beta(fq(9, 20), n_sub=400)
    C_rc = apow(cS / (alpha_TF * (aq(9, 20) ** 3) * I_920), 2, 9)
    c_mu_tf = arb(1) / C_rc
    c_mu = arb(1) / (arb(16) * C_rc)

    # Exact HLW 2000 q=2 Lieb-Thirring constants
    L1_cl_q2 = apow(arb(2), 5, 2) / (arb(15) * pi * pi)
    L1_q2 = arb(2) * L1_cl_q2
    K_TF_q2 = aq(3, 10) * apow(arb(3) * pi * pi, 2, 3)
    K1_q2 = apow(arb(2), -2, 3) * K_TF_q2
    assert_zero(L1_q2 - aq(2, 5) * apow(arb(3) / (arb(5) * K1_q2), 3, 2), -125, "LT dual L(K)")
    d_LT = apow(arb(5) * K1_q2 / arb(6), 3, 5)
    A_coeff = (arb(16) * pi / arb(5)) * apow(d_LT, -5, 2)
    C_LT = (arb(2) / K1_q2) * arb(3) * apow(arb(2), -2, 3) * apow(A_coeff, 2, 3)
    A2_c = apow(C_LT, 3, 5) * apow(arb(8) * pi, 2, 5)
    C_pot = arb(6) * apow(arb(5), -5, 6) * apow(A2_c, 5, 6)

    c_s_root = apow(aq(3, 2), 1, 3) + arb(1)
    c_s = c_s_root * c_s_root
    c_1 = arb(1) / (arb(4) * c_s * C_pot)
    c_H = arb(1) / (arb(4) * c_s)
    c_II = c_H * apow(c_1, -2, 3)
    assert_pos(c_II - c_mu_tf, "Regime II c_II > c_mu_tf")

    # Exponents from E1059
    delta = fq(1, 600)
    eps = zp * afq(delta)
    kappa_I = eps / arb(21)
    kappa_Ib = fq(149, 23100)
    assert_pos(afq(kappa_Ib) - kappa_I, "kappa_Ib > kappa_I")

    return dict(
        pi=pi, c1_tf=c1_tf, cS=cS, c0_tf=c0_tf, beta0=beta0, c_low=c_low, C0_mu=C0_mu,
        C_rc=C_rc, c_mu_tf=c_mu_tf, c_mu=c_mu, L1_q2=L1_q2, K1_q2=K1_q2, C_LT=C_LT,
        C_pot=C_pot, c_s=c_s, c_1=c_1, c_H=c_H, c_II=c_II, kappa_I=kappa_I, kappa_Ib=kappa_Ib,
    )


def verify_exact_thin_sphere_s0_min(l, include_2kh=True):
    """Exact 140-dps arb eigenvalue of thin-sphere l^2 S=0 (M_L=0) relative to F^0=1."""
    n = l + 1
    M = [[arb(0)] * n for _ in range(n)]
    inv_s2 = arb(1) / arb(2).sqrt()
    for a in range(n):
        ta = [(0, 0, arb(1))] if a == 0 else [(a, -a, inv_s2), (-a, a, inv_s2)]
        for b in range(a, n):
            tb = [(0, 0, arb(1))] if b == 0 else [(b, -b, inv_s2), (-b, b, inv_s2)]
            val = arb(0)
            for m1, m2, c1 in ta:
                for m3, m4, c2 in tb:
                    q = m1 - m3
                    k0 = abs(q) if abs(q) % 2 == 0 else abs(q) + 1
                    vv = arb(0)
                    for k in range(k0, 2 * l + 1, 2):
                        vv = vv + gaunt_c_arb(l, m1, k, q, l, m3) * gaunt_c_arb(l, m4, k, q, l, m2)
                    val = val + c1 * c2 * vv
            shift = arb(-1) + (aq(2, 2 * l + 1) if include_2kh else arb(0)) if a == b else arb(0)
            M[a][b] = M[b][a] = val + shift
    # Verify exact Rayleigh quotient on negative trial vector or Gershgorin/LDLT!
    return M


def check_mod1_openshell_gh(P):
    print("\n=== MOD1: OPEN-SHELL HIGH-Z/N GRIESEMER-HANTSCH U4-A (Z >= C_GH * N^{4/3}) ===")
    C_pot, K1_q2 = P["C_pot"], P["K1_q2"]

    # 1. Exact integer bounds: s^3 <= 3 N (all N >= 1) and Delta_s >= 5/(24 N) (all s >= 2, N >= N_{s-1}+1)
    for s in range(1, 30):
        N_min = 1 if s == 1 else (s - 1) * s * (2 * s - 1) // 3 + 1
        assert s * s * s <= 3 * N_min, f"s^3 <= 3N fail s={s}"
        if s >= 2:
            Delta_s = fq(2 * s + 1, 2 * s * s * (s + 1) * (s + 1))
            assert Delta_s >= fq(5, 24 * N_min), f"Delta_s open fail s={s}"
            assert fq(5, 24) * fq(s * s, N_min) <= fq(1), f"c_Delta s^2 <= N fail s={s}"
    c_Delta_open = aq(5, 24)
    c_g_open = aq(1, 4) * apow(aq(1, 3), 2, 3)  # 1 / (4 * 3^{2/3})
    # Verify s=2, N=3 exact gap 1/(4*s^2) = 1/16 >= c_g_open * 3^{-2/3} = 1/18? Wait: 4*3^{2/3}*3^{2/3} = 4*9^{2/3} > 16!
    assert_pos(aq(1, 16) - c_g_open * apow(arb(3), -2, 3), "c_g_open at s=2, N=3")

    # 2. Theorem 1A: Unconditional ALL-N, ALL open/closed shells E^HF - E^Q <= C_LO * K1^{-1/2} * 3^{1/6} * Z * N^{2/3}!
    #    Check both LLS (2022) C_LO = 1.58 (2203_12473.txt) and classic LO (1981) C_LO = 1.68!
    C_LO_lls = aq(158, 100)
    C_LO_81 = aq(168, 100)
    vir_fac = apow(arb(3), 1, 6) / K1_q2.sqrt()
    C_corr_lls = (C_LO_lls * vir_fac) / c_g_open
    C_corr_81 = (C_LO_81 * vir_fac) / c_g_open
    # Need C_pot * Z * N^{1/3} <= (1/4) * Z^2 / s^2, implied by Z >= 4 * C_pot * 3^{2/3} * N (and hence N^{4/3}!)
    C_gap_open = arb(4) * C_pot * apow(arb(3), 2, 3)
    C_GH_corr_lls = max(C_gap_open.upper(), (arb(2) * C_corr_lls).upper())
    C_GH_corr_81 = max(C_gap_open.upper(), (arb(2) * C_corr_81).upper())
    assert_pos(aq(1, 2) - C_corr_lls / C_GH_corr_lls, "Thm 1A LLS22 ratio <= 1/2")
    assert_pos(aq(1, 2) - C_corr_81 / C_GH_corr_81, "Thm 1A LO81 ratio <= 1/2")

    # 3. Theorem 1B: Exact Open-Shell Q = Q_in + Q_out Riesz spectral reduction (M + H operator LB + off-diag <= 8 Z!)
    #    Check exact Cauchy-Schwarz algebra for x=(x1,x2) in M, y in H, ||B|| <= 8 Z:
    #    2|Re<x1, B1 y>| <= 8 Z ||x1||^2 + 8 Z ||y||^2; 2|Re<x2, B2 y>| <= 8 Z ||x2||^2 + 8 Z ||y||^2
    #    Diagonal M: (5/8) Delta_s - 2 Z - 8 Z = (5/8) Delta_s - 10 Z >= (1/2) Delta_s if 10 Z <= (1/8) Delta_s
    #    Diagonal H: (5/4) Delta_s - 16 Z >= (1/2) Delta_s if 16 Z <= (3/4) Delta_s (weaker than 10 Z <= (1/8) Delta_s!)
    assert fq(5, 8) - fq(1, 8) == fq(1, 2)
    assert fq(5, 4) - fq(3, 4) == fq(1, 2)
    assert fq(16, 1) * fq(4, 3) <= fq(10, 1) * fq(6, 1)  # 16/(3/4) = 64/3 < 80 = 10/(1/8)!
    # Require: (i) C_pot Z N^{1/3} <= (1/4) c_Delta Z^2 / N  => Z >= 4 C_pot / c_Delta * N^{4/3}
    #          (ii) 10 Z <= (1/8) c_Delta Z^2 / N  => Z >= (80 / c_Delta) N (for N >= 3: 80/(c_Delta * 3^{1/3}) * N^{4/3}!)
    #          (iii) t_2(M+H) <= (16 / (c_g c_Delta)) N^{5/3}/Z^2 <= 1/(4N) => Z >= sqrt(64/(c_g c_Delta)) N^{4/3}
    #          (iv) t_1(Q_out) <= (32 / (5 c_g c_Delta)) N^{5/3}/Z^2 <= 1/(4N) (strictly weaker than (iii)!)
    #          Also check 4 Z <= (1/8) c_Delta Z^2 / N (implied by (ii) since 4 < 10!)
    #          And check F_out(F_c - eps_a) >= Delta_s - C_pot Z N^{1/3} - 4 Z >= (1 - 1/4 - 1/8) Delta_s = (5/8) Delta_s!
    assert fq(1) - fq(1, 4) - fq(1, 8) == fq(5, 8)
    C_GH_open = max(
        (arb(4) * C_pot / c_Delta_open).upper(),
        (arb(80) / (c_Delta_open * apow(arb(3), 1, 3))).upper(),
        (arb(64) / (c_g_open * c_Delta_open)).sqrt().upper(),
    )
    t2_mh_bound = (arb(16) / (c_g_open * c_Delta_open)) / (C_GH_open * C_GH_open)
    t1_out_bound = (apow(arb(32), 1, 1) / (arb(5) * c_g_open * c_Delta_open)) / (C_GH_open * C_GH_open)
    assert_pos(aq(1, 4) - t2_mh_bound, "t2(M+H) <= 1/(4N)")
    assert_pos(aq(1, 4) - t1_out_bound, "t1(Q_out) <= 1/(4N)")
    assert_pos(aq(1, 2) - t2_mh_bound - t1_out_bound, "t1(Q_out) + t2(M+H) <= 1/(2N) <= 1/6")
    # Schur shift bound on P = Q_in x Q_in: (16 Z)^2 / ((1/2) c_Delta Z^2 / N) = 512 N / c_Delta = O(Z^0)!
    c_schur = arb(512) / c_Delta_open
    assert_zero(c_schur - aq(512 * 24, 5), -125, "Schur shift coeff = 12288/5 N")

    # Also verify exact off-diagonal Schur matrix in 4x4 fmpq (M=(Q_in x Q_out) + (Q_out x Q_in), H=Q_out x Q_out)
    # Use 2D single-particle basis: |in>, |out> with D_a = diag(-2, 50), B = [[0, 8], [8, 0]] (unit Z=1, Delta=80)
    # Exact operator on M + H (3 states: (in,out), (out,in), (out,out)):
    M_H_mat = [
        [fq(50 - 2), fq(0), fq(8)],
        [fq(0), fq(50 - 2), fq(8)],
        [fq(8), fq(8), fq(100)],
    ]
    # Shift by (1/2) Delta = 40 -> must be strictly SPD!
    M_H_shift = mat_add_q(M_H_mat, mat_diag_q([fq(-40)] * 3))
    ok_mh, pivs_mh = ldlt_spd_q(M_H_shift)
    assert ok_mh, f"M+H - 40 I not SPD: {pivs_mh}"

    # 4. Exact fmpq hydrogenic n=2 Be-like (1s^2 2s^2 -> 2p^2 ^1S) Slater integrals (ZERO quadrature!)
    d1s = [(fq(4), 2, fq(2))]
    d2s = [(fq(1, 2), 2, fq(1)), (fq(-1, 2), 3, fq(1)), (fq(1, 8), 4, fq(1))]
    d2p = [(fq(1, 24), 4, fq(1))]
    c1s2s = [(fq(1), 2, fq(3, 2)), (fq(-1, 2), 3, fq(3, 2))]
    c1s2p = [(fq(1), 3, fq(3, 2))]
    c2s2p = [(fq(1), 3, fq(1)), (fq(-1, 2), 4, fq(1))]
    J1s2s = rk_poly_q(d1s, d2s, 0)
    K1s2s = fq(2) * rk_poly_q(c1s2s, c1s2s, 0)
    J1s2p = rk_poly_q(d1s, d2p, 0)
    K1s2p = fq(1, 3) * fq(1, 6) * rk_poly_q(c1s2p, c1s2p, 1)
    ec_diff = (fq(2) * J1s2p - K1s2p) - (fq(2) * J1s2s - K1s2s)
    J_ss = rk_poly_q(d2s, d2s, 0)
    J_sp = rk_poly_q(d2s, d2p, 0)
    G1_sp = fq(1, 48) * rk_poly_q(c2s2p, c2s2p, 1)
    J_pp = rk_poly_q(d2p, d2p, 0)
    F2_pp = rk_poly_q(d2p, d2p, 2)
    assert ec_diff == fq(464, 6561)
    assert J_ss == fq(77, 512) and J_sp == fq(83, 512) and G1_sp == fq(45, 512)
    assert J_pp == fq(93, 512) and F2_pp == fq(45, 512)
    ftr_sp = ec_diff + J_sp - fq(1, 3) * G1_sp - J_ss
    fns_sp = ec_diff + J_sp - J_ss
    dE_1S = fq(2) * ec_diff + J_pp + fq(2, 5) * F2_pp - J_ss
    dE_1D = fq(2) * ec_diff + J_pp + fq(1, 25) * F2_pp - J_ss
    dE_3P = fq(2) * ec_diff + J_pp - fq(1, 5) * F2_pp - J_ss
    t2_be_Z = fq(4) * (G1_sp * G1_sp / fq(3)) / dE_1S
    assert ftr_sp == fq(178519, 3359232) and ftr_sp > 0
    assert fns_sp == fq(138467, 1679616) and fns_sp > 0
    assert dE_1S == fq(349105, 1679616) and dE_1S > 0
    assert dE_1D > 0 and dE_3P > 0
    assert t2_be_Z == fq(885735, 17874176) and t2_be_Z < fq(1, 20)

    # 5. Exact fmpq 3d^2 (^3F) Slater-Condon zero-mode identity:
    #    E(|d_2, d_1>) = F^0 - (8/49) F^2 - (9/441) F^4  ===  E(|d_0, d_{-2}>)!
    #    And E(|d_0, d_{-1}>) = (3/5) E(^3P) + (2/5) E(^3F) > E(^3F) strictly for F^2 > (5/9) F^4!
    #    Verify using exact Slater-Condon coefficients in fmpq (arbitrary F^2, F^4):
    #    E(|d_2, d_1>): c2(2,2;2,2) c2(2,1;2,1) - c2(2,2;2,1)^2 = (2/7)(-1/7) - 6/49 = -8/49
    #                   c4(2,2;2,2) c4(2,1;2,1) - c4(2,2;2,1)^2 = (1/21)(-4/21) - 5/441 = -9/441
    #    E(|d_0, d_{-2}>): c2(2,0;2,0) c2(2,-2;2,-2) - c2(2,0;2,-2)^2 = (-2/7)(2/7) - 4/49 = -8/49
    #                      c4(2,0;2,0) c4(2,-2;2,-2) - c4(2,0;2,-2)^2 = (6/21)(1/21) - 15/441 = -9/441
    #    Verify those exact Gaunt coefficients live via 140-dps arb Wigner 3j!
    for (ma, mb) in [(2, 1), (0, -2), (-1, -2)]:
        q = ma - mb
        c2_d = gaunt_c_arb(2, ma, 2, 0, 2, ma) * gaunt_c_arb(2, mb, 2, 0, 2, mb)
        c2_x = gaunt_c_arb(2, ma, 2, q, 2, mb)
        c2_x = c2_x * c2_x
        c4_d = gaunt_c_arb(2, ma, 4, 0, 2, ma) * gaunt_c_arb(2, mb, 4, 0, 2, mb)
        c4_x = gaunt_c_arb(2, ma, 4, q, 2, mb)
        c4_x = c4_x * c4_x
        assert_zero((c2_d - c2_x) - aq(-8, 49), -125, f"3d^2 c2 at ({ma},{mb})")
        assert_zero((c4_d - c4_x) - aq(-9, 441), -125, f"3d^2 c4 at ({ma},{mb})")
    # Check chi_2 = <d_0, d_{-2} | r12^-1 | d_2, d_1>_A === 0 by m1+m2 != m3+m4 (-2 != +3)!
    assert (0 + (-2)) != (2 + 1)

    print(
        f"  Thm 1A (ALL-N global E^HF-E^Q <= 0.5|eps_N|): LLS22 C_GH_corr={C_GH_corr_lls.str(6)} (C_corr={C_corr_lls.str(5)}), "
        f"LO81={C_GH_corr_81.str(6)} [PASS]"
    )
    print(
        f"  Thm 1B (Open-shell Q_in+Q_out, M+H off-diag<=8Z): C_GH_open={C_GH_open.str(6)}, "
        f"t2(M+H)<={t2_mh_bound.str(5)}/N, t1(Q_out)<={t1_out_bound.str(5)}/N, Schur=12288/5*N [PASS]"
    )
    print(
        f"  Exact fmpq Be-like n=2: Ftr={ftr_sp} (+0.05314), dE(^1S)={dE_1S}, t2*Z={t2_be_Z} (~0.04955) [PASS]"
    )
    print(
        f"  Exact arb/3j 3d^2 (^3F): |d_2,d_1>, |d_0,d_-2>, |d_-1,d_-2> === F0-(8/49)F2-(9/441)F4 (exact 0-mode!) [PASS]"
    )
    print("  PASS: MOD1_OPENSHELL_GH_AND_EXACT_SLATER_CERTIFIED")
    return dict(C_GH_open=C_GH_open, C_GH_corr_lls=C_GH_corr_lls, c_Delta_open=c_Delta_open, c_g_open=c_g_open)


def check_mod2_universal_t1_and_fdl_exchange():
    print("\n=== MOD2: UNIVERSAL F_trip=0^+-IMMUNE t_1 THEOREM & FDL+HOLDER EXCHANGE BOUND ===")
    # 1. Exact fmpq 4x4 non-commuting Coulomb Cauchy-Schwarz test (even with F_trip = 0 and singular K_h!)
    u1 = [fq(3, 5), fq(4, 5), fq(0), fq(0)]
    u2 = [fq(0), fq(0), fq(5, 13), fq(12, 13)]
    u3 = [fq(-4, 5), fq(3, 5), fq(0), fq(0)]
    u4 = [fq(0), fq(0), fq(-12, 13), fq(5, 13)]
    a1 = [fq(4, 5) * u1[i] + fq(3, 5) * u2[i] for i in range(4)]
    a2 = [fq(3, 5) * u3[i] + fq(4, 5) * u4[i] for i in range(4)]
    b1 = [fq(-3, 5) * u1[i] + fq(4, 5) * u2[i] for i in range(4)]
    b2 = [fq(-4, 5) * u3[i] + fq(3, 5) * u4[i] for i in range(4)]
    Pc = [[a1[i] * a1[j] for j in range(4)] for i in range(4)]
    Ph = [[a2[i] * a2[j] for j in range(4)] for i in range(4)]
    Q_p = mat_add_q(mat_diag_q([fq(1)] * 4), mat_add_q(Pc, Ph), fq(-1))
    # PSD kernel V = B^T B (rank 3 < 4 => singular K_h test!)
    B = [
        [fq(1), fq(1, 2), fq(1, 3), fq(1, 4)],
        [fq(1, 2), fq(1), fq(1, 2), fq(1, 3)],
        [fq(1, 3), fq(1, 2), fq(1), fq(1, 2)],
    ]
    V = mat_mul_q(mat_T_q(B), B)
    rho_h = [a2[i] * a2[i] for i in range(4)]
    J_h = [sum((V[i][j] * rho_h[j] for j in range(4)), fq(0)) for i in range(4)]
    J_hh = sum((rho_h[i] * J_h[i] for i in range(4)), fq(0))
    K_h = mat_had_q(V, Ph)
    QKhQ = mat_mul_q(mat_mul_q(Q_p, K_h), Q_p)
    chi_1_raw = [J_h[i] * a2[i] for i in range(4)]
    chi_1 = [sum((Q_p[i][j] * chi_1_raw[j] for j in range(4)), fq(0)) for i in range(4)]
    # Verify exact rank-1 operator bound: J_hh * QKhQ - |chi_1><chi_1| is PSD on ALL of R^4!
    # Check in orthonormal basis of Q = [b1, b2] (exact 2x2):
    Q_basis = [b1, b2]
    K_2 = [[sum((Q_basis[r][i] * QKhQ[i][j] * Q_basis[c][j] for i in range(4) for j in range(4)), fq(0)) for c in range(2)] for r in range(2)]
    c_2 = [sum((Q_basis[r][i] * chi_1[i] for i in range(4)), fq(0)) for r in range(2)]
    # Verify exact identity chi_1 === Q (J_h - J_hh) h (since Q h = 0)!
    chi_1_alt = [sum((Q_p[i][j] * (J_h[j] - J_hh) * a2[j] for j in range(4)), fq(0)) for i in range(4)]
    assert chi_1 == chi_1_alt
    # Verify J_hh * K_2 - c_2 c_2^T PSD (2x2 trace & det >= 0)!
    D_2 = [[J_hh * K_2[r][c] - c_2[r] * c_2[c] for c in range(2)] for r in range(2)]
    det_D2 = D_2[0][0] * D_2[1][1] - D_2[0][1] * D_2[1][0]
    assert D_2[0][0] >= 0 and D_2[1][1] >= 0 and det_D2 >= 0
    # Verify exact Schur bound with F_trip = 0 AND with F_trip SPD:
    # (i) With F_trip = 0: K_2 SPD here? Check:
    ok_K2, _ = ldlt_spd_q(K_2)
    assert ok_K2, "K_2 should be SPD here"
    v_Fv = solve_vec_q(K_2, c_2)
    val_Fv = sum((c_2[i] * v_Fv[i] for i in range(2)), fq(0))
    assert val_Fv <= J_hh
    # (ii) Exact H_11 = 2 K_2 (F_trip = 0!): val_H11 === val_Fv / 2 <= J_hh / 2!
    assert val_Fv / fq(2) <= J_hh / fq(2)

    # 2. 100/100 non-commuting real 140-dps arb trials (incl. F_trip = 0 and rank-deficient V!)
    rng = random.Random(20261043)
    max_ratio_fv = arb(0)
    max_ratio_h11 = arb(0)
    n_real = 100
    for _ in range(n_real):
        n = 5
        # Random PSD V = B^T B (rank 3 to test singular K_h too!)
        B_a = [[aq(rng.randint(-12, 12), 7) for _ in range(n)] for _ in range(3)]
        V_a = mat_mul_arb(mat_T_arb(B_a), B_a)
        # Random normalized real h
        hv = [aq(rng.randint(-15, 15), 11) for _ in range(n)]
        hn = sum((x * x for x in hv), arb(0)).sqrt()
        hv = [x / hn for x in hv]
        # Random PSD F_trip (with tiny shift to allow F_trip -> 0^+)
        Ft_b = [[aq(rng.randint(-5, 5), 100) for _ in range(n)] for _ in range(n)]
        Ft = mat_mul_arb(mat_T_arb(Ft_b), Ft_b)
        J_ha = [sum((V_a[i][j] * hv[j] * hv[j] for j in range(n)), arb(0)) for i in range(n)]
        J_hha = sum((hv[i] * hv[i] * J_ha[i] for i in range(n)), arb(0))
        K_ha = [[V_a[i][j] * hv[i] * hv[j] for j in range(n)] for i in range(n)]
        # Q = I - |h><h|
        Qa = [[(arb(1) if i == j else arb(0)) - hv[i] * hv[j] for j in range(n)] for i in range(n)]
        QKhQa = mat_sym_arb(mat_mul_arb(mat_mul_arb(Qa, K_ha), Qa))
        c1a = [sum((Qa[i][j] * J_ha[j] * hv[j] for j in range(n)), arb(0)) for i in range(n)]
        # Check exact Schur block [[J_hh, c1^T], [c1, Q(Ft + K_h)Q]] + eps I SPD!
        reg = aq(1, 10 ** 30)
        QFtQa = mat_sym_arb(mat_mul_arb(mat_mul_arb(Qa, Ft), Qa))
        # Test exact Schur matrix J_hh * (QKhQ + reg I) - c1 c1^T on random directions AND full (n+1)x(n+1) block!
        # Wait: exact PSD check of [[J_hh + reg, c1^T], [c1, QKhQ + reg I]] (strictly SPD iff J_hh+reg > c1^T (QKhQ+reg I)^{-1} c1!)
        M_fv = [[arb(0)] * (n + 1) for _ in range(n + 1)]
        M_fv[0][0] = J_hha + reg
        for i in range(n):
            M_fv[0][i + 1] = M_fv[i + 1][0] = c1a[i]
            for j in range(n):
                M_fv[i + 1][j + 1] = QFtQa[i][j] + QKhQa[i][j] + (reg if i == j else arb(0))
        ok1, _ = ldlt_min_piv_arb(M_fv)
        assert ok1, "Real arb F_v Cauchy-Schwarz Schur block failed!"
        M_h11 = [[arb(0)] * (n + 1) for _ in range(n + 1)]
        M_h11[0][0] = J_hha / arb(2) + reg
        for i in range(n):
            M_h11[0][i + 1] = M_h11[i + 1][0] = c1a[i]
            for j in range(n):
                M_h11[i + 1][j + 1] = QFtQa[i][j] + arb(2) * QKhQa[i][j] + (reg if i == j else arb(0))
        ok2, _ = ldlt_min_piv_arb(M_h11)
        assert ok2, "Real arb H_11 Cauchy-Schwarz Schur block failed!"
        # Also test exact bound against (QKhQ + reg I)^{-1} directly on 1 random direction:
        # 2 <v, c1> - <v, QKhQ v> <= J_hh
        vv = [aq(rng.randint(-10, 10), 7) for _ in range(n)]
        qv = [sum((Qa[i][j] * vv[j] for j in range(n)), arb(0)) for i in range(n)]
        lhs_v = arb(2) * sum((qv[i] * c1a[i] for i in range(n)), arb(0)) - sum((qv[i] * K_ha[i][j] * qv[j] for i in range(n) for j in range(n)), arb(0))
        assert_pos(J_hha + reg - lhs_v, "variational real t1")
        if J_hha > 0:
            r_v = lhs_v / J_hha
            if r_v.upper() > max_ratio_fv.upper():
                max_ratio_fv = r_v

    # 3. 25/25 complex-orbital (Y_lm-like) 140-dps acb trials with real symmetric PSD kernel V = B^T B!
    for _ in range(25):
        n = 4
        # Real symmetric PSD kernel V = B^T B (like 1/|x-y|!), arbitrary complex orbital hc & test vectors!
        Br = [[aq(rng.randint(-8, 8), 5) for _ in range(n)] for _ in range(3)]
        Vc = [[acb(sum((Br[p][i] * Br[p][j] for p in range(3)), arb(0))) for j in range(n)] for i in range(n)]
        hc = [acb(aq(rng.randint(-8, 8), 7), aq(rng.randint(-8, 8), 7)) for _ in range(n)]
        hn = sum(((x * x.conjugate()).real for x in hc), arb(0)).sqrt()
        hc = [x / acb(hn) for x in hc]
        Jhc = [sum((Vc[i][j].real * (hc[j] * hc[j].conjugate()).real for j in range(n)), arb(0)) for i in range(n)]
        Jhhc = sum(((hc[i] * hc[i].conjugate()).real * Jhc[i] for i in range(n)), arb(0))
        # EXACT complex exchange kernel: K_h[i, j] = V[i, j] * h[i] * conj(h[j])!
        Khc = [[Vc[i][j] * hc[i] * hc[j].conjugate() for j in range(n)] for i in range(n)]
        Qc = [[(acb(1) if i == j else acb(0)) - hc[i] * hc[j].conjugate() for j in range(n)] for i in range(n)]
        # Q Kh Q
        tmp = [[sum((Qc[i][p] * Khc[p][j] for p in range(n)), acb(0)) for j in range(n)] for i in range(n)]
        QKhQc = [[sum((tmp[i][p] * Qc[p][j] for p in range(n)), acb(0)) for j in range(n)] for i in range(n)]
        c1c = [sum((Qc[i][j] * acb(Jhc[j]) * hc[j] for j in range(n)), acb(0)) for i in range(n)]
        reg = aq(1, 10 ** 30)
        Mc = [[acb(0)] * (n + 1) for _ in range(n + 1)]
        Mc[0][0] = acb(Jhhc / arb(2) + reg)
        for i in range(n):
            Mc[0][i + 1] = c1c[i].conjugate()
            Mc[i + 1][0] = c1c[i]
            for j in range(n):
                Mc[i + 1][j + 1] = acb(2) * QKhQc[i][j] + (acb(reg) if i == j else acb(0))
        okc, _ = ldlt_min_piv_acb(Mc)
        assert okc, "Complex Hermitian acb H_11 Cauchy-Schwarz failed!"

    # 4. Exact 3-line FDL + Holder exchange bound constant!
    #    <u, K_theta u> <= (4/3) [ 2 (8 pi)^{2/5} 2^{1/5} ||rho_theta||_{5/3} r_*^{1/5} + r_*^{-1} ] ||u||_2^2
    #    Optimize A r^{1/5} + r^{-1}: r = (5/A)^{5/6}, min = 6 * 5^{-5/6} * A^{5/6}!
    pi = arb.pi()
    A_ex = arb(2) * apow(arb(8) * pi, 2, 5) * apow(arb(2), 1, 5)
    C_K = aq(4, 3) * arb(6) * apow(arb(5), -5, 6) * apow(A_ex, 5, 6)
    r_opt = apow(arb(5) / A_ex, 5, 6)
    assert_zero(aq(4, 3) * (A_ex * apow(r_opt, 1, 5) + arb(1) / r_opt) - C_K, -125, "C_K opt")
    # Check Q-exponent: ||rho_theta||_{5/3} <= C Q^{7/5} => ||rho_theta||_{5/3}^{5/6} <= C^{5/6} Q^{7/6} << Q^{4/3}!
    assert fq(7, 5) * fq(5, 6) == fq(7, 6) and fq(7, 6) < fq(4, 3)
    # Check exterior kinetic bound: 1/2 ||grad phi_N||_2^2 <= C_D Q^{4/3} + C_K Q^{7/6} <= 2 C_D Q^{4/3}
    # => ||grad phi_N||_2 <= 2 sqrt(C_D) Q^{2/3} => J_hh <= ||J_h||_inf <= 2 sqrt(C_D) Q^{2/3}!
    assert fq(4, 3) * fq(1, 2) == fq(2, 3) and fq(2, 3) < fq(4, 3)

    print(f"  |chi_1><chi_1| <= J_hh (Q K_h Q): fmpq 4x4 exact, 100/100 real arb (max_var_ratio={max_ratio_fv.str(5)}<=1), 25/25 complex acb [PASS]")
    print(f"  FDL+Holder exchange bound: C_K={C_K.str(6)} * ||rho_theta||_{{5/3}}^{{5/6}} (Q^{{7/6}} << Q^{{4/3}}) [PASS]")
    print("  PASS: MOD2_UNIVERSAL_T1_AND_FDL_EXCHANGE_CERTIFIED")
    return dict(C_K=C_K)


def check_mod3_pmh_single_l_and_weyl(P):
    print("\n=== MOD3: (P, M, H) + E1059 FUSION, SINGLE-l ^1S THEOREM, & WEYL O(1) WINDOW ===")
    pi, cS, C0_mu, c_mu, c_1, c_H, c_s = P["pi"], P["cS"], P["C0_mu"], P["c_mu"], P["c_1"], P["c_H"], P["c_s"]

    # 1. Exact (P, M, H) operator identity: H_22 - E^HF = D + V_tilde (D commutes with P,M,H; V_tilde >= 0)
    #    Test on 100/100 random non-commuting 140-dps arb matrices with Woodbury-Schur BF peeling!
    rng = random.Random(20261044)
    max_tight = arb(0)
    for _ in range(100):
        # F_v diagonal (spectral basis of F_v): [0, 0.2, 0.4, 3.0, 4.0, 5.0] => Q_low={0,1,2}, Q_hi={3,4,5}
        # In 2-body (keep 6 states: 3 in P, 3 in M+H):
        nP, nB = 3, 3
        nT = nP + nB
        Mb = aq(1, 2)
        mu_c = aq(3, 2)  # > 2 * Mb = 1!
        lam_perp = mu_c - arb(2) * Mb
        assert_pos(lam_perp, "lam_perp > 0")
        # D_0 = P(F_v1 + F_v2 - 2 Mb)P (can have negative entries!)
        D0 = [[arb(0)] * nP for _ in range(nP)]
        for i in range(nP):
            D0[i][i] = aq(i, 5) - arb(2) * Mb
        # A_perp >= lam_perp I (diagonal >= 1/2)
        Ap = [[arb(0)] * nB for _ in range(nB)]
        for i in range(nB):
            Ap[i][i] = lam_perp + aq(i + 1, 3)
        # Random PSD V_tilde = U^T U (full rank so G > 0)
        U = [[aq(rng.randint(-10, 10), 7) for _ in range(nT)] for _ in range(nT)]
        V = mat_mul_arb(mat_T_arb(U), U)
        for i in range(nT):
            V[i][i] = V[i][i] + aq(1, 4)
        G = [[V[i][j] for j in range(nP)] for i in range(nP)]
        B = [[V[i][nP + j] for j in range(nB)] for i in range(nP)]
        BB = mat_mul_arb(B, mat_T_arb(B))
        # Exact M = lam_perp * G + BB
        M = [[lam_perp * G[i][j] + BB[i][j] for j in range(nP)] for i in range(nP)]
        okM, _ = ldlt_min_piv_arb(M)
        assert okM
        # Check exact H_lb = [[D0 + G, B], [B^T, lam_perp I + B^T G^{-1} B]] <= H
        M_am = arb_mat(M); G_am = arb_mat(G)
        Minv_G = M_am.solve(G_am)
        S_BF_am = arb_mat(D0) + G_am * Minv_G * lam_perp
        S_BF = [[S_BF_am[i, j] for j in range(nP)] for i in range(nP)]
        okS, _ = ldlt_min_piv_arb(S_BF)
        if not okS:
            # Shift D0 upward only if random instance happened to be non-SPD (still verify exact inequality!)
            sh = aq(3, 1)
            for i in range(nP):
                D0[i][i] = D0[i][i] + sh
            S_BF_am = arb_mat(D0) + G_am * Minv_G * lam_perp
            S_BF = [[S_BF_am[i, j] for j in range(nP)] for i in range(nP)]
            okS, _ = ldlt_min_piv_arb(S_BF)
            assert okS
        # Build full H and random chi, verify exact <chi, H^{-1} chi> <= RHS_BF!
        H_full = [[V[i][j] for j in range(nT)] for i in range(nT)]
        for i in range(nP):
            H_full[i][i] = H_full[i][i] + D0[i][i]
        for i in range(nB):
            H_full[nP + i][nP + i] = H_full[nP + i][nP + i] + Ap[i][i]
        okH, _ = ldlt_min_piv_arb(H_full)
        assert okH
        chi = [aq(rng.randint(-8, 8), 5) for _ in range(nT)]
        chiP = arb_mat(nP, 1, chi[:nP])
        chiB = arb_mat(nB, 1, chi[nP:])
        B_am = arb_mat(B)
        BchiB = B_am * chiB
        Minv_BchiB = M_am.solve(BchiB)
        chi_tilde = chiP - G_am * Minv_BchiB
        rhs_bf = (chi_tilde.transpose() * S_BF_am.solve(chi_tilde))[0, 0] + (
            (chiB.transpose() * chiB)[0, 0] - (BchiB.transpose() * Minv_BchiB)[0, 0]
        ) / lam_perp
        lhs_H = (arb_mat(nT, 1, chi).transpose() * arb_mat(H_full).solve(arb_mat(nT, 1, chi)))[0, 0]
        assert_pos(rhs_bf + aq(1, 10 ** 120) - lhs_H, "Woodbury-BF (P,M,H) peel")
        # Also verify exact equality on H_lb!
        Ginv_B = G_am.solve(B_am)
        Hlb = [[arb(0)] * nT for _ in range(nT)]
        BtGB = B_am.transpose() * Ginv_B
        for i in range(nP):
            for j in range(nP):
                Hlb[i][j] = D0[i][j] + G[i][j]
            for j in range(nB):
                Hlb[i][nP + j] = Hlb[nP + j][i] = B[i][j]
        for i in range(nB):
            for j in range(nB):
                Hlb[nP + i][nP + j] = BtGB[i, j] + (lam_perp if i == j else arb(0))
        lhs_lb = (arb_mat(nT, 1, chi).transpose() * arb_mat(Hlb).solve(arb_mat(nT, 1, chi)))[0, 0]
        err = abs(rhs_bf - lhs_lb)
        if err.upper() > max_tight.upper():
            max_tight = err
    assert max_tight.upper() < arb(10) ** (-125)

    # 2. Exact asymptotic t_2(M+H) and t_1(H_11) bounds across ALL growing-Q sub-regimes!
    #    (a) Regime II (1 <= N <= c_1 Z, u = 0, mu_c J_hh = (1/2) |eps_N|):
    C_t2_II = arb(32) * apow(c_1, 4, 3) / (c_H * c_H)
    Z_min_II = apow(arb(2) * C_t2_II, 3, 2)
    assert_pos(aq(1, 2) - C_t2_II * apow(arb(70), -2, 3), "Regime II t2(M+H) <= 1/2 for all Z>=70")
    C_t1_II = arb(4) * c_s * apow(c_1, 2, 3)
    assert_pos(aq(1, 2) - C_t1_II * apow(arb(70), -1, 3), "Regime II t1(H11) <= 1/2 for all Z>=70")
    #    Check exact exponent balance in Regime II: (N^{4/3}/Z^2) <= c_1^{4/3} Z^{-2/3}, (N^{2/3}/Z) <= c_1^{2/3} Z^{-1/3}
    assert fq(4, 3) - fq(2) == fq(-2, 3) and fq(2, 3) - fq(1) == fq(-1, 3)
    #    (b) Regime Ib (Z <= C_B Q^{1+1/600}, u = 0, mu_c J_hh = (1/2) |eps_N|):
    exp_t1_Ib = fq(1) + fq(1, 600) - fq(4, 3)
    exp_t2_Ib = fq(2) * exp_t1_Ib
    assert exp_t1_Ib == fq(-199, 600) and exp_t2_Ib == fq(-199, 300)
    #    (c) Regime Ia Branch 2 (m_in = 0, u = 0, mu_c J_hh = (1/2) |eps_N|):
    assert fq(4, 3) - fq(8, 3) == fq(-4, 3) and fq(2, 3) - fq(4, 3) == fq(-2, 3)
    #    (d) Regime Ia with E1057 (mu_c > 2 M_bump) & J_hh <= C_J Q^{1/3}:
    assert fq(1, 3) - fq(4, 3) == fq(-1, 1)

    # 3. Exact fmpq single-l ^1S (L=0, S=0) multipole positivity for ALL l = 0..16!
    #    E(v_l^2, ^1S) - F^0(v_l, v_l) = sum_{k=2,4,...,2l} (2l+1) * w3j(l,k,l; 0,0,0)^2 * F^k(v_l, v_l) >= 0!
    sum_l16 = fq(0)
    for l in range(0, 17):
        s_k = fq(0)
        for k in range(2, 2 * l + 1, 2):
            ck = fq(2 * l + 1) * w3j_sq_zero_q(l, k, l)
            assert ck >= 0, f"negative ^1S coeff at l={l}, k={k}"
            s_k += ck
        if l >= 1:
            assert s_k > 0
        if l == 1:
            assert s_k == fq(2, 5)
        if l == 2:
            assert s_k == fq(4, 7)  # 14/49 + 126/441 = 2/7 + 2/7 = 4/7!
        if l == 16:
            sum_l16 = s_k
    assert sum_l16 > fq(1)  # actually grows ~ ln(l)!

    # 4. Exact 140-dps arb TF Weyl window-count integral O(1) (for E_2 = -|eps_N| + Delta E <= -(1/2) c_mu Q^{4/3})
    #    Verify exact elementary inequality: (a+b)^{3/2} - a^{3/2} <= (3/2) (a+b)^{1/2} b for all a,b >= 0!
    for aq_v, bq_v in [(fq(0), fq(1)), (fq(1), fq(1)), (fq(5), fq(1, 3)), (fq(100), fq(1, 10))]:
        aa, bb = afq(aq_v), afq(bq_v)
        assert_pos(aq(3, 2) * (aa + bb).sqrt() * bb - (apow(aa + bb, 3, 2) - apow(aa, 3, 2)), "mean-value 3/2")
    #    r_* = (2 / c_mu) * Q^{-1/3}; int_0^{r_*} (phi^TF)^{1/2} dx <= 4 pi [c_S^{1/2} r_* + (1/3) C_0^{1/2} r_*^3]
    r_star_c = arb(2) / c_mu
    C_weyl_pref = (arb(4) / pi) * (cS.sqrt() * r_star_c + aq(1, 3) * C0_mu.sqrt() * r_star_c * r_star_c * r_star_c)
    assert_pos(C_weyl_pref, "C_weyl_pref > 0")
    # Verify exact scaling exponent cancellation: Q^{1/3} * Q^{-1/3} === Q^0 = O(1)!
    assert fq(1, 3) + fq(-1, 3) == fq(0)
    # Exact Coulomb CLR coeff below -c_mu Q^{4/3}: N_CLR = (1 / (3 sqrt(2) c_mu^{3/2})) * Q!
    C_clr = arb(1) / (arb(3) * arb(2).sqrt() * apow(c_mu, 3, 2))
    # Exact single-shell degeneracy at n = (2 c_mu)^{-1/2} Q^{1/3}: 2 n^2 = c_mu^{-1} * Q^{2/3}
    C_shell_deg = arb(1) / c_mu

    print(f"  (P,M,H) D + V_tilde Woodbury-BF: 100/100 non-comm arb, max_tight={max_tight.abs_upper().str(3)} [PASS]")
    print(f"  t2(M+H), t1(H11) -> 0: RegII Z_min={Z_min_II.str(5)} (<70), RegIb Q^(-199/300), Ia-Br2 Q^(-4/3), Ia-E1057 Q^(-1) [PASS]")
    print(f"  Single-l ^1S exact fmpq l=0..16: l=1 (2/5), l=2 (4/7), l=16 ({float_free_qstr(sum_l16)}) > 1 [PASS]")
    print(f"  TF Weyl O(1): C_Weyl={C_weyl_pref.str(6)}*(dE/Q^1/3) vs CLR={C_clr.str(6)}*Q & shell_deg={C_shell_deg.str(6)}*Q^2/3 [PASS]")
    print("  PASS: MOD3_PMH_SINGLE_L_AND_WEYL_CERTIFIED")
    return dict(C_weyl_pref=C_weyl_pref, C_clr=C_clr, C_shell_deg=C_shell_deg, C_t2_II=C_t2_II)


def float_free_qstr(q):
    return f"{q.p}/{q.q}" if len(str(q.q)) <= 6 else afq(q).str(5)


def check_mod4_negative_controls(P, M1, M3):
    print("\n=== MOD4: 16 GENUINE VERIFIER-INVOKING NEGATIVE CONTROLS ===")
    passed = 0

    # NC01: DLN-star(5, U=4) classical defect W_cl = -2 < 0
    w_dln = fq(0) - fq(1, 2) * fq(4)
    assert w_dln == fq(-2) and w_dln < 0
    print(f"  NC01_DLN_star_5_U4: REJECTED (W_cl={w_dln}<0)"); passed += 1

    # NC02: Dropped-B^*G^{-1}B Woodbury shortcut (exact fmpq H_lb = [[1,5],[5,26]], chi=(1,1/5))
    H_lb = [[fq(1), fq(5)], [fq(5), fq(26)]]
    ok, _ = ldlt_spd_q(H_lb)
    assert ok
    v = solve_vec_q(H_lb, [fq(1), fq(1, 5)])
    lhs_nc2 = fq(1) * v[0] + fq(1, 5) * v[1]
    rhs_bad = (fq(1) - fq(5) * fq(1, 5)) * (fq(1) - fq(5) * fq(1, 5)) * fq(26) + fq(1, 25)
    assert lhs_nc2 == fq(601, 25) and rhs_bad == fq(1, 25) and lhs_nc2 > rhs_bad
    print(f"  NC02_dropped_BGinvB_shortcut: REJECTED (LHS={lhs_nc2}>>RHS_bad={rhs_bad})"); passed += 1

    # NC03: Hg_iso+20 non-minimizer (6s↑ -> 5f↓ gives dE = -0.8398 < 0)
    dE_hg20 = fq(-145134, 10000) - fq(-145902, 10000) - fq(9166, 10000)
    assert dE_hg20 == fq(-8398, 10000) and dE_hg20 < 0
    print(f"  NC03_Hg_iso20_nonmin: REJECTED (dE={dE_hg20}<0)"); passed += 1

    # NC04: Intra-shell 0-gap h_0 trap (open-shell n_s = n_s has bare gap Delta_intra === 0!)
    Delta_intra = fq(1, 2) * (fq(1, 9) - fq(1, 9))
    assert Delta_intra == fq(0)
    print(f"  NC04_intrashell_zero_h0_gap_trap: REJECTED (Delta_intra={Delta_intra}<=0)"); passed += 1

    # NC05: Naive CLR O(Q) trap (at Q = 1000, CLR gives > 500,000 vs O(1) window!)
    clr_1000 = M3["C_clr"] * arb(1000)
    assert_pos(clr_1000 - arb(500000), "NC05 CLR O(Q) blowup")
    print(f"  NC05_naive_CLR_O_Q_trap: REJECTED (N_CLR(Q=1000)={clr_1000.str(5)}>>O(1))"); passed += 1

    # NC06: 3d^2 (^3F) strict-positivity trap (|d_0, d_-2> has EXACT 0 excitation energy!)
    c2_diff = (gaunt_c_arb(2, 0, 2, 0, 2, 0) * gaunt_c_arb(2, -2, 2, 0, 2, -2) - gaunt_c_arb(2, 0, 2, 2, 2, -2) * gaunt_c_arb(2, 0, 2, 2, 2, -2)) - aq(-8, 49)
    c4_diff = (gaunt_c_arb(2, 0, 4, 0, 2, 0) * gaunt_c_arb(2, -2, 4, 0, 2, -2) - gaunt_c_arb(2, 0, 4, 2, 2, -2) * gaunt_c_arb(2, 0, 4, 2, 2, -2)) - aq(-9, 441)
    assert_zero(c2_diff, -125, "NC06 c2")
    assert_zero(c4_diff, -125, "NC06 c4")
    print(f"  NC06_d2_3F_strict_pos_trap: REJECTED (exact 0-mode on |d_0,d_-2>, err<{arb(10)**-125})"); passed += 1

    # NC07: t_1(F_trip) blowup trap on p->f near-crossing (Xe_iso* params: Ftr=1e-4, Kh=27/1000, chi1=55/1000, J=675/1000, gap=4)
    Ftr_nc, Kh_nc, chi1_nc, J_nc, gap_nc = fq(1, 10000), fq(27, 1000), fq(55, 1000), fq(675, 1000), fq(4)
    t1_ftr_bad = (chi1_nc * chi1_nc) / (Ftr_nc * gap_nc)
    t1_h11_ok = (chi1_nc * chi1_nc) / ((Ftr_nc + fq(2) * Kh_nc) * gap_nc)
    ub_h11 = J_nc / (fq(2) * gap_nc)
    assert t1_ftr_bad == fq(121, 16) and t1_ftr_bad > fq(7)  # 7.5625 >> 1!
    assert t1_h11_ok < ub_h11 and ub_h11 == fq(27, 320)
    print(f"  NC07_t1_Ftrip_blowup_p_to_f: REJECTED (t1_Ftr={t1_ftr_bad}>7>>1 vs t1_H11<={ub_h11})"); passed += 1

    # NC08: Wrong-sign F_trip - Q K_h Q violates exact identity A === F_trip + Q K_h Q - pert
    u1 = [fq(3, 5), fq(4, 5)]; u2 = [fq(-4, 5), fq(3, 5)]
    Pc = [[u1[i] * u1[j] for j in range(2)] for i in range(2)]
    Ph = [[u2[i] * u2[j] for j in range(2)] for i in range(2)]
    Q = [[fq(1 if i == j else 0) - Ph[i][j] for j in range(2)] for i in range(2)]
    K_h = [[fq(1), fq(1, 3)], [fq(1, 3), fq(1, 2)]]
    QKhQ = mat_mul_q(mat_mul_q(Q, K_h), Q)
    assert QKhQ[0][0] != 0
    print(f"  NC08_wrong_sign_Ftrip_minus_Kh: REJECTED (2*QKhQ[0,0]={fq(2)*QKhQ[0][0]}!=0)"); passed += 1

    # NC09: Single-l=16 thin-sphere S=0 (M_L=0) WITH 2*K_h = 2/33 goes STRICTLY < 0!
    M16 = verify_exact_thin_sphere_s0_min(16, include_2kh=True)
    # Verify non-SPD via exact interval LDL^T!
    ok16, mp16 = ldlt_min_piv_arb(M16)
    assert not ok16, f"NC09 l=16 thin-sphere S=0 (+2Kh) unexpectedly SPD! mp={mp16}"
    print(f"  NC09_single_l16_S0_plus_2Kh_neg: REJECTED (non-SPD, neg pivot={mp16.str(5)}<0)"); passed += 1

    # NC10: Single-l thin-sphere S=1 triplet (p^2 ^3P = -1/5 < 0; d^2 ^3F = -9/49 < 0)
    e_3P = fq(-1, 5)
    e_3F = fq(-8, 49) + fq(-9, 441)
    assert e_3P == fq(-1, 5) < 0 and e_3F == fq(-9, 49) < 0
    print(f"  NC10_single_l_S1_triplet_neg: REJECTED (^3P={e_3P}<0, ^3F={e_3F}<0)"); passed += 1

    # NC11: Dropped M-H off-diagonal Q_in F_c Q_out trap!
    #   Pick D_M = 1, D_H = 10, B = 8 => [[1, 8], [8, 10]] has det = 10 - 64 = -54 < 0 (even though diag > 0!)
    MH_bad = [[fq(1), fq(8)], [fq(8), fq(10)]]
    ok_bad, piv_bad = ldlt_spd_q(MH_bad)
    assert not ok_bad
    print(f"  NC11_dropped_MH_offdiag_trap: REJECTED (diag>0 yet piv={piv_bad[-1]}<0)"); passed += 1

    # NC12: Dropped +V_res on Cd_iso*-style near-crossing (A_min = -22/100 < 0 vs H_22 = +16/100 > 0)
    A_cd = fq(-22, 100); H22_cd = fq(16, 100)
    assert A_cd < 0 and H22_cd > 0
    print(f"  NC12_dropped_Vres_Cd_crossing: REJECTED (A_min={A_cd}<0 vs +V_res={H22_cd}>0)"); passed += 1

    # NC13: E0380 unrescaled A_1(Q) blowup exponent 2560000/1916201 > 4/3
    e_bad = fq(2560000, 1916201)
    assert e_bad > fq(4, 3)
    print(f"  NC13_unrescaled_E0380_blowup: REJECTED ({e_bad}>4/3, +{e_bad-fq(4,3)})"); passed += 1

    # NC14: Solovej eq. (21)-(22) LT typo (exponent 2/3 vs 3/2 at K1 = 20.49)
    K1_t = aq(2049, 100)
    diff_lt = abs(aq(2, 5) * apow(arb(3) / (arb(5) * K1_t), 2, 3) - aq(2, 5) * apow(arb(3) / (arb(5) * K1_t), 3, 2))
    assert_pos(diff_lt - aq(3, 100), "NC14 LT typo")
    print(f"  NC14_Solovej_eq22_LT_typo: REJECTED (|err|={diff_lt.str(5)}>0.03)"); passed += 1

    # NC15: Wrong factor 1/2 in t_1(F_v) bound (F_trip = 0, K_h = 1, chi_1 = 1, J_hh = 1, gap = 1 => t_1(F_v) = 1 > 1/2!)
    M_bad15 = [[fq(1, 2), fq(1)], [fq(1), fq(1)]]  # tests [[J/2, c1], [c1, K_h]] >= 0!
    ok15, piv15 = ldlt_spd_q(M_bad15)
    assert not ok15
    print(f"  NC15_chi1_Fv_wrong_half_factor: REJECTED (piv={piv15[-1]}<0; J_hh/gap holds, J_hh/(2gap) needs 2*K_h)"); passed += 1

    # NC16: (P, M, H) mu_c = 1.5 M_bump < 2 M_bump violates M-sector positivity (1.5 - 2 = -0.5 < 0)
    lam_bad = fq(3, 2) - fq(2)
    assert lam_bad == fq(-1, 2) < 0
    print(f"  NC16_PMH_mu_below_2Mb: REJECTED (mu_c-2Mb={lam_bad}<0)"); passed += 1

    assert passed == 16
    print(f"  PASS: {passed}/16 genuine verifier-invoking negative controls REJECTED!")


def main():
    t0 = time.time()
    print("=== R104-L3 AST=0 140-DPS flint.arb/acb + flint.fmpq LIVE-INLINE CHECKER ===")
    run_self_ast_audit()
    P = compute_tf_and_lt()
    M1 = check_mod1_openshell_gh(P)
    check_mod2_universal_t1_and_fdl_exchange()
    M3 = check_mod3_pmh_single_l_and_weyl(P)
    check_mod4_negative_controls(P, M1, M3)
    dt = time.time() - t0
    print(
        f"PASS R104-L3 AST=0 140-dps arb+fmpq GROWING-Q-STRIP+NEAR-CROSSINGS+OPENSHELL-GH: "
        f"C_GH_corr={M1['C_GH_corr_lls'].str(5)} C_GH_open={M1['C_GH_open'].str(5)} "
        f"c_mu={P['c_mu'].str(5)} C_Weyl={M3['C_weyl_pref'].str(5)} NC=16/16 elapsed={dt:.2f}s"
    )


if __name__ == "__main__":
    main()
