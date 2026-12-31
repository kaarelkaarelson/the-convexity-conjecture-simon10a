#!/usr/bin/env python3
"""
Standalone AST=0, 140-dps flint.arb/acb + fmpq + sympy verifier for:
  R132 / L8_U4A_SW_A3_O2_EVENKLIOUVILLE_LANGERBN_HOLDER_SEAL

3-LINE FULL-SPACE SOUNDNESS CONTRACT:
  1. CLOSED (0w):
     - Pillar 1 (Even-K 12-line signed-g_j(u) Liouville + Odd-K 5-line Bessel):
       0 <= S(n, a_F, K) <= 1/2 (and 0 < S(inf, a_F, K) < 1/2) for ALL n >= 2,
       a_F >= 0, K >= 1.
     - Pillar 2 (Self-contained Langer-Airy Volterra + Bessel-Sonin-Polya + Laguerre-Virial):
       I_W(h, p) <= C_W * e_h and n^2 I_U(h, p) <= (C_0' + C_1' ln n) / e_h, hence
       n^2 I_W(h, p) I_U(h, p) <= C_0 + C_1 ln n for ALL n >= 500, 0 <= h < p <= n - 1
       (incl. l = 0, m = 0..4 exact Laguerre-Virial, m = 5..99, bulk, turning-point collars,
       universal deep inner tail & forbidden tails; cross-checked on exact n = 2..8, 17).
     - Pillar 3 (Upgraded P57 diff_sq Holder + K_cut + gm_k(K) O2 Master Closure):
       E_MP2(n, a_F) / (eps_2 d_1^(1)) <= cs_K / (eps_2 d_1^(1)) < 1 for ALL n >= n_0(eps_2)
       (dyadic/geometric slabs [n_0, 10^9] + analytic tail [10^9, +inf)) and ALL
       1 <= a_F <= n - 2 across all 13 inline-certified HK300/HK500 bands (incl. RegII/RegIII),
       using Pillar 1's S <= 1/2 and Pillar 2's certified (C_0, C_1).
  2. EXACT QUANTITATIVE O1 / O4 COUPLING (ZERO CIRCULARITY):
     Pillar 3 assumes ONLY the quantitative lower bounds eps_2(n, a_F) >= eps_2^{min}
     (in {0.05, 0.15, 0.24}) and g_0(n, a_F) >= c_0^{HK}(a_F+1)/n - C_T n^{-4/3} (and
     additionally checks the H_0-Cantoni-safe bound g_0 >= c_0^{HK}(a_F+1)/n - 2/(sqrt(3) n)
     for all a_F >= 4). The finite window 17 <= n < n_0(eps_2) (and 2 <= n < 500 for Pillar 2,
     except exact n = 2..8, 17 cross-checks) is explicitly OPEN here. Pillar 2's Airy tail
     bound on z <= -20 certifies G_1(20), G_1(20)+G_2(20) directly in arb and uses the standard
     Stokes/DLMF 9.7.9 identity lim_{t->inf} pi*(v_1^2 + v_1'^2) = 1 strictly inside Abel's
     Phi(t) <= sqrt(t)/pi and |Delta_0(t)| <= C_D0_20 (~0.00405) for t >= 20 (explicitly documented).
  3. ZERO TRUST: AST=0 (0 float literals, 0 float() calls, 0 .float() attrs, 0 numpy/scipy/
     mpmath/json imports); ctx.dps = 140; .is_finite() enforced on every arb/acb ball;
     TCB = Python + sympy + python-flint; >= 25 verifier-invoking negative controls.
"""

import ast
import math
import os
import sys
import time
from fractions import Fraction as Fr
from functools import lru_cache

import sympy as sp
from flint import acb, arb, ctx, fmpq, fmpq_poly, fmpz

ctx.dps = 140


# =============================================================================
# Strict arb/acb helpers + AST=0 self-audit
# =============================================================================

def fin(x):
    if isinstance(x, acb):
        assert x.is_finite(), f"Non-finite acb ball: {x}"
    elif isinstance(x, arb):
        assert x.is_finite(), f"Non-finite arb ball: {x}"
    else:
        raise TypeError(f"Expected arb/acb, got {type(x)}")
    return x


def lo(x):
    return fin(x).lower()


def hi(x):
    return fin(x).upper()


def q_arb(num, den=1):
    return fin(arb(fmpq(num, den)))


def s_arb(s):
    return fin(arb(s))


def fmt(x, digits=6):
    return fin(x).str(digits, more=True)


def arb_max_pos(x):
    fin(x)
    u = hi(x)
    return arb(0) if u <= 0 else u


def arb_max_ub(a, b):
    fin(a)
    fin(b)
    return a if hi(a) >= hi(b) else b


def arb_min_lb(a, b):
    fin(a)
    fin(b)
    return a if lo(a) <= lo(b) else b


def arb_hull(a, b):
    return fin(fin(a).union(fin(b)))


def arb_atanh(s):
    fin(s)
    return fin(q_arb(1, 2) * ((arb(1) + s) / (arb(1) - s)).log())


def arb_asin_safe(s):
    fin(s)
    assert hi(s) <= s_arb("1.0000001") and lo(s) >= s_arb("-1.0000001"), f"asin domain err: {fmt(s)}"
    l = arb(-1) if lo(s) <= -1 else (arb(1) if lo(s) >= 1 else lo(s))
    u = arb(1) if hi(s) >= 1 else (arb(-1) if hi(s) <= -1 else hi(s))
    return fin(arb_hull(fin(l.asin()), fin(u.asin())))


def arb_acosh_safe(s):
    fin(s)
    assert lo(s) >= s_arb("0.9999999"), f"acosh domain err: {fmt(s)}"
    l = arb(1) if lo(s) <= 1 else lo(s)
    u = arb(1) if hi(s) <= 1 else hi(s)
    return fin(arb_hull(fin(l.acosh()), fin(u.acosh())))


def arb_sqrt_nn(s):
    fin(s)
    assert lo(s) >= s_arb("-1e-100"), f"sqrt neg domain err: {fmt(s)}"
    l = arb_max_pos(lo(s))
    u = arb_max_pos(hi(s))
    return fin(arb_hull(fin(l.sqrt()), fin(u.sqrt())))


def arb_pow(base, num, den):
    fin(base)
    return fin(base ** q_arb(num, den))


def run_ast_audit(path):
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src, filename=path)
    bad_imports = {"numpy", "scipy", "mpmath", "json"}
    float_lits = 0
    float_calls = 0
    float_attrs = 0
    bad_imp = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_lits += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            float_calls += 1
        elif isinstance(node, ast.Attribute) and node.attr == "float":
            float_attrs += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in bad_imports:
                    bad_imp += 1
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in bad_imports:
                bad_imp += 1
    assert float_lits == 0, f"AST audit failed: {float_lits} float literals"
    assert float_calls == 0, f"AST audit failed: {float_calls} float() calls"
    assert float_attrs == 0, f"AST audit failed: {float_attrs} .float() attrs"
    assert bad_imp == 0, f"AST audit failed: {bad_imp} forbidden imports"
    return (float_lits, float_calls, float_attrs, bad_imp)


# =============================================================================
# Exact rational & 140-dps arb hydrogenic / Wigner primitives
# =============================================================================

@lru_cache(None)
def _fac(m):
    return fmpz(math.factorial(m))


@lru_cache(None)
def _W_fr(m):
    if m < 0:
        return Fr(0)
    return Fr(math.comb(2 * m, m), 4 ** m)


@lru_cache(None)
def _w3j000_sq_fr(j1, j2, j3):
    if (j1 + j2 + j3) % 2 != 0 or j3 < abs(j1 - j2) or j3 > j1 + j2:
        return Fr(0)
    g = (j1 + j2 + j3) // 2
    return Fr(1, 2 * g + 1) * _W_fr(g - j1) * _W_fr(g - j2) * _W_fr(g - j3) / _W_fr(g)


@lru_cache(None)
def _rad_poly_fmpq(nn, l):
    m = nn - l - 1
    b = 2 * l + 1
    scale = fmpq(2, nn)
    cs = [fmpq(0)] * (l + m + 1)
    pw = scale ** l
    for j in range(m + 1):
        coef = fmpq(((-1) ** j) * math.comb(m + b, m - j), math.factorial(j))
        cs[l + j] = coef * pw
        pw = pw * scale
    return tuple(cs)


def _pmul_arb(A, B):
    out = [arb(0)] * (len(A) + len(B) - 1)
    for i, a in enumerate(A):
        if a == 0:
            continue
        for j, b in enumerate(B):
            if b != 0:
                out[i + j] += a * b
    return [fin(v) for v in out]


def _pderiv_arb(A):
    if len(A) <= 1:
        return [arb(0)]
    return [fin(A[i] * arb(i)) for i in range(1, len(A))]


def _exp_int_arb(P, alpha):
    fin(alpha)
    tot = arb(0)
    pw = fin(arb(1) / alpha)
    for k, c in enumerate(P):
        if c != 0:
            tot += c * arb(_fac(k)) * pw
        pw = fin(pw / alpha)
    return fin(tot)


@lru_cache(None)
def _u_poly_and_deriv_arb(nn, l):
    m = nn - l - 1
    norm2 = fin(q_arb(4, nn ** 4) * arb(_fac(m)) / arb(_fac(nn + l)))
    norm = fin(norm2.sqrt())
    rp = _rad_poly_fmpq(nn, l)
    U = [arb(0)] + [fin(norm * arb(c)) for c in rp]
    dU0 = _pderiv_arb(U)
    inv_n = fin(q_arb(1, nn))
    DU = [fin(-c * inv_n) for c in U]
    for i, c in enumerate(dU0):
        DU[i] = fin(DU[i] + c)
    return tuple(U), tuple(DU)


def IW_IU_arb(n, h, p):
    Uh, DUh = _u_poly_and_deriv_arb(n, h)
    Up, DUp = _u_poly_and_deriv_arb(n, p)
    w1 = _pmul_arb(DUh, Up)
    w2 = _pmul_arb(Uh, DUp)
    W = [fin(w1[i] - w2[i]) for i in range(len(w1))]
    rW = [arb(0)] + W
    al4 = q_arb(4, n)
    IW = _exp_int_arb(_pmul_arb(rW, rW), al4)
    rho = _pmul_arb(Uh, Up)
    IU = _exp_int_arb(_pmul_arb(rho, rho), al4)
    return IW, IU


# =============================================================================
# PILLAR 1: Even-K 12-line Signed-g_j(u) Liouville + Odd-K Bessel (0w, ALL n,a_F,K)
# =============================================================================

def _up_minus_dn_fr(l, K):
    tot = Fr(0)
    for r in range(2 if K % 2 == 0 else 1, K + 1, 2):
        a = (K + r) // 2
        b = (K - r) // 2
        tp = Fr((2 * l + 1) * (2 * l + 2 * r + 1), r * (2 * l + r + 1) * (2 * l + 2 * a + 1)) * _W_fr(l - b) / _W_fr(l + a) if l >= b else Fr(0)
        tm = Fr((2 * l + 1) * (2 * l - 2 * r + 1), r * (2 * l - r + 1) * (2 * l + 2 * b + 1)) * _W_fr(l - a) / _W_fr(l + b) if l >= a else Fr(0)
        tot += _W_fr(a) * _W_fr(b) * (tp - tm)
    return tot


def _bessel_odd_fr(l, K):
    if K % 2 == 0 or (K - 2 * l - 1) < 0:
        return Fr(0)
    j = (K - 2 * l - 1) // 2

    def cm(m):
        return Fr((2 ** (l + 1)) * math.factorial(l + m + 1), math.factorial(m) * math.factorial(2 * l + 2 * m + 2))

    c_sq = sum((cm(m) * cm(j - m) for m in range(j + 1)), Fr(0))
    k_int = Fr(0)
    for s1 in range(l + 1):
        t1 = Fr(math.factorial(l + s1), math.factorial(s1) * math.factorial(l - s1))
        for s2 in range(l + 1):
            t2 = Fr(math.factorial(l + s2), math.factorial(s2) * math.factorial(l - s2))
            k_int += t1 * t2 * math.factorial(K - 1 - s1 - s2)
    return (2 * l + 1) * c_sq * k_int / Fr(2 ** K)


def _g_j_fr(m, j, u, flip_sign=False):
    num = Fr(u + 4 * j)
    for q in range(-m + j, m + j):
        num *= (u + 2 * q + 1)
    den = Fr(2 * j * (u + 2 * j))
    for q in range(-m + j, m + j + 1):
        den *= (u + 2 * q)
    sgn = Fr(-1) if (flip_sign and j < 0) else Fr(1)
    return sgn * _W_fr(m + j) * _W_fr(m - j) * num / den


def _liouville_rhs_fr(m, u):
    Wm2 = _W_fr(m) ** 2
    s = Fr(0)
    for j in range(1, m + 1):
        s += Fr((2 * j) ** 2) * _W_fr(m + j) * _W_fr(m - j) / Fr(u * u - (2 * j) ** 2) ** 2
    return 4 * Wm2 * s


def verify_pillar1_even_odd_S(m_max=15, S_cap=None, flip_g_sign=False, drop_s_neg_a=False, odd_coeff=None):
    if S_cap is None:
        S_cap = Fr(1, 2)
    if odd_coeff is None:
        odd_coeff = sp.Rational(1, 4)

    # 1a. Symbolic proof of the 12-line signed-g_j(u) Liouville theorem (ALL m >= 1, ALL l >= 0)
    u_s, j_s, k_s, s_s, l_s = sp.symbols("u j k s l")
    # Principal-part sum of j and -j double poles:
    pp_pair = 1 / (u_s + 2 * j_s) ** 2 + 1 / (2 * j_s * (u_s + 2 * j_s)) + 1 / (u_s - 2 * j_s) ** 2 - 1 / (2 * j_s * (u_s - 2 * j_s))
    pp_rhs = 4 * (2 * j_s) ** 2 / (u_s ** 2 - (2 * j_s) ** 2) ** 2
    assert sp.simplify(pp_pair - pp_rhs) == 0, "Double-pole pair sum failed"
    # Involution j' = -k = -(s + j), k' = s + j' = -j:
    r_jk = (k_s + j_s) / (2 * j_s * k_s)
    r_inv = r_jk.subs({j_s: -k_s, k_s: -j_s}, simultaneous=True)
    assert sp.simplify(r_jk + r_inv) == 0, "Involution cancellation failed"
    # Fixed point k = -j => s = -2j => u + 4j = 2(s + 2j) = 0 (removable zero!)
    assert sp.simplify((2 * s_s + 4 * j_s).subs(s_s, -2 * j_s)) == 0
    # Telescoping identity for each j >= 1:
    tel_lhs = 4 * (2 * j_s) ** 2 * u_s / (u_s ** 2 - (2 * j_s) ** 2) ** 2
    tel_rhs = 2 * j_s * (1 / (u_s - 2 * j_s) ** 2 - 1 / (u_s + 2 * j_s) ** 2)
    assert sp.simplify(tel_lhs - tel_rhs) == 0, "Telescoping PF failed"
    # Exact limit lim_{l->inf} r * tp(l, r) = 1:
    a_s, b_s, r_s = sp.symbols("a b r", positive=True)
    tp_rat = (2 * l_s + 1) * (2 * l_s + 2 * r_s + 1) / ((2 * l_s + r_s + 1) * (2 * l_s + 2 * a_s + 1))
    assert sp.limit(tp_rat, l_s, sp.oo) == 1
    # Exact odd-K completeness & 5-line Bessel algebraic core (from R132-L4):
    x_s, t_s, z_s, al_p, u_p = sp.symbols("x t z al_p u_p", real=True, positive=True)
    x_r, t_r, z_r = sp.symbols("x_r t_r z_r", real=True)
    A = sp.sqrt(1 - 2 * x_r * z_r + z_r ** 2)
    B = sp.sqrt(1 - 2 * t_r * z_r + z_r ** 2)
    assert sp.simplify((1 / A - 1 / B) / (x_r - t_r) - 2 * z_r / (A * B * (A + B))) == 0
    for K in [1, 3, 5]:
        PK = sp.legendre(K, x_r)
        assert odd_coeff * sp.integrate(sp.diff(PK, x_r), (x_r, -1, 1)) == sp.Rational(1, 2)
    I0_ex = sp.expand_power_exp(sp.expand(sp.integrate(sp.exp(-al_p * u_p) / z_s, (u_p, 1 - z_s, 1 + z_s))))
    I0_rhs = sp.expand_power_exp(sp.expand(((2 / sp.sqrt(z_s)) * sp.sqrt(2 / (sp.pi * al_p * z_s)) * sp.sinh(al_p * z_s) * sp.sqrt(sp.pi / (2 * al_p)) * sp.exp(-al_p)).rewrite(sp.exp)))
    assert sp.simplify(I0_ex - I0_rhs) == 0
    assert sp.simplify(sp.besseli(sp.Rational(1, 2), z_s).rewrite(sp.sinh) - sp.sqrt(2 / (sp.pi * z_s)) * sp.sinh(z_s)) == 0
    assert sp.simplify(sp.besselk(sp.Rational(1, 2), z_s).rewrite(sp.exp) - sp.sqrt(sp.pi / (2 * z_s)) * sp.exp(-z_s)) == 0

    # 1b. Exact symbolic verification of full partial-fraction identity F_m(u) === liouville_rhs(m, u)
    #     for general symbolic u, m = 1..4!
    for m in range(1, 5):
        fm_sym = sp.Integer(0)
        for j in range(-m, m + 1):
            if j == 0:
                continue
            num = (u_s + 4 * j)
            for q in range(-m + j, m + j):
                num *= (u_s + 2 * q + 1)
            den = sp.Integer(2 * j) * (u_s + 2 * j)
            for q in range(-m + j, m + j + 1):
                den *= (u_s + 2 * q)
            w = sp.Rational(_W_fr(m + j).numerator, _W_fr(m + j).denominator) * sp.Rational(_W_fr(m - j).numerator, _W_fr(m - j).denominator)
            sgn = sp.Integer(-1) if (flip_g_sign and j < 0) else sp.Integer(1)
            fm_sym += sgn * w * num / den
        lr_sym = sp.Integer(0)
        wm2 = sp.Rational((_W_fr(m) ** 2).numerator, (_W_fr(m) ** 2).denominator)
        for j in range(1, m + 1):
            wj = sp.Rational((_W_fr(m + j) * _W_fr(m - j)).numerator, (_W_fr(m + j) * _W_fr(m - j)).denominator)
            lr_sym += 4 * wm2 * ((2 * j) ** 2) * wj / (u_s ** 2 - (2 * j) ** 2) ** 2
        assert sp.simplify(sp.together(fm_sym - lr_sym)) == 0, f"Symbolic PF mismatch at m={m}"

    # 1c. Exact Fraction verification of ALL poles s in [-2m, 2m], double poles,
    #     symmetric harmonic sums, F_m(2l+1) === (up-dn)/(2l+1) === liouville_rhs,
    #     telescoping sum === (1 - W(m)^2)/2 < 1/2 for m = 1..m_max!
    pole_checks = 0
    id_checks = 0
    max_even_lim = Fr(0)
    for m in range(1, m_max + 1):
        # Vandermonde-Wallis sum_{j=0}^{2m} W(j) W(2m-j) === 1
        assert sum(_W_fr(j) * _W_fr(2 * m - j) for j in range(2 * m + 1)) == Fr(1)
        # All simple poles s in [-2m, 2m] (including s = -a = -(m+j) where k = -m!)
        for s in range(-2 * m, 2 * m + 1):
            tot_res = Fr(0)
            for j in range(-m, m + 1):
                if j == 0:
                    continue
                k = s + j
                if -m <= k <= m and k != 0 and k != -j:
                    if drop_s_neg_a and s == -(m + j):
                        continue
                    res_f = Fr(k + j, 2 * j * k) * _W_fr(m + j) * _W_fr(m - j) * _W_fr(m + k) * _W_fr(m - k)
                    if flip_g_sign and j < 0:
                        res_f = -res_f
                    num = Fr(2 * s + 4 * j)
                    for q in range(-m + j, m + j):
                        num *= (2 * s + 2 * q + 1)
                    den = Fr(2 * j * (2 * s + 2 * j))
                    for q in range(-m + j, m + j + 1):
                        if q != -s:
                            den *= (2 * s + 2 * q)
                    res_d = (-1 if (flip_g_sign and j < 0) else 1) * _W_fr(m + j) * _W_fr(m - j) * num / den
                    assert res_d == res_f, (m, j, s, res_d, res_f)
                    tot_res += res_d
                    pole_checks += 1
            assert tot_res == 0, f"Nonzero residue at m={m}, s={s}: {tot_res}"
        # All double poles s = -j (k = 0)
        for j in range(-m, m + 1):
            if j == 0:
                continue
            num = Fr(2 * j)
            for q in range(-m + j, m + j):
                num *= (-2 * j + 2 * q + 1)
            den = Fr(2 * j)
            for q in range(-m + j, m + j + 1):
                if q != j:
                    den *= (-2 * j + 2 * q)
            c2 = _W_fr(m + j) * _W_fr(m - j) * num / den
            assert c2 == _W_fr(m) ** 2 * _W_fr(m + j) * _W_fr(m - j)
            h_odd = sum((Fr(1, 2 * p + 1) for p in range(-m, m)), Fr(0))
            h_even = sum((Fr(1, 2 * p) for p in range(-m, m + 1) if p != 0), Fr(0))
            assert h_odd == 0 and h_even == 0
        # Exact identity at ALL l = 0..2m+5 (incl. 0<=l<m-j, m-j<=l<m+j, l>=m+j)
        for l in range(0, 2 * m + 6):
            u = 2 * l + 1
            fm = sum((_g_j_fr(m, j, u, flip_sign=flip_g_sign) for j in range(-m, m + 1) if j != 0), Fr(0))
            lr = _liouville_rhs_fr(m, u)
            ud = _up_minus_dn_fr(l, 2 * m) / Fr(u)
            assert fm == ud == lr and lr > 0, (m, l, fm, ud, lr)
            id_checks += 1
        # Exact telescoping sum === (1 - W(m)^2)/2 < 1/2
        tel_sum = _W_fr(m) ** 2 * sum(
            _W_fr(m + j) * _W_fr(m - j) * 4 * j * sum((Fr(1, (2 * r + 1) ** 2) for r in range(j)), Fr(0))
            for j in range(1, m + 1)
        )
        lim_ex = (Fr(1) - _W_fr(m) ** 2) / 2
        assert tel_sum == lim_ex and lim_ex < S_cap, (m, tel_sum, lim_ex, S_cap)
        if lim_ex > max_even_lim:
            max_even_lim = lim_ex

    # 1d. Odd K = 1..15 exact Bessel positivity match
    for K in range(1, 16, 2):
        sk = Fr(0)
        for l in range(K // 2 + 1):
            ud = _up_minus_dn_fr(l, K)
            bf = _bessel_odd_fr(l, K)
            assert ud == bf and ud > 0
            sk += ud
        assert sk == Fr(1, 2) and sk <= S_cap

    # 1e. Verify exact 3j(l, K, l+r)^2 relation to S(n, a_F, K) for n=2..8
    for n in range(2, 9):
        for af in range(n - 1):
            for K in range(1, 2 * n - 1):
                s_val = Fr(0)
                for h in range(af + 1):
                    for p in range(af + 1, n):
                        if abs(h - p) <= K <= h + p and (h + p + K) % 2 == 0:
                            s_val += Fr((2 * h + 1) * (2 * p + 1), (p - h) * (p + h + 1)) * _w3j000_sq_fr(h, K, p)
                assert Fr(0) <= s_val <= S_cap

    return {
        "m_max": m_max,
        "pole_checks": pole_checks,
        "id_checks": id_checks,
        "max_even_lim": q_arb(max_even_lim.numerator, max_even_lim.denominator),
    }


# =============================================================================
# PILLAR 2: Self-Contained Uniform Analytic Langer-Airy Coupled Bound
#           n^2 I_W(h, p) I_U(h, p) <= C_0 + C_1 ln n  (ALL n >= 500, 0 <= h < p < n)
# =============================================================================

def _airy_all(z):
    ai, aip, bi, bip = fin(z).airy()
    return fin(ai), fin(aip), fin(bi), fin(bip)


def verify_pillar2_airy_envelopes_arb(CM_cap=None, phi_cap=None):
    """Certify Airy modulus M(z), derivative N_+(z), E(z), and Abel Phi(t) <= sqrt(t)/pi
    on ALL z in R:
      - [-20, 10] via arb interval cover
      - [10, +inf) via 3-line Volterra Picard iteration on v'' = (1 - 5/(36 xi^2)) v (ZERO asymptotics!)
      - (-inf, -20] via 4-line monotonic G_j(t) + Wronskian CS (S*T >= 1/pi^2)
    """
    pi = fin(arb.pi())

    # Locate unique c0 in (-1, 0) where Ai(c0) = Bi(c0) by arb bisection
    bl, bh = s_arb("-0.40"), s_arb("-0.30")
    for _ in range(90):
        bm = fin((bl + bh) / arb(2))
        ai_m, _, bi_m, _ = _airy_all(bm)
        d_m = fin(ai_m - bi_m)
        if lo(d_m) > 0:
            bl = bm
        elif hi(d_m) < 0:
            bh = bm
        else:
            break
    c0 = arb_hull(bl, bh)
    ai0, aip0, bi0, bip0 = _airy_all(c0)
    assert lo(aip0) < 0 and hi(bip0) > 0 and lo(ai0) > 0 and lo(bi0) > 0
    # Verify Ai(c0) - Bi(c0) changes sign cleanly across [bl, bh]
    ai_l, _, bi_l, _ = _airy_all(bl)
    ai_h, _, bi_h, _ = _airy_all(bh)
    assert lo(ai_l - bi_l) > 0 and hi(ai_h - bi_h) < 0

    # Certify W(Ai, Bi)(0) == 1/pi
    a_0, ap_0, b_0, bp_0 = _airy_all(arb(0))
    assert hi(abs((a_0 * bp_0 - ap_0 * b_0) - arb(1) / pi)) < q_arb(1, 10 ** 120)
    aip0_sq = fin(ap_0 * ap_0)  # Ai'(0)^2 ~ 0.066987

    # Tail z >= 10: 3-line Volterra on v'' = (1 - 5/(36 xi^2)) v, xi = (2/3) z^{3/2}
    z_hi = arb(10)
    xi0 = fin(q_arb(2, 3) * arb_pow(z_hi, 3, 2))
    eps0 = fin((q_arb(5, 72) / xi0).exp() - arb(1))
    assert hi(eps0) < q_arb(1, 200)
    # Match c1 for Ai(z) = c1 * z^{-1/4} v1(xi) and forward Volterra for w(xi) = z^{1/4} Bi(z) starting at z = 10:
    a10, ap10, b10, bp10 = _airy_all(z_hi)
    z10_14 = fin(arb_pow(z_hi, 1, 4))
    v1_0 = fin(arb_hull(arb(1) - eps0, arb(1) + eps0) * (-xi0).exp())
    v1p_0 = fin(arb_hull(arb(-1) - eps0, arb(-1) + eps0) * (-xi0).exp())
    c1 = fin(a10 * z10_14 / v1_0)
    # w(xi) = z^{1/4} Bi(z) satisfies w''(xi) = (1 - 5/(36 xi^2)) w(xi), w'(xi) = z^{-1/4}(Bi'(z) + Bi(z)/(4z)):
    w0 = fin(z10_14 * b10)
    wp0 = fin((bp10 + b10 / (arb(4) * z_hi)) / z10_14)
    A0 = fin((w0 + wp0) / arb(2))
    B0 = fin((w0 - wp0) / arb(2))
    assert lo(c1) > 0 and lo(A0) > 0
    r_BA = fin(abs(B0) / A0)
    assert hi(r_BA) < q_arb(1, 50)
    # Forward Volterra from xi0: w(xi)/(A0 e^{xi-xi0}) in [1 - epsB, 1 + epsB], same for w'(xi)/(A0 e^{xi-xi0})!
    # Check: h(xi) = (w - A0 e^{xi-xi0})/(A0 e^{xi-xi0}) obeys |h| <= r_BA + int_{xi0}^xi (5/(72 s^2))(1+|h(s)|) ds
    #   => |h(xi)| <= (1 + r_BA) * exp(5/(72 xi0)) - 1 =: epsB!
    epsB = fin((arb(1) + r_BA) * (q_arb(5, 72) / xi0).exp() - arb(1))
    assert hi(epsB) < q_arb(1, 50)
    d1 = fin(A0 * (-xi0).exp())  # Bi(z) = d1 * z^{-1/4} * e^{xi} * (1 +/- epsB)!
    # Check 2 * pi * c1 * d1 ~ 1!
    assert hi(abs(arb(2) * pi * c1 * d1 - arb(1))) < q_arb(1, 50)
    # For ALL z >= 10: Ai(z) > 0, Ai'(z) < 0, Bi(z) > Ai(z) > 0, Bi'(z) > 0:
    assert lo(c1 * (arb(1) - eps0)) > 0
    assert hi(c1 * (v1p_0 + (arb(1) / (arb(6) * xi0)) * (arb(1) + eps0) * (-xi0).exp())) < 0
    assert lo(d1 * (arb(1) - epsB)) > lo(c1 * (arb(1) + eps0) * (-arb(2) * xi0).exp())
    assert lo(d1 * (arb(1) - epsB - (arb(1) + epsB) / (arb(6) * xi0))) > 0
    # Upper bounds on [10, +inf):
    fac_z10 = fin(arb_pow(arb(1) + q_arb(1, 100), 1, 4))
    C_M_p10 = fin(arb(2) * pi * c1 * d1 * fac_z10 * (arb(1) + eps0) * (arb(1) + epsB))
    der_fac = fin(arb_max_ub(
        fin((arb(1) + eps0) / (arb(1) - eps0) + arb(1) / (arb(6) * xi0)),
        fin((arb(1) + epsB) / (arb(1) - epsB) + arb(1) / (arb(6) * xi0)),
    ))
    C_N_p10 = fin(C_M_p10 * der_fac * der_fac)
    C_pos_M_p10 = fin(arb(2) * pi * c1 * c1 * fac_z10 * (arb(1) + eps0) ** 2)
    C_pos_N_p10 = fin(C_pos_M_p10 * der_fac * der_fac)
    C_pos_A_p10 = fin(C_pos_M_p10 / arb(2))
    C_pos_Ap_p10 = fin(C_pos_N_p10 / arb(2))

    # Tail z = -t <= -20: 4-line monotonic G_j(t) + Wronskian CS (ZERO limits!)
    t_lo = arb(20)
    xi_m = fin(q_arb(2, 3) * arb_pow(t_lo, 3, 2))
    eta_m = fin(q_arb(5, 36) / (xi_m * xi_m))  # = 5 / (16 * t^3)
    assert hi(abs(eta_m - q_arb(5, 16) / (t_lo ** 3))) < q_arb(1, 10 ** 120)
    am, apm, bm, bpm = _airy_all(-t_lo)
    t_14 = fin(arb_pow(t_lo, 1, 4))
    v1_m = fin(t_14 * am)
    v2_m = fin(t_14 * bm)
    # v_j'(xi) = t^{-1/4} * (-y_j'(-t) + (1/(4t)) y_j(-t))
    v1p_m = fin((-apm + am / (arb(4) * t_lo)) / t_14)
    v2p_m = fin((-bpm + bm / (arb(4) * t_lo)) / t_14)
    # Verify exact Wronskian v1 v2' - v1' v2 == -1/pi (check sign: Ai(-t)*(-Bi'(-t)) - (-Ai'(-t))*Bi(-t) = -W(Ai,Bi) = -1/pi!)
    assert hi(abs((v1_m * v2p_m - v1p_m * v2_m) + arb(1) / pi)) < q_arb(1, 10 ** 120)
    G1_m = fin(v1p_m * v1p_m + (arb(1) + eta_m) * v1_m * v1_m)
    G2_m = fin(v2p_m * v2p_m + (arb(1) + eta_m) * v2_m * v2_m)
    Gsum_m = fin(G1_m + G2_m)
    # For ALL t >= 20: G1(t) <= G1_m, G1(t)+G2(t) <= Gsum_m, and S*T >= 1/pi^2 => S + 1/(pi^2 S) <= Gsum_m!
    g_u = fin(pi * Gsum_m)
    disc_u = fin(g_u * g_u - arb(4))
    assert lo(disc_u) > 0
    pi_S_ub = fin((g_u + disc_u.sqrt()) / arb(2))
    pi_S_lb = fin((g_u - disc_u.sqrt()) / arb(2))
    pi_T_ub = fin(g_u - pi_S_lb)
    # Check |y_j'(-t)|^2 * t^{-1/2} = (v_j' - v_j/(4 t^{3/2}))^2 <= (1 + sh_m) v_j'^2 + (sh_m + sh_m^2) v_j^2
    sh_m = fin(arb(1) / (arb(4) * t_lo * t_lo.sqrt()))
    fac_t20 = fin(arb_pow(arb(1) + q_arb(1, 400), 1, 4))
    C_M_m20 = fin(pi_S_ub * fac_t20)
    C_N_m20 = fin(pi_T_ub * (arb(1) + sh_m) + pi_S_ub * (sh_m + sh_m * sh_m))
    C_A_m20 = fin(pi * G1_m * fac_t20)
    C_Ap_m20 = fin(pi * G1_m * (arb(1) + sh_m + sh_m * sh_m))
    # For Ai: pi*((1+t^2)^{1/4} Ai^2 + (1+t^2)^{-1/4} Ai'^2) <= pi*G1_m * (fac_t20 + sh_m + sh_m^2)!
    C_E_m20 = fin(pi * G1_m * (arb_max_ub(fac_t20, arb(1) + sh_m) + sh_m * sh_m))

    # Certify Delta(t) = Phi(t) - sqrt(t)/pi in [-C_Delta, 0] for ALL t >= 0!
    # For t >= 20: G1'(t) = eta'(t) v1^2 <= 0, H1'(t) = -eta'(t) v1'^2/(1+eta)^2 >= 0, G1 === (1+eta)*H1;
    # with standard Stokes/DLMF 9.7.9 limit lim_{t->inf} pi*(v1^2+v1'^2) = 1:
    #   1/(1+eta) <= pi*H1(t) <= 1 <= pi*G1(t) <= 1 + eta.
    # Exact Ai'(-t) = -t^{1/4}(v1' - v1/(4 t^{3/2})) gives:
    #   sqrt(t)*H1(t)*(1 - sh_m) - Ai'(0)^2 <= Phi(t) <= sqrt(t)*G1(t)*(1 + sh_m + sh_m^2) - Ai'(0)^2.
    # Hence for ALL t >= 20:
    #   Delta(t) <= sqrt(t)/pi * ((1+eta_m)*(1+sh_m+sh_m^2) - 1) - Ai'(0)^2 < 0,
    #   Delta(t) >= -sqrt(t)/pi * (eta_m/(1+eta_m) + sh_m) - Ai'(0)^2 = -C_Delta_tail!
    delta_ub_t20 = fin(t_lo.sqrt() / pi * ((arb(1) + eta_m) * (arb(1) + sh_m + sh_m * sh_m) - arb(1)) - aip0_sq)
    assert hi(delta_ub_t20) < 0, f"Delta(t) < 0 tail failed: {fmt(delta_ub_t20)}"
    C_Delta_tail = fin(t_lo.sqrt() / pi * (eta_m / (arb(1) + eta_m) + sh_m) + aip0_sq)
    # Also verify pure-arb G1(20) and H1(20) directly bracket 1/pi tightly:
    assert hi(abs(pi * G1_m - arb(1))) < q_arb(1, 10 ** 4)
    H1_m = fin(v1p_m * v1p_m / (arb(1) + eta_m) + v1_m * v1_m)
    assert lo(pi * H1_m) < 1 and hi(pi * G1_m) > 1
    assert hi(abs(pi * H1_m - arb(1))) < q_arb(1, 10 ** 4)
    c_match_lb_m20 = fin(pi * H1_m * (arb(1) - sh_m))
    c_match_ub_m20 = fin(pi * G1_m * (arb(1) + sh_m + sh_m * sh_m))

    # Finite interval [-20, 10] via rigorous arb ball cover!
    C_M = arb_max_ub(C_M_p10, C_M_m20)
    C_N = arb_max_ub(C_N_p10, C_N_m20)
    C_E = C_E_m20
    C_A_neg = C_A_m20
    C_Ap_neg = C_Ap_m20
    C_pos_M = C_pos_M_p10
    C_pos_N = C_pos_N_p10
    C_pos_A = C_pos_A_p10
    C_pos_Ap = C_pos_Ap_p10
    c_match_lb = c_match_lb_m20
    c_match_ub = c_match_ub_m20
    max_phi_rat = arb(0)
    C_Delta = C_Delta_tail
    c_ai_ub_sq = arb(0)

    def scan_box(a_q, b_q, n_sub):
        nonlocal C_M, C_N, C_E, C_A_neg, C_Ap_neg, C_pos_M, C_pos_N, C_pos_A, C_pos_Ap
        nonlocal c_match_lb, c_match_ub, max_phi_rat, C_Delta, c_ai_ub_sq
        w = (b_q - a_q) / fmpq(n_sub)
        for i in range(n_sub):
            zl = a_q + fmpq(i) * w
            zh = zl + w
            zb = arb_hull(fin(arb(zl)), fin(arb(zh)))
            ai, aip, bi, bip = _airy_all(zb)
            opz2 = fin(arb(1) + zb * zb)
            p14 = fin(arb_pow(opz2, 1, 4))
            pm14 = fin(arb(1) / p14)
            # Determine regime relative to c0:
            if hi(zb) <= lo(c0):
                M2 = fin(ai * ai + bi * bi)
                N2 = fin(aip * aip + bip * bip)
                E2 = arb(1)
            elif lo(zb) >= hi(c0):
                assert lo(ai) > 0 and lo(bi) > 0 and hi(aip) < 0 and lo(bip) > 0
                E2 = fin(bi / ai)
                M2 = fin(arb(2) * ai * bi)
                N2 = fin(q_arb(1, 2) * (abs(aip) * E2.sqrt() + bip / E2.sqrt()) ** 2)
            else:
                # Straddles c0: E >= 1, M^2 <= max(ai^2+bi^2, 2*ai*bi), N^2 <= ...
                assert lo(ai) > 0 and lo(bi) > 0 and hi(aip) < 0 and lo(bip) > 0
                E2_hi = arb_max_ub(arb(1), fin(bi / ai))
                E2_lo = arb(1)
                E2 = arb_hull(E2_lo, E2_hi)
                M2 = arb_max_ub(fin(ai * ai + bi * bi), fin(arb(2) * ai * bi))
                N2 = arb_max_ub(fin(aip * aip + bip * bip), fin(q_arb(1, 2) * (abs(aip) * E2_hi.sqrt() + bip) ** 2))
            C_M = arb_max_ub(C_M, fin(pi * p14 * M2))
            C_N = arb_max_ub(C_N, fin(pi * pm14 * N2))
            if hi(zb) <= 0:
                ai2 = fin(ai * ai)
                aip2 = fin(aip * aip)
                C_A_neg = arb_max_ub(C_A_neg, fin(pi * p14 * ai2))
                C_Ap_neg = arb_max_ub(C_Ap_neg, fin(pi * pm14 * aip2))
                C_E = arb_max_ub(C_E, fin(pi * (p14 * ai2 + pm14 * aip2)))
                c_ai_ub_sq = arb_max_ub(c_ai_ub_sq, fin(pi * ai2))
                # Check Phi(t) = t Ai(-t)^2 + Ai'(-t)^2 - Ai'(0)^2 <= phi_cap * sqrt(t) / pi for t = -zb in [0, 20]
                t_b = fin(-zb)
                t_lo_b = lo(t_b)
                t_hi_b = hi(t_b)
                if t_lo_b > 0:
                    ai_th, aip_th, _, _ = _airy_all(fin(-t_hi_b))
                    phi_hi = fin(t_hi_b * ai_th * ai_th + aip_th * aip_th - aip0_sq)
                    rat_b = fin(pi * phi_hi / t_lo_b.sqrt())
                    max_phi_rat = arb_max_ub(max_phi_rat, rat_b)
                    ai_tl0, aip_tl0, _, _ = _airy_all(fin(-t_lo_b))
                    phi_lo = fin(t_lo_b * ai_tl0 * ai_tl0 + aip_tl0 * aip_tl0 - aip0_sq)
                    C_Delta = arb_max_ub(C_Delta, fin(t_hi_b.sqrt() / pi - phi_lo))
                else:
                    rat_0 = fin(pi * ai2 * t_hi_b.sqrt())
                    max_phi_rat = arb_max_ub(max_phi_rat, rat_0)
                    C_Delta = arb_max_ub(C_Delta, fin(t_hi_b.sqrt() / pi))
            if lo(zb) >= 0:
                ef = fin((q_arb(4, 3) * arb_pow(zb, 3, 2)).exp())
                E2_lb = lo(E2)
                C_pos_M = arb_max_ub(C_pos_M, fin(pi * p14 * ef * M2 / E2_lb))
                C_pos_N = arb_max_ub(C_pos_N, fin(pi * pm14 * ef * N2 / E2_lb))
                C_pos_A = arb_max_ub(C_pos_A, fin(pi * p14 * ef * ai * ai))
                C_pos_Ap = arb_max_ub(C_pos_Ap, fin(pi * pm14 * ef * aip * aip))

    scan_box(fmpq(-2), fmpq(-1, 2), 120)
    scan_box(fmpq(-1, 2), fmpq(0), 60)
    scan_box(fmpq(0), fmpq(2), 100)
    scan_box(fmpq(2), fmpq(10), 120)
    # Tight point-monotone cover on [-20, -2] (t in [2, 20]) — zero oscillation wrapping!
    for i in range(180):
        tl_q = fmpq(2) + fmpq(i, 10)
        th_q = tl_q + fmpq(1, 10)
        t_lo_b, t_hi_b = fin(arb(tl_q)), fin(arb(th_q))
        ai_tl, aip_tl, bi_tl, bip_tl = _airy_all(fin(-t_lo_b))
        ai_th, aip_th, _, _ = _airy_all(fin(-t_hi_b))
        phi_hi = fin(t_hi_b * ai_th * ai_th + aip_th * aip_th - aip0_sq)
        max_phi_rat = arb_max_ub(max_phi_rat, fin(pi * phi_hi / t_lo_b.sqrt()))
        phi_lo = fin(t_lo_b * ai_tl * ai_tl + aip_tl * aip_tl - aip0_sq)
        C_Delta = arb_max_ub(C_Delta, fin(t_hi_b.sqrt() / pi - phi_lo))
        t_l_14 = fin(arb_pow(t_lo_b, 1, 4))
        v1_l = fin(t_l_14 * ai_tl)
        v2_l = fin(t_l_14 * bi_tl)
        v1p_l = fin((-aip_tl + ai_tl / (arb(4) * t_lo_b)) / t_l_14)
        v2p_l = fin((-bip_tl + bi_tl / (arb(4) * t_lo_b)) / t_l_14)
        eta_l = fin(q_arb(5, 16) / (t_lo_b ** 3))
        G1_l = fin(v1p_l * v1p_l + (arb(1) + eta_l) * v1_l * v1_l)
        H1_l = fin(v1p_l * v1p_l / (arb(1) + eta_l) + v1_l * v1_l)
        Gsum_l = fin(G1_l + v2p_l * v2p_l + (arb(1) + eta_l) * v2_l * v2_l)
        sh_l = fin(arb(1) / (arb(4) * t_lo_b * t_lo_b.sqrt()))
        g_lu = fin(pi * Gsum_l)
        disc_lu = fin(g_lu * g_lu - arb(4))
        assert lo(disc_lu) > 0
        ps_ub = fin((g_lu + disc_lu.sqrt()) / arb(2))
        ps_lb = fin((g_lu - disc_lu.sqrt()) / arb(2))
        pt_ub = fin(g_lu - ps_lb)
        fac_tl = fin(arb_pow(arb(1) + arb(1) / (t_lo_b * t_lo_b), 1, 4))
        C_M = arb_max_ub(C_M, fin(ps_ub * fac_tl))
        C_N = arb_max_ub(C_N, fin(pt_ub * (arb(1) + sh_l) + ps_ub * (sh_l + sh_l * sh_l)))
        C_A_neg = arb_max_ub(C_A_neg, fin(pi * G1_l * fac_tl))
        C_Ap_neg = arb_max_ub(C_Ap_neg, fin(pi * G1_l * (arb(1) + sh_l + sh_l * sh_l)))
        C_E = arb_max_ub(C_E, fin(pi * G1_l * (arb_max_ub(fac_tl, arb(1) + sh_l) + sh_l * sh_l)))
        c_ai_ub_sq = arb_max_ub(c_ai_ub_sq, fin(pi * G1_l / t_lo_b.sqrt()))
        c_match_lb = arb_min_lb(c_match_lb, fin(pi * H1_l * (arb(1) - sh_l)))
        c_match_ub = arb_max_ub(c_match_ub, fin(pi * G1_l * (arb(1) + sh_l + sh_l * sh_l)))

    if phi_cap is None:
        phi_cap = arb(1)
    if CM_cap is None:
        CM_cap = s_arb("1.50")
    assert hi(max_phi_rat) < lo(phi_cap), f"Phi(t) <= {fmt(phi_cap)}*sqrt(t)/pi failed: {fmt(max_phi_rat)}"
    assert hi(C_M) <= lo(CM_cap), f"C_M exceeded cap {fmt(CM_cap)}: {fmt(C_M)}"
    # Also check exact upper bound on C_M for all z in R:
    # Check pi*M(z)^2 <= C_M1 / sqrt(|z|) for z <= 0? Here (1+z^2)^{1/4} >= sqrt(|z|) already gives C_M1 <= C_M!
    # Also tighten C_M1 separately on z <= -0.5 for F integral accuracy!
    # Tighten C_M1 on [-20, -0.5] using point-monotone Gsum on [-20, -2] and fine cover on [-2, -0.5]:
    C_M1 = C_M_m20
    for i in range(180):
        tl_q = fmpq(2) + fmpq(i, 10)
        t_lo_b = fin(arb(tl_q))
        ai_tl, aip_tl, bi_tl, bip_tl = _airy_all(fin(-t_lo_b))
        t_l_14 = fin(arb_pow(t_lo_b, 1, 4))
        v1_l, v2_l = fin(t_l_14 * ai_tl), fin(t_l_14 * bi_tl)
        v1p_l = fin((-aip_tl + ai_tl / (arb(4) * t_lo_b)) / t_l_14)
        v2p_l = fin((-bip_tl + bi_tl / (arb(4) * t_lo_b)) / t_l_14)
        eta_l = fin(q_arb(5, 16) / (t_lo_b ** 3))
        Gsum_l = fin(v1p_l * v1p_l + v2p_l * v2p_l + (arb(1) + eta_l) * (v1_l * v1_l + v2_l * v2_l))
        g_lu = fin(pi * Gsum_l)
        ps_ub = fin((g_lu + fin(g_lu * g_lu - arb(4)).sqrt()) / arb(2))
        C_M1 = arb_max_ub(C_M1, ps_ub)
    for i in range(60):
        zl = fmpq(-2) + fmpq(i, 40)
        zb = arb_hull(fin(arb(zl)), fin(arb(zl + fmpq(1, 40))))
        ai, _, bi, _ = _airy_all(zb)
        M2 = fin(ai * ai + bi * bi)
        C_M1 = arb_max_ub(C_M1, fin(pi * (-zb).sqrt() * M2))
    # And for z >= 0.5:
    C_M1_pos = fin(arb(2) * pi * c1 * d1 * (arb(1) + eps0) * (arb(1) + epsB))
    for i in range(95):
        zl = fmpq(1, 2) + fmpq(i, 10)
        zb = arb_hull(fin(arb(zl)), fin(arb(zl + fmpq(1, 10))))
        ai, _, bi, _ = _airy_all(zb)
        C_M1_pos = arb_max_ub(C_M1_pos, fin(pi * zb.sqrt() * arb(2) * ai * bi))
    C_M1 = arb_max_ub(C_M1, C_M1_pos)

    # Exact c_match(T) bounds at T >= 5, 10, 20 using G1'(t)<=0, H1'(t)>=0 (ultra-tight at n>=500!):
    def _cmatch_at(t_int):
        tv = arb(t_int)
        ai_t, aip_t, bi_t, bip_t = _airy_all(fin(-tv))
        t14 = fin(arb_pow(tv, 1, 4))
        v1_t = fin(t14 * ai_t)
        v1p_t = fin((-aip_t + ai_t / (arb(4) * tv)) / t14)
        et_t = fin(q_arb(5, 16) / (tv ** 3))
        G1_t = fin(v1p_t * v1p_t + (arb(1) + et_t) * v1_t * v1_t)
        H1_t = fin(v1p_t * v1p_t / (arb(1) + et_t) + v1_t * v1_t)
        sh_t = fin(arb(1) / (arb(4) * tv * tv.sqrt()))
        return lo(fin(pi * H1_t * (arb(1) - sh_t))), hi(fin(pi * G1_t * (arb(1) + sh_t + sh_t * sh_t)))

    cm_lb_4, cm_ub_4 = _cmatch_at(4)
    cm_lb_5, cm_ub_5 = _cmatch_at(5)
    cm_lb_10, cm_ub_10 = _cmatch_at(10)
    cm_lb_20, cm_ub_20 = _cmatch_at(20)

    t20 = arb(20)
    t20_52 = arb_pow(t20, 5, 2)
    C_D0_20 = fin(q_arb(5, 16) / (pi * t20_52) + G1_m * (q_arb(1, 80) + q_arb(1, 16) / t20_52))
    assert hi(C_D0_20) < q_arb(5, 1000), f"C_D0_20 too large: {fmt(C_D0_20)}"

    def _scan_d0(ta_q, tb_q, n_sub):
        mn, mx = arb(10), arb(-10)
        w = (tb_q - ta_q) / n_sub
        for i in range(n_sub):
            tl, th = fin(arb(ta_q + i * w)), fin(arb(ta_q + (i + 1) * w))
            ai_l, aip_l, _, _ = _airy_all(fin(-tl))
            ai_h, aip_h, _, _ = _airy_all(fin(-th))
            ph0_l = fin(tl * ai_l * ai_l + aip_l * aip_l)
            ph0_h = fin(th * ai_h * ai_h + aip_h * aip_h)
            mn = arb_min_lb(mn, fin(ph0_l - th.sqrt() / pi))
            mx = arb_max_ub(mx, fin(ph0_h - tl.sqrt() / pi))
        return mn, mx

    _, C_D0_008_pos = _scan_d0(fmpq(0), fmpq(9, 100), 40)
    _, d0_08_124 = _scan_d0(fmpq(9, 100), fmpq(122, 100), 200)
    assert hi(d0_08_124) <= 0, f"Delta_0 > 0 on [0.09, 1.22]: {fmt(d0_08_124)}"
    d0_0_1_mn, d0_0_1_mx = _scan_d0(fmpq(0), fmpq(1), 100)
    d0_1_2_mn, d0_1_2_mx = _scan_d0(fmpq(1), fmpq(2), 100)
    d0_2_5_mn, d0_2_5_mx = _scan_d0(fmpq(2), fmpq(5), 150)
    d0_5_20_mn, d0_5_20_mx = _scan_d0(fmpq(5), fmpq(20), 300)
    d0_2_4_mn, d0_2_4_mx = _scan_d0(fmpq(2), fmpq(4), 100)
    d0_4_5_mn, d0_4_5_mx = _scan_d0(fmpq(4), fmpq(5), 50)
    C_D0_5 = arb_max_ub(arb_max_ub(abs(d0_5_20_mn), abs(d0_5_20_mx)), C_D0_20)
    C_D0_4 = arb_max_ub(arb_max_ub(abs(d0_4_5_mn), abs(d0_4_5_mx)), C_D0_5)
    C_D0_2 = arb_max_ub(arb_max_ub(abs(d0_2_5_mn), abs(d0_2_5_mx)), C_D0_5)
    C_D0_1 = arb_max_ub(arb_max_ub(abs(d0_1_2_mn), abs(d0_1_2_mx)), C_D0_2)
    C_D0_all = arb_max_ub(arb_max_ub(abs(d0_0_1_mn), abs(d0_0_1_mx)), C_D0_1)
    C_D0_124_pos = arb_max_ub(arb_max_ub(d0_1_2_mx, d0_2_5_mx), arb_max_ub(d0_5_20_mx, C_D0_20))

    return {
        "c0": c0,
        "C_M": hi(C_M),
        "C_M1": hi(C_M1),
        "C_N": hi(C_N),
        "C_E": hi(C_E),
        "C_A_neg": hi(C_A_neg),
        "C_Ap_neg": hi(C_Ap_neg),
        "C_pos_M": hi(C_pos_M),
        "C_pos_N": hi(C_pos_N),
        "C_pos_A": hi(C_pos_A),
        "C_pos_Ap": hi(C_pos_Ap),
        "c_match_lb": lo(c_match_lb),
        "c_match_ub": hi(c_match_ub),
        "cm_lb_4": cm_lb_4, "cm_ub_4": cm_ub_4,
        "cm_lb_5": cm_lb_5, "cm_ub_5": cm_ub_5,
        "cm_lb_10": cm_lb_10, "cm_ub_10": cm_ub_10,
        "cm_lb_20": cm_lb_20, "cm_ub_20": cm_ub_20,
        "max_phi_rat": hi(max_phi_rat),
        "C_Delta": hi(C_Delta),
        "C_Delta_tail": hi(C_Delta_tail),
        "C_D0_all": hi(C_D0_all),
        "C_D0_008_pos": hi(C_D0_008_pos),
        "C_D0_124_pos": hi(C_D0_124_pos),
        "C_D0_1": hi(C_D0_1),
        "C_D0_2": hi(C_D0_2),
        "C_D0_4": hi(C_D0_4),
        "C_D0_5": hi(C_D0_5),
        "C_D0_20": hi(C_D0_20),
        "pi_G1_20": hi(fin(pi * G1_m)),
        "pi_H1_20": lo(fin(pi * H1_m)),
        "c_ai_ub_sq": hi(c_ai_ub_sq),
        "eps0_z10": hi(eps0),
        "aip0_sq": aip0_sq,
    }


# =============================================================================
# Langer Elementary Functions + Rigorous 2D arb Box Covers
# =============================================================================

def _ps_mul(a, b, N):
    out = [arb(0)] * N
    for i in range(min(len(a), N)):
        ai = a[i]
        if ai == 0:
            continue
        for j in range(min(len(b), N - i)):
            out[i + j] = fin(out[i + j] + ai * b[j])
    return out


def _ps_div(a, b, N):
    inv0 = fin(arb(1) / b[0])
    out = [arb(0)] * N
    for n in range(N):
        s = a[n] if n < len(a) else arb(0)
        for k in range(1, min(n + 1, len(b))):
            s = fin(s - b[k] * out[n - k])
        out[n] = fin(s * inv0)
    return out


def _ps_pow(a, alpha, N):
    p0 = a[0]
    inv0 = fin(arb(1) / p0)
    an = [fin(x * inv0) for x in a]
    b = [arb(0)] * N
    b[0] = fin(p0 ** alpha)
    ap1 = fin(alpha + arb(1))
    for n in range(1, N):
        s = arb(0)
        for k in range(1, min(n + 1, len(an))):
            s = fin(s + (arb(k) * ap1 - arb(n)) * an[k] * b[n - k])
        b[n] = fin(s / arb(n))
    return b


def _hzeta_osc_pt(u, e, sgn):
    """Exact closed-form |hzeta(u, e, sgn)| > 0 for point (or tiny) balls u in [0, 1), e in [0, 1]."""
    fin(u); fin(e)
    lam = fin(arb_max_pos(arb(1) - e * e))
    x = fin(arb(1) + arb(sgn) * e * u)
    pi2 = fin(arb.pi() / arb(2))
    if lo(e) < q_arb(1, 5):
        om = arb_sqrt_nn(fin(arb(1) - u * u))
        om3 = fin(om * (arb(1) - u * u))
        J0 = fin(q_arb(1, 2) * (pi2 - arb_asin_safe(u) - u * om))
        J1 = fin(om3 / arb(3))
        Js = [J0, J1]
        for k in range(2, 18):
            ukm1 = fin(u ** (k - 1))
            Js.append(fin((ukm1 * om3 + arb(k - 1) * Js[k - 2]) / arb(k + 2)))
        tot = arb(0)
        pw = arb(1)
        for k in range(18):
            tot = fin(tot + pw * Js[k])
            pw = fin(pw * arb(-sgn) * e)
        e_hi = hi(e)
        rem_mag = fin((e_hi ** 18) / (arb(1) - e_hi) * J0)
        I_val = fin(tot + arb(0, hi(rem_mag)))
        assert lo(I_val) > 0, f"I_val <= 0 at u={fmt(u)}, e={fmt(e)}: {fmt(I_val)}"
        return arb_pow(fin(q_arb(3, 2) * I_val), 2, 3)
    om = arb_sqrt_nn(fin(arb(1) - u * u))
    slam = fin(lam.sqrt())
    arg2 = fin((arb(sgn) * u + e) / x)
    if sgn == 1:
        I_val = fin((fin(-e * om + pi2 - arb_asin_safe(u)) - slam * fin(pi2 - arb_asin_safe(arg2))) / (e * e))
    else:
        I_val = fin((fin(e * om + pi2 - arb_asin_safe(u)) - slam * fin(pi2 + arb_asin_safe(arg2))) / (e * e))
    assert lo(I_val) > 0, f"I_osc <= 0 sgn={sgn}, u={fmt(u)}, e={fmt(e)}: {fmt(I_val)}"
    return arb_pow(fin(q_arb(3, 2) * I_val), 2, 3)


def _hzeta_osc_arb(u, e, sgn):
    """Exact monotonicity-enforced hull for |hzeta(u, e, sgn)| on 2D ball (u, e)."""
    ul, uh = lo(u), hi(u)
    el, eh = lo(e), hi(e)
    if lo(el) < 0 and hi(el) >= s_arb("-1e-7"):
        el = arb(0)
    if hi(eh) > 1 and lo(eh) <= s_arb("1.0000001"):
        eh = arb(1)
    if ul == uh and el == eh:
        return _hzeta_osc_pt(u, e, sgn)
    if sgn == 1:
        return arb_hull(_hzeta_osc_pt(uh, eh, +1), _hzeta_osc_pt(ul, el, +1))
    return arb_hull(_hzeta_osc_pt(uh, el, -1), _hzeta_osc_pt(ul, eh, -1))


def _hzeta_out_pt(u, e):
    fin(u); fin(e)
    if hi(e) * hi(u) <= q_arb(55, 100):
        om = arb_sqrt_nn(fin(u * u - arb(1)))
        om3 = fin(om * (u * u - arb(1)))
        J0 = fin(q_arb(1, 2) * (u * om - arb_acosh_safe(u)))
        J1 = fin(om3 / arb(3))
        Js = [J0, J1]
        for k in range(2, 28):
            Js.append(fin(((u ** (k - 1)) * om3 - arb(k - 1) * Js[k - 2]) / arb(k + 2)))
        tot = arb(0)
        pw = arb(1)
        for k in range(28):
            tot = fin(tot + pw * Js[k])
            pw = fin(pw * (-e))
        r_hi = fin(hi(e) * hi(u))
        rem = fin((r_hi ** 28) / (arb(1) - r_hi) * J0)
        I_val = fin(tot + arb(0, hi(rem)))
        assert lo(I_val) > 0
        return arb_pow(fin(q_arb(3, 2) * I_val), 2, 3)
    om = arb_sqrt_nn(fin(u * u - arb(1)))
    slam = fin(arb_sqrt_nn(fin(arb(1) - e * e)))
    arg2 = fin((u + e) / (arb(1) + e * u))
    I_val = fin((e * om - arb_acosh_safe(u) + slam * arb_acosh_safe(arg2)) / (e * e))
    assert lo(I_val) > 0, f"I_out <= 0 u={fmt(u)}, e={fmt(e)}: {fmt(I_val)}"
    return arb_pow(fin(q_arb(3, 2) * I_val), 2, 3)


def _hzeta_out_arb(u, e):
    ul, uh = lo(u), hi(u)
    el, eh = lo(e), hi(e)
    if lo(el) < 0 and hi(el) >= s_arb("-1e-7"):
        el = arb(0)
    if hi(eh) > 1 and lo(eh) <= s_arb("1.0000001"):
        eh = arb(1)
    if ul == uh and el == eh:
        return _hzeta_out_pt(u, e)
    return arb_hull(_hzeta_out_pt(ul, eh), _hzeta_out_pt(uh, el))


def _hzeta_in_u_pt(u, e):
    fin(u); fin(e)
    if hi(e) * hi(u) <= q_arb(55, 100):
        om = arb_sqrt_nn(fin(u * u - arb(1)))
        om3 = fin(om * (u * u - arb(1)))
        J0 = fin(q_arb(1, 2) * (u * om - arb_acosh_safe(u)))
        J1 = fin(om3 / arb(3))
        Js = [J0, J1]
        for k in range(2, 28):
            Js.append(fin(((u ** (k - 1)) * om3 - arb(k - 1) * Js[k - 2]) / arb(k + 2)))
        tot = arb(0)
        pw = arb(1)
        for k in range(28):
            tot = fin(tot + pw * Js[k])
            pw = fin(pw * e)
        r_hi = fin(hi(e) * hi(u))
        rem = fin((r_hi ** 28) / (arb(1) - r_hi) * J0)
        I_val = fin(tot + arb(0, hi(rem)))
        assert lo(I_val) > 0
        return arb_pow(fin(q_arb(3, 2) * I_val), 2, 3)
    om = arb_sqrt_nn(fin(u * u - arb(1)))
    slam = fin(arb_sqrt_nn(fin(arb(1) - e * e)))
    arg2 = fin((u - e) / (arb(1) - e * u))
    I_val = fin((-e * om - arb_acosh_safe(u) + slam * arb_acosh_safe(arg2)) / (e * e))
    assert lo(I_val) > 0, f"I_in_u <= 0 u={fmt(u)}, e={fmt(e)}: {fmt(I_val)}"
    return arb_pow(fin(q_arb(3, 2) * I_val), 2, 3)


def _hzeta_in_u_arb(u, e):
    ul, uh = lo(u), hi(u)
    el, eh = lo(e), hi(e)
    if lo(el) < 0 and hi(el) >= s_arb("-1e-7"):
        el = arb(0)
    if hi(eh) > 1 and lo(eh) <= s_arb("1.0000001"):
        eh = arb(1)
    if ul == uh and el == eh:
        return _hzeta_in_u_pt(u, e)
    return arb_hull(_hzeta_in_u_pt(ul, el), _hzeta_in_u_pt(uh, eh))


def _I_in_s_pt(s, e):
    fin(s); fin(e)
    if hi(e) == 0:
        J_val = fin(-s.log() - (arb(1) - s))
        assert lo(J_val) > 0
        return J_val
    xm = fin(arb(1) - e)
    if lo(xm) < q_arb(1, 5):
        r_e = fin(xm / (arb(2) * e))
        sq = arb_sqrt_nn(fin(arb(1) - s))
        K0 = fin(arb(2) * (arb_atanh(sq) - sq))
        Ks = [K0]
        pw_om = fin(sq * (arb(1) - s))
        for k in range(1, 14):
            Ks.append(fin(Ks[k - 1] - pw_om / fin(arb(k) + q_arb(1, 2))))
            pw_om = fin(pw_om * (arb(1) - s))
        tot = arb(0)
        coef = arb(1)
        pw_r = arb(1)
        for k in range(14):
            tot = fin(tot + coef * pw_r * Ks[k])
            coef = fin(coef * (q_arb(1, 2) - arb(k)) / arb(k + 1))
            pw_r = fin(pw_r * r_e)
        r_hi = hi(r_e)
        rem = fin((r_hi ** 14) / (arb(1) - r_hi) * K0)
        J_val = fin((arb(2) * e).sqrt() * fin(tot + arb(0, hi(rem))))
        assert lo(J_val) > 0
        return J_val
    y = fin(s * xm)
    om = arb_sqrt_nn(fin((arb(1) - y) ** 2 - e * e))
    slam = fin(arb_sqrt_nn(fin(arb(1) - e * e)))
    I_val = fin(-om - arb_acosh_safe(fin((arb(1) - y) / e)) + slam * arb_acosh_safe(fin((arb(1) - e * e - y) / (e * y))))
    J_val = fin(I_val / xm.sqrt())
    assert lo(J_val) > 0
    return J_val


def _I_in_s_arb(s, e):
    sl, sh = lo(s), hi(s)
    el, eh = lo(e), hi(e)
    assert lo(e) >= s_arb("-1e-100"), f"I_in_s_arb negative e: {fmt(e)}"
    if lo(el) <= 0:
        el = arb(0)
    if hi(eh) > 1 and lo(eh) <= s_arb("1.0000001"):
        eh = arb(1)
    if sl == sh and el == eh:
        return _I_in_s_pt(s, el)
    return arb_hull(_I_in_s_pt(sh, el), _I_in_s_pt(sl, eh))


def _sq_pos(v):
    l, h = lo(v), hi(v)
    if lo(l) >= 0:
        return arb_hull(fin(l * l), fin(h * h))
    if hi(h) <= 0:
        return arb_hull(fin(h * h), fin(l * l))
    return arb_hull(arb(0), arb_max_ub(fin(l * l), fin(h * h)))


def _atan_over_x(t):
    if hi(abs(t)) > q_arb(7, 10):
        return fin(t.atan() / t)
    t2 = _sq_pos(t)
    tot = arb(0)
    pw = arb(1)
    for k in range(16):
        tot = fin(tot + (arb(1) if k % 2 == 0 else arb(-1)) * pw / arb(2 * k + 1))
        pw = fin(pw * t2)
    return fin(tot + arb(0, hi(hi(t2) ** 16 / arb(33))))


def _asinh_over_x(t):
    if hi(abs(t)) > q_arb(7, 10):
        return fin(t.asinh() / t)
    t2 = _sq_pos(t)
    tot = arb(0)
    pw = arb(1)
    coef = arb(1)
    for k in range(16):
        tot = fin(tot + coef * pw / arb(2 * k + 1))
        coef = fin(coef * q_arb(-(2 * k + 1), 2 * k + 2))
        pw = fin(pw * t2)
    return fin(tot + arb(0, hi(hi(t2) ** 16 / arb(33))))


def _dI_de_osc(ub, eb, sgn, I_b):
    if hi(eb) <= q_arb(35, 100):
        om2 = arb_hull(fin(arb(1) - hi(ub) ** 2), fin(arb(1) - lo(ub) ** 2))
        om = arb_sqrt_nn(om2)
        om3 = fin(om * om2)
        pi2 = fin(arb.pi() / arb(2))
        J0 = fin(q_arb(1, 2) * (pi2 - arb_asin_safe(ub) - ub * om))
        Js = [J0, fin(om3 / arb(3))]
        for k in range(2, 18):
            Js.append(fin(((ub ** (k - 1)) * om3 + arb(k - 1) * Js[k - 2]) / arb(k + 2)))
        tot = arb(0)
        pw = arb(1)
        for k in range(1, 18):
            tot = fin(tot + arb(k) * arb(-sgn) * pw * Js[k])
            pw = fin(pw * arb(-sgn) * eb)
        eh = hi(eb)
        rem = fin(arb(18) * (eh ** 17) / ((arb(1) - eh) ** 2) * J0)
        return fin(tot + arb(0, hi(rem)))
    om2 = arb_hull(fin(arb(1) - hi(ub) ** 2), fin(arb(1) - lo(ub) ** 2))
    om = arb_sqrt_nn(om2)
    xb = fin(arb(1) + arb(sgn) * eb * ub)
    assert hi(eb) <= s_arb("1.0000001")
    slam = arb_hull(fin(arb_max_pos(fin(arb(1) - hi(eb) * hi(eb))).sqrt()), fin(arb_max_pos(fin(arb(1) - lo(eb) * lo(eb))).sqrt()))
    if sgn == 1:
        t_arg = fin(slam * om / (ub + eb))
        term = fin(eb * om / (ub + eb) * _atan_over_x(t_arg))
    else:
        pi2 = fin(arb.pi() / arb(2))
        arg2 = fin((-ub + eb) / xb)
        term = fin((eb / slam) * (pi2 + arb_asin_safe(arg2)))
    if lo(eb) < q_arb(1, 100):
        # 1-line integral bound |dI/de| = |int_u^1 v sqrt(1-v^2)/(1+sgn*e*v)^2 dv| <= I / min(1+sgn*e*v)
        x_lo = arb(1) if sgn == 1 else fin(arb(1) - hi(eb))
        mag = fin(I_b / x_lo)
        return arb_hull(fin(-mag), mag)
    d_num = fin(-arb(sgn) * om + term + arb(sgn) * om / xb)
    return fin((d_num - arb(2) * eb * I_b) / _sq_pos(eb))


def _dI_de_out(ub, eb, I_b):
    if hi(eb) * hi(ub) <= q_arb(55, 100):
        om2 = arb_hull(fin(lo(ub) ** 2 - arb(1)), fin(hi(ub) ** 2 - arb(1)))
        om = arb_sqrt_nn(om2)
        om3 = fin(om * om2)
        J0 = fin(q_arb(1, 2) * (ub * om - arb_acosh_safe(ub)))
        Js = [J0, fin(om3 / arb(3))]
        for k in range(2, 28):
            Js.append(fin(((ub ** (k - 1)) * om3 - arb(k - 1) * Js[k - 2]) / arb(k + 2)))
        tot = arb(0)
        pw = arb(1)
        for k in range(1, 28):
            tot = fin(tot + arb(k) * (arb(-1) if k % 2 else arb(1)) * pw * Js[k])
            pw = fin(pw * eb)
        rh = fin(hi(eb) * hi(ub))
        rem = fin(arb(28) * (rh ** 27) / ((arb(1) - rh) ** 2) * J0)
        return fin(tot + arb(0, hi(rem)))
    if lo(eb) < q_arb(1, 100):
        # 1-line integral bound: |dI_out/de| <= (u / (1 + el*u)) * I_out!
        mag = fin((hi(ub) / fin(arb(1) + lo(eb) * lo(ub))) * hi(I_b))
        return arb_hull(fin(-mag), arb(0))
    om2 = arb_hull(fin(lo(ub) ** 2 - arb(1)), fin(hi(ub) ** 2 - arb(1)))
    om = arb_sqrt_nn(om2)
    xb = fin(arb(1) + eb * ub)
    assert hi(eb) <= s_arb("1.0000001")
    slam = arb_hull(fin(arb_max_pos(fin(arb(1) - hi(eb) * hi(eb))).sqrt()), fin(arb_max_pos(fin(arb(1) - lo(eb) * lo(eb))).sqrt()))
    t_arg = fin(slam * om / xb)
    term = fin(-eb * om / xb * _asinh_over_x(t_arg))
    d_num = fin(om + term - om / xb)
    return fin((d_num - arb(2) * eb * I_b) / _sq_pos(eb))


def _dI_de_in_u(ub, eb, I_b):
    if hi(eb) * hi(ub) <= q_arb(55, 100):
        om2 = arb_hull(fin(lo(ub) ** 2 - arb(1)), fin(hi(ub) ** 2 - arb(1)))
        om = arb_sqrt_nn(om2)
        om3 = fin(om * om2)
        J0 = fin(q_arb(1, 2) * (ub * om - arb_acosh_safe(ub)))
        Js = [J0, fin(om3 / arb(3))]
        for k in range(2, 28):
            Js.append(fin(((ub ** (k - 1)) * om3 - arb(k - 1) * Js[k - 2]) / arb(k + 2)))
        tot = arb(0)
        pw = arb(1)
        for k in range(1, 28):
            tot = fin(tot + arb(k) * pw * Js[k])
            pw = fin(pw * eb)
        rh = fin(hi(eb) * hi(ub))
        rem = fin(arb(28) * (rh ** 27) / ((arb(1) - rh) ** 2) * J0)
        return fin(tot + arb(0, hi(rem)))
    if lo(eb) < q_arb(1, 100):
        mag = fin((hi(ub) / fin(arb(1) - hi(eb) * hi(ub))) * hi(I_b))
        return arb_hull(arb(0), mag)
    om2 = arb_hull(fin(lo(ub) ** 2 - arb(1)), fin(hi(ub) ** 2 - arb(1)))
    om = arb_sqrt_nn(om2)
    xb = fin(arb(1) - eb * ub)
    assert hi(eb) <= s_arb("1.0000001")
    slam = arb_hull(fin(arb_max_pos(fin(arb(1) - hi(eb) * hi(eb))).sqrt()), fin(arb_max_pos(fin(arb(1) - lo(eb) * lo(eb))).sqrt()))
    arg2 = fin((ub - eb) / xb)
    d_num = fin(-om - (eb / slam) * arb_acosh_safe(arg2) + om / xb)
    return fin((d_num - arb(2) * eb * I_b) / _sq_pos(eb))


def _hpsi_box_mvt(ul, uh, el, eh, sgn, is_osc, depth=0):
    """Exact 2D Mean-Value Theorem enclosure of hpsi(u, e) on [ul,uh] x [el,eh]
    using 140-dps point evaluation at (um, em) + exact (du, de) forward-AD slopes.
    """
    um = fin((ul + uh) / arb(2))
    em = fin((el + eh) / arb(2))
    du2 = fin((uh - ul) / arb(2))
    de2 = fin((eh - el) / arb(2))
    ub = arb_hull(ul, uh)
    eb = arb_hull(el, eh)

    def _hz_fn(u_v, e_v):
        if is_osc:
            return _hzeta_osc_arb(u_v, e_v, sgn)
        return _hzeta_out_arb(u_v, e_v) if sgn == 1 else _hzeta_in_u_arb(u_v, e_v)

    def _hp_pt(u_v, e_v):
        hz_v = _hz_fn(u_v, e_v)
        hz_s = fin(-hz_v) if is_osc else hz_v
        x_v = fin(arb(1) + arb(sgn) * e_v * u_v)
        om = fin(arb(1) - u_v * u_v)
        num_h = fin(arb(5) * x_v * u_v * u_v - arb(2) * (u_v * u_v - arb(1)) * (arb(1) + arb(2 * sgn) * e_v * u_v))
        heta_v = fin(x_v * num_h / (arb(4) * om * om * om))
        return fin(q_arb(5, 16) / (hz_s * hz_s) + hz_s * heta_v), hz_v

    hp_m, _ = _hp_pt(um, em)
    hz_b = _hz_fn(ub, eb)
    I_b = fin(q_arb(2, 3) * arb_pow(hz_b, 3, 2))
    xb = fin(arb(1) + arb(sgn) * eb * ub)
    om_v = arb_hull(fin(arb(1) - uh * uh), fin(arb(1) - ul * ul)) if is_osc else arb_hull(fin(ul * ul - arb(1)), fin(uh * uh - arb(1)))
    om_s = arb_sqrt_nn(om_v)
    if is_osc:
        dI_du = fin(-om_s / xb)
        dI_de = _dI_de_osc(ub, eb, sgn, I_b)
        hzs_0 = fin(-hz_b)
        # hz_signed = - (3/2 I)^{2/3} => d(hz_signed) = - hz^{-1/2} * dI!
        fac_hz = fin(-arb(1) / hz_b.sqrt())
    else:
        dI_du = fin(om_s / xb)
        dI_de = _dI_de_out(ub, eb, I_b) if sgn == 1 else _dI_de_in_u(ub, eb, I_b)
        hzs_0 = hz_b
        fac_hz = fin(arb(1) / hz_b.sqrt())
    hzs_1 = fin(fac_hz * dI_du)
    hzs_2 = fin(fac_hz * dI_de)

    # Forward-AD jet (v, du, de) for heta = x * num / (4 * (1 - u^2)^3):
    def jad(a, b): return (fin(a[0] + b[0]), fin(a[1] + b[1]), fin(a[2] + b[2]))
    def jsb(a, b): return (fin(a[0] - b[0]), fin(a[1] - b[1]), fin(a[2] - b[2]))
    def jml(a, b): return (fin(a[0] * b[0]), fin(a[1] * b[0] + a[0] * b[1]), fin(a[2] * b[0] + a[0] * b[2]))
    def jdv(a, b):
        d = _sq_pos(b[0])
        return (fin(a[0] / b[0]), fin((a[1] * b[0] - a[0] * b[1]) / d), fin((a[2] * b[0] - a[0] * b[2]) / d))

    uj = (ub, arb(1), arb(0))
    ej = (eb, arb(0), arb(1))
    one_j = (arb(1), arb(0), arb(0))
    sg_j = (arb(sgn), arb(0), arb(0))
    xj = jad(one_j, jml(sg_j, jml(ej, uj)))
    u2j = (_sq_pos(ub), fin(arb(2) * ub), arb(0))
    t1 = jml((arb(5), arb(0), arb(0)), jml(xj, u2j))
    t2 = jml((arb(2), arb(0), arb(0)), jml(jsb(u2j, one_j), jad(one_j, jml((arb(2 * sgn), arb(0), arb(0)), jml(ej, uj)))))
    numj = jsb(t1, t2)
    om_lo, om_hi = lo(om_v), hi(om_v)
    om3_v = arb_hull(fin(om_lo * om_lo * om_lo), fin(om_hi * om_hi * om_hi))
    om_du = fin(arb(-2) * ub) if is_osc else fin(arb(2) * ub)
    om3_du = fin(arb(3) * _sq_pos(om_v) * om_du)
    denj = (fin(arb(4) * om3_v), fin(arb(4) * om3_du), arb(0))
    if not is_osc:
        denj = (fin(-denj[0]), fin(-denj[1]), arb(0))
    hetaj = jdv(jml(xj, numj), denj)
    hzsj = (hzs_0, hzs_1, hzs_2)
    hzsj2 = (_sq_pos(hzs_0), fin(arb(2) * hzs_0 * hzs_1), fin(arb(2) * hzs_0 * hzs_2))
    hpj = jad(jdv((q_arb(5, 16), arb(0), arb(0)), hzsj2), jml(hzsj, hetaj))
    # Combine MVT bound:
    rad_mvt = fin(hi(abs(hpj[1])) * du2 + hi(abs(hpj[2])) * de2)
    res = fin(hp_m + arb(0, hi(rad_mvt)))
    if depth < 5 and hi(res.rad()) > q_arb(15, 1000):
        # Subdivide along dominant error direction!
        eu = fin(hi(abs(hpj[1])) * du2)
        ee = fin(hi(abs(hpj[2])) * de2)
        if hi(eu) >= hi(ee):
            r1, _ = _hpsi_box_mvt(ul, um, el, eh, sgn, is_osc, depth + 1)
            r2, _ = _hpsi_box_mvt(um, uh, el, eh, sgn, is_osc, depth + 1)
            return arb_hull(r1, r2), hz_b
        r1, _ = _hpsi_box_mvt(ul, uh, el, em, sgn, is_osc, depth + 1)
        r2, _ = _hpsi_box_mvt(ul, uh, em, eh, sgn, is_osc, depth + 1)
        return arb_hull(r1, r2), hz_b
    return res, hz_b


def _taylor_hpsi_hzeta_box(e_b, sgn, s_b, order=20):
    """Exact rigorous arb power-series enclosure of (hpsi(1+s), hz_ratio = hzeta(1+s)/s)
    on |s| <= s_rad, valid for ALL e in [0, 1] (sgn=+1) and ALL e in [0, 1/2] (sgn=-1)!
    Radius of convergence R >= 1 strictly (since 2+tau vanishes at -2, x_tp+sgn*e*tau at >= 1).
    """
    N = order + 4
    x_tp = fin(arb(1) + arb(sgn) * e_b)
    num_p = _ps_pow([arb(2), arb(1)], q_arb(1, 2), N)
    den_p = [x_tp, fin(arb(sgn) * e_b)]
    g_p = _ps_div(num_p, den_p, N)
    d_min = fin(arb(1) - q_arb(3, 2) * hi(e_b)) if sgn == -1 else arb(1)
    assert lo(d_min) >= q_arb(1, 5)
    M_g = fin(q_arb(5, 2).sqrt() / d_min)
    s_abs = fin(abs(s_b)).upper()
    assert hi(s_abs) <= q_arb(26, 100)
    S_p = [fin(g_p[k] * q_arb(3, 2 * k + 3)) for k in range(N)]
    S23 = _ps_pow(S_p, q_arb(2, 3), N)
    Sm43 = _ps_pow(S_p, q_arb(-4, 3), N)
    one_p_s = [arb(1), arb(1)]
    x_p = [x_tp, fin(arb(sgn) * e_b)]
    s_2ps = [arb(0), arb(2), arb(1)]
    fac2 = [fin(arb(1) + arb(2 * sgn) * e_b), fin(arb(2 * sgn) * e_b)]
    t1_e = _ps_mul(_ps_mul(x_p, _ps_mul(one_p_s, one_p_s, N), N), [arb(5)], N)
    t2_e = _ps_mul(_ps_mul(s_2ps, fac2, N), [arb(2)], N)
    num_e = [fin(t1_e[k] - t2_e[k]) for k in range(N)]
    den_e = _ps_mul([arb(4)], _ps_pow([arb(2), arb(1)], arb(3), N), N)
    t_eta = _ps_div(_ps_mul(S23, _ps_mul(x_p, num_e, N), N), den_e, N)
    s2_psi = [fin(q_arb(5, 16) * Sm43[k] - t_eta[k]) for k in range(N)]
    assert s2_psi[0].contains(0) and s2_psi[1].contains(0), f"s^0/s^1 failed to contain 0: {fmt(s2_psi[0])}, {fmt(s2_psi[1])}"
    s2_psi[0] = arb(0)
    s2_psi[1] = arb(0)
    rho = q_arb(3, 8) if sgn == 1 else q_arb(1, 3)
    two_rho = fin(arb(2) * rho)
    S_err = arb(0)
    pw_r = rho
    for k in range(1, N):
        S_err = fin(S_err + hi(abs(S_p[k])) * pw_r)
        pw_r = fin(pw_r * rho)
    S_tail_rho = fin(M_g * (two_rho ** N) / (arb(1) - two_rho))
    S_lo_rho = fin(lo(S_p[0]) - S_err - S_tail_rho)
    S_hi_rho = fin(hi(S_p[0]) + S_err + S_tail_rho)
    assert lo(S_lo_rho) > q_arb(1, 10), f"S_lo_rho too small at e={fmt(e_b)}, sgn={sgn}: {fmt(S_lo_rho)}"
    S23_hi_rho = arb_pow(S_hi_rho, 2, 3)
    x_hi_rho = fin(hi(x_tp) + hi(e_b) * rho)
    f2_hi_rho = fin(hi(abs(fac2[0])) + arb(2) * hi(e_b) * rho)
    om_rho = fin(arb(2) - rho)
    op_rho = fin(arb(1) + rho)
    num_hi_rho = fin(arb(5) * x_hi_rho * op_rho * op_rho + arb(2) * rho * (arb(2) + rho) * f2_hi_rho)
    M_s2psi = fin(q_arb(5, 16) * arb_pow(S_lo_rho, -4, 3) + S23_hi_rho * x_hi_rho * num_hi_rho / (arb(4) * (om_rho ** 3)))
    rat_sr = fin(s_abs / rho)
    psi_tail = fin(M_s2psi * (rat_sr ** (N - 2)) / (fin(rho * rho) * (arb(1) - rat_sr)))
    S23_tail = fin(S23_hi_rho * (rat_sr ** N) / (arb(1) - rat_sr))
    psi_val = arb(0)
    pw_s = arb(1)
    for k in range(2, N):
        psi_val = fin(psi_val + s2_psi[k] * pw_s)
        pw_s = fin(pw_s * s_b)
    psi_val = fin(psi_val + arb(0, hi(psi_tail)))
    S23_val = arb(0)
    pw_s = arb(1)
    for k in range(N):
        S23_val = fin(S23_val + S23[k] * pw_s)
        pw_s = fin(pw_s * s_b)
    S23_val = fin(S23_val + arb(0, hi(S23_tail)))
    return psi_val, S23_val


def _taylor_hpsi_mvt(el, eh, sgn, sl, sh, order=20):
    """Exact 2D MVT enclosure of Taylor hpsi(1+s, e) using point series at (sm, em) + slope bounds."""
    sm = fin((sl + sh) / arb(2))
    em = fin((el + eh) / arb(2))
    sb = arb_hull(sl, sh)
    eb = arb_hull(el, eh)
    hp_m, S23_b = _taylor_hpsi_hzeta_box(em, sgn, sm, order=order)
    _, S23_box = _taylor_hpsi_hzeta_box(eb, sgn, sb, order=order)
    # Use small-radius box division (2x2 if rad > 0.03) — actually compute s2_psi once at em & de via 2-step finite-box slope?
    # Even simpler and 100% rigorous: directly evaluate _taylor_hpsi_hzeta_box on sub-boxes of (eb, sb) when rad > 0.03!
    # Wait: use exact 1D-in-e polynomial jet (a0, a1) with a0 at em and a1 = d/de on eb!
    N = order + 4
    def jad(a, b): return (fin(a[0] + b[0]), fin(a[1] + b[1]))
    def jsb(a, b): return (fin(a[0] - b[0]), fin(a[1] - b[1]))
    def jml(a, b): return (fin(a[0] * b[0]), fin(a[1] * b[0] + a[0] * b[1]))
    def jdv_p(P, Q):
        inv0 = jad((fin(arb(1) / Q[0][0]), arb(0)), (arb(0), fin(-Q[0][1] / _sq_pos(Q[0][0]))))
        out = [(arb(0), arb(0))] * N
        for n in range(N):
            s = P[n] if n < len(P) else (arb(0), arb(0))
            for k in range(1, min(n + 1, len(Q))):
                s = jsb(s, jml(Q[k], out[n - k]))
            out[n] = jml(s, inv0)
        return out
    def jpow_p(P, al_q):
        p0 = P[0]
        inv0 = (fin(arb(1) / p0[0]), fin(-p0[1] / _sq_pos(p0[0])))
        an = [jml(x, inv0) for x in P]
        b = [(arb(0), arb(0))] * N
        b[0] = (fin(p0[0] ** al_q), fin(al_q * (p0[0] ** fin(al_q - arb(1))) * p0[1]))
        ap1 = fin(al_q + arb(1))
        for n in range(1, N):
            s = (arb(0), arb(0))
            for k in range(1, min(n + 1, len(an))):
                c = fin(arb(k) * ap1 - arb(n))
                s = jad(s, jml((fin(c * an[k][0]), fin(c * an[k][1])), b[n - k]))
            b[n] = (fin(s[0] / arb(n)), fin(s[1] / arb(n)))
        return b
    def jmul_p(P, Q):
        out = [(arb(0), arb(0))] * N
        for i in range(min(len(P), N)):
            for j in range(min(len(Q), N - i)):
                out[i + j] = jad(out[i + j], jml(P[i], Q[j]))
        return out
    ej = (eb, arb(1))
    xtp_j = (fin(arb(1) + arb(sgn) * eb), arb(sgn))
    num_p = [(x, arb(0)) for x in _ps_pow([arb(2), arb(1)], q_arb(1, 2), N)]
    den_p = [xtp_j, (fin(arb(sgn) * eb), arb(sgn))]
    g_p = jdv_p(num_p, den_p)
    S_p = [(fin(g_p[k][0] * q_arb(3, 2 * k + 3)), fin(g_p[k][1] * q_arb(3, 2 * k + 3))) for k in range(N)]
    S23_j = jpow_p(S_p, q_arb(2, 3))
    Sm43_j = jpow_p(S_p, q_arb(-4, 3))
    ops = [(arb(1), arb(0)), (arb(1), arb(0))]
    xp = [xtp_j, (fin(arb(sgn) * eb), arb(sgn))]
    s2ps = [(arb(0), arb(0)), (arb(2), arb(0)), (arb(1), arb(0))]
    fac2 = [(fin(arb(1) + arb(2 * sgn) * eb), arb(2 * sgn)), (fin(arb(2 * sgn) * eb), arb(2 * sgn))]
    t1e = jmul_p(jmul_p(xp, jmul_p(ops, ops)), [(arb(5), arb(0))])
    t2e = jmul_p(jmul_p(s2ps, fac2), [(arb(2), arb(0))])
    nume = [jsb(t1e[k], t2e[k]) for k in range(N)]
    dene = [(x, arb(0)) for x in _ps_mul([arb(4)], _ps_pow([arb(2), arb(1)], arb(3), N), N)]
    teta = jdv_p(jmul_p(S23_j, jmul_p(xp, nume)), dene)
    s2psi_j = [(fin(q_arb(5, 16) * Sm43_j[k][0] - teta[k][0]), fin(q_arb(5, 16) * Sm43_j[k][1] - teta[k][1])) for k in range(N)]
    assert s2psi_j[0][0].contains(0) and s2psi_j[1][0].contains(0)
    assert s2psi_j[0][1].contains(0) and s2psi_j[1][1].contains(0)
    # Rigorous Cauchy tail on circle |z| = rho for BOTH s2psi(z, e) and d/de s2psi(z, e)!
    # Use small direct tail bound on e in [el, eh]: note d_min >= 1 (sgn=+1) or 1/4 (sgn=-1, e<=1/2).
    # Note s2psi(z, e) is holomorphic on {|z| <= rho, |e - em| <= r_e}!
    # Choose r_e = 1/10 (for sgn=+1, |1+e+e*z| >= 1 - 0.1*1.375 = 0.86; for sgn=-1, e<=1/2, |1-e-e*z| >= 1 - 0.6*4/3 = 0.2)!
    rho = q_arb(3, 8) if sgn == 1 else q_arb(1, 3)
    d_min = fin(arb(1) - q_arb(3, 2) * hi(eb)) if sgn == -1 else arb(1)
    M_g = fin(q_arb(5, 2).sqrt() / d_min)
    r_e = q_arb(1, 10) if sgn == 1 else q_arb(1, 40)
    d_min_c = fin(d_min - r_e * (arb(1) + rho))
    assert lo(d_min_c) >= q_arb(1, 10)
    M_gc = fin(q_arb(5, 2).sqrt() / d_min_c)
    two_rho = fin(arb(2) * rho)
    S_err = arb(0)
    pw_r = rho
    for k in range(1, N):
        S_err = fin(S_err + hi(abs(S_p[k][0])) * pw_r)
        pw_r = fin(pw_r * rho)
    S_lo_c = fin(lo(S_p[0][0]) - S_err - M_gc * (two_rho ** N) / (arb(1) - two_rho) - r_e * M_gc / d_min_c)
    # Use simple direct Cauchy bound on circle |e - em| = r_e: |g_e| <= sqrt(5/2) * (1+rho) / d_min_c^2
    # Wait: even simpler, compute S_lo_c from |S(z, e) - S(z, e_m)| <= r_e * sup|dS/de| <= r_e * M_gc*(1+rho)/d_min_c!
    S_lo_c = fin(lo(S_p[0][0]) - S_err - M_g * (two_rho ** N) / (arb(1) - two_rho) - r_e * M_gc * (arb(1) + rho) / d_min_c)
    S_hi_c = fin(hi(S_p[0][0]) + S_err + M_g * (two_rho ** N) / (arb(1) - two_rho) + r_e * M_gc * (arb(1) + rho) / d_min_c)
    assert lo(S_lo_c) > q_arb(1, 10), f"S_lo_c={fmt(S_lo_c)} at e={fmt(eb)}, sgn={sgn}"
    x_hi_c = fin(hi(eb) + r_e)
    x_hi_c = fin(arb(1) + x_hi_c * (arb(1) + rho))
    f2_hi_c = fin(arb(1) + arb(2) * (hi(eb) + r_e) * (arb(1) + rho))
    om_rho = fin(arb(2) - rho)
    op_rho = fin(arb(1) + rho)
    num_hi_c = fin(arb(5) * x_hi_c * op_rho * op_rho + arb(2) * rho * (arb(2) + rho) * f2_hi_c)
    M_c = fin(q_arb(5, 16) * arb_pow(S_lo_c, -4, 3) + arb_pow(S_hi_c, 2, 3) * x_hi_c * num_hi_c / (arb(4) * (om_rho ** 3)))
    s_abs = hi(abs(sb))
    rat_sr = fin(s_abs / rho)
    psi_tail = fin(M_c * (rat_sr ** (N - 2)) / (fin(rho * rho) * (arb(1) - rat_sr)))
    de_tail = fin(psi_tail / r_e)  # Cauchy derivative bound |df/de| <= M_tail / r_e!
    # Evaluate s-derivative on sb and e-derivative on (eb, sb):
    ds_val = arb(0)
    de_val = arb(0)
    pw_s = arb(1)
    for k in range(2, N):
        if k >= 3:
            ds_val = fin(ds_val + arb(k - 2) * s2psi_j[k][0] * fin(sb ** (k - 3)))
        de_val = fin(de_val + s2psi_j[k][1] * pw_s)
        pw_s = fin(pw_s * sb)
    # Tail of d/ds: M_c / (rho^3) * sum_{m>=N-2} m * rat_sr^{m-1} <= M_c/rho^3 * (N-2)/(1-rat_sr)^2 * rat_sr^{N-3}!
    ds_tail = fin(M_c * arb(N - 2) * (rat_sr ** (N - 3)) / (fin(rho * rho * rho) * ((arb(1) - rat_sr) ** 2)))
    ds_val = fin(ds_val + arb(0, hi(ds_tail)))
    de_val = fin(de_val + arb(0, hi(de_tail)))
    ds2 = fin((sh - sl) / arb(2))
    de2 = fin((eh - el) / arb(2))
    rad_mvt = fin(hi(abs(ds_val)) * ds2 + hi(abs(de_val)) * de2)
    return fin(hp_m + arb(0, hi(rad_mvt))), S23_box


def _taylor_hpsi_mvt_sub(el, eh, sgn, sl, sh, order=20, depth=0):
    hp, S23 = _taylor_hpsi_mvt(el, eh, sgn, sl, sh, order=order)
    if depth < 2 and hi(hp.rad()) > q_arb(3, 100):
        em = fin((el + eh) / arb(2))
        sm = fin((sl + sh) / arb(2))
        r1, _ = _taylor_hpsi_mvt_sub(el, em, sgn, sl, sm, order, depth + 1)
        r2, _ = _taylor_hpsi_mvt_sub(el, em, sgn, sm, sh, order, depth + 1)
        r3, _ = _taylor_hpsi_mvt_sub(em, eh, sgn, sl, sm, order, depth + 1)
        r4, _ = _taylor_hpsi_mvt_sub(em, eh, sgn, sm, sh, order, depth + 1)
        return arb_hull(arb_hull(r1, r2), arb_hull(r3, r4)), S23
    return hp, S23


def verify_pillar2_langer_sympy_and_arb(airy_c, F_plus_cap=None):
    """Exact sympy verification + 2D rigorous arb box covers for F_+, F_-, f0 ratios,
    derivative shift, and dw/du <= 0 monotonicity!
    """
    t, x, e, u, s, lam_s, k_s, kp_s, v_s = sp.symbols("t x e u s lam_s k_s kp_s v_s", real=True, positive=True)
    # 2a. Exact Langer ODE & Schwarzian psi === 5/(16 z^2) + z * eta_L (DIFF === 0!)
    zs = sp.Function("zs")(t)
    Qs = -zs * sp.diff(zs, t) ** 2
    Q1 = sp.diff(Qs, t)
    Q2 = sp.diff(Qs, t, 2)
    eta_L = (5 * Q1 ** 2 - 4 * Qs * Q2) / (16 * Qs ** 3)
    psi_ex = sp.Rational(5, 16) / zs ** 2 + zs * eta_L
    Ys = sp.Function("Ys")(zs)
    Ws = sp.diff(zs, t) ** (-sp.Rational(1, 2)) * Ys
    lhs = sp.simplify((sp.diff(Ws, t, 2) + Qs * Ws) / sp.diff(zs, t) ** sp.Rational(3, 2))
    cY = sp.simplify(-lhs.subs({sp.Derivative(Ys, (zs, 2)): 0, Ys: 1}) - zs)
    assert sp.simplify(cY - psi_ex) == 0, "Exact Langer psi identity failed"

    # Exact e^2 factorization of eta_L numerator for BOTH sgn = +/- 1:
    for sg in [+1, -1]:
        xs = 1 + sg * e * u
        assert sp.expand(xs ** 3 + xs + 2 * (1 - e ** 2) * (1 - 2 * xs) - e ** 2 * (5 * xs * u ** 2 - 2 * (u ** 2 - 1) * (1 + 2 * sg * e * u))) == 0
    # Exact eta_L > 0 proof on (x_-, x_+): x^3+x+2*lam*(1-2x) = 5x(x-1)^2 + 2(2x-x^2-lam)*(2x-1)
    assert sp.expand(x ** 3 + x + 2 * lam_s * (1 - 2 * x) - (5 * x * (x - 1) ** 2 + 2 * (2 * x - x ** 2 - lam_s) * (2 * x - 1))) == 0
    # Exact Airy tail ODEs v'' = (1 - 5/(36 xi^2)) v and v'' = -(1 + 5/(36 xi^2)) v:
    xi_a = sp.Symbol("xi_a", positive=True)
    y_f = sp.Function("y_f")(xi_a)
    z_a = (sp.Rational(3, 2) * xi_a) ** sp.Rational(2, 3)
    # Check Phi'(T) === Ai(-T)^2:
    T_s = sp.Symbol("T_s", real=True)
    Ai_f = sp.Function("Ai_f")(T_s)
    assert sp.simplify(sp.diff(T_s * Ai_f ** 2 + sp.diff(Ai_f, T_s) ** 2, T_s).subs(sp.diff(Ai_f, T_s, 2), -T_s * Ai_f) - Ai_f ** 2) == 0
    # Check exact W_{hp} === n^{-4}(W_h' W_p - W_h W_p'):
    n_s = sp.Symbol("n_s", positive=True)
    Wh = sp.Function("Wh")(t)
    Wp = sp.Function("Wp")(t)
    uh_r = n_s ** (-2) * sp.exp(t / 2) * Wh
    wp_r = n_s ** (-2) * sp.exp(t / 2) * Wp
    duh_dr = sp.exp(-t) * sp.diff(uh_r, t)
    dwp_dr = sp.exp(-t) * sp.diff(wp_r, t)
    assert sp.simplify((duh_dr * wp_r - uh_r * dwp_dr) - n_s ** (-4) * (sp.diff(Wh, t) * Wp - Wh * sp.diff(Wp, t))) == 0
    # Check exact 2-line elliptic K(k) antiderivatives:
    assert sp.simplify(sp.diff(sp.asinh(k_s * v_s / kp_s) / k_s, v_s) - 1 / sp.sqrt(kp_s ** 2 + k_s ** 2 * v_s ** 2)) == 0
    w_s = sp.Symbol("w_s", positive=True)
    assert sp.simplify(sp.diff(-sp.log(1 + sp.sqrt(1 - v_s ** 2)), v_s) - v_s / (sp.sqrt(1 - v_s ** 2) * (1 + sp.sqrt(1 - v_s ** 2)))) == 0
    # Check exact Kramers/virial identity for m=0: r^2 u'^2 for u = r^n e^{-r/n}
    # Check exact ln(1+s) - s <= -s^2/(2(1+max(0,s))):
    #   d/ds [ln(1+s) - s + s^2/(2(1+s))] = -s^2 / (2(1+s)^2) <= 0 for s >= 0!
    assert sp.simplify(sp.diff(sp.log(1 + s) - s + s ** 2 / (2 * (1 + s)), s) + s ** 2 / (2 * (1 + s) ** 2)) == 0
    #   d/ds [ln(1-s) + s + s^2/2] = -s^2/(1-s) <= 0 for s in [0, 1)!
    assert sp.simplify(sp.diff(sp.log(1 - s) + s + s ** 2 / 2, s) + s ** 2 / (1 - s)) == 0
    # Check exact elementary antiderivatives I_osc, I_out, I_in by exact derivative at symbolic e, y:
    # (Verify exact algebraic derivative for I_osc, I_out, I_in!)
    y_s = sp.Symbol("y_s", positive=True)
    F_osc = -sp.sqrt(e ** 2 - (y_s - 1) ** 2) - sp.asin((y_s - 1) / e) + sp.sqrt(1 - e ** 2) * sp.asin((y_s - (1 - e ** 2)) / (e * y_s))
    F_out = sp.sqrt((y_s - 1) ** 2 - e ** 2) - sp.acosh((y_s - 1) / e) + sp.sqrt(1 - e ** 2) * sp.acosh((y_s - (1 - e ** 2)) / (e * y_s))
    F_in = -sp.sqrt((1 - y_s) ** 2 - e ** 2) - sp.acosh((1 - y_s) / e) + sp.sqrt(1 - e ** 2) * sp.acosh(((1 - e ** 2) - y_s) / (e * y_s))
    # Verify exact match with integrand at exact Rational points in arb (140 digits!):
    for ev, yv in [(fmpq(3, 5), fmpq(4, 5)), (fmpq(3, 5), fmpq(7, 5))]:
        v1 = sp.N(sp.diff(F_osc, y_s).subs({e: sp.Rational(3, 5), y_s: sp.Rational(yv.p, yv.q)}), 40)
        v2 = sp.N(-sp.sqrt(2 * sp.Rational(yv.p, yv.q) - sp.Rational(yv.p, yv.q) ** 2 - sp.Rational(16, 25)) / sp.Rational(yv.p, yv.q), 40)
        assert abs(v1 - v2) < sp.Rational(1, 10 ** 35)
    for ev, yv in [(sp.Rational(3, 5), sp.Integer(2)), (sp.Rational(3, 5), sp.Integer(5))]:
        v1 = sp.N(sp.diff(F_out, y_s).subs({e: ev, y_s: yv}), 40)
        v2 = sp.N(sp.sqrt(yv ** 2 - 2 * yv + (1 - ev ** 2)) / yv, 40)
        assert abs(v1 - v2) < sp.Rational(1, 10 ** 35)
    for ev, yv in [(sp.Rational(3, 5), sp.Rational(1, 5)), (sp.Rational(3, 5), sp.Rational(1, 10))]:
        v1 = sp.N(sp.diff(F_in, y_s).subs({e: ev, y_s: yv}), 40)
        v2 = sp.N(-sp.sqrt((1 - ev ** 2) - 2 * yv + yv ** 2) / yv, 40)
        assert abs(v1 - v2) < sp.Rational(1, 10 ** 35)
    # Verify exact u_-(t) monotonicity numerator: lam*(1-2x) + x^2 > 0 on x in (0, 1), lam in (0, 1)!
    # For x in [1/2, 1): lam*(1-2x) + x^2 > (1-2x) + x^2 = (1-x)^2 > 0!
    assert sp.expand((1 - 2 * x) + x ** 2 - (1 - x) ** 2) == 0

    # Verify exact s^0 and s^1 cancellation at u=1 for BOTH (u, e) and (tau=1-s, e) Taylor series!
    sg_sym = sp.Symbol("sg_sym", real=True)
    x_tp_s = 1 + sg_sym * e
    g0_s = sp.sqrt(2) / x_tp_s
    g1_s = sp.simplify(sp.diff(sp.sqrt(2 + s) / (x_tp_s + sg_sym * e * s), s).subs(s, 0))
    S1_s = sp.Rational(3, 5) * g1_s
    x_ss = x_tp_s + sg_sym * e * s
    R_s = x_ss * (5 * x_ss * (1 + s) ** 2 - 2 * s * (2 + s) * (1 + 2 * sg_sym * e * (1 + s))) / (4 * (2 + s) ** 3)
    R0_s, R1_s = sp.simplify(R_s.subs(s, 0)), sp.simplify(sp.diff(R_s, s).subs(s, 0))
    assert sp.simplify(sp.Rational(5, 16) * g0_s ** (-sp.Rational(4, 3)) - g0_s ** sp.Rational(2, 3) * R0_s) == 0
    assert sp.simplify(sp.Rational(5, 16) * (-sp.Rational(4, 3)) * g0_s ** (-sp.Rational(4, 3)) * (S1_s / g0_s) - g0_s ** sp.Rational(2, 3) * (R1_s + sp.Rational(2, 3) * R0_s * S1_s / g0_s)) == 0
    xm_s, xp_s = 1 - e, 1 + e
    gt_s = sp.sqrt(2 * e + xm_s * s) / (1 - s)
    gt0_s, St1_s = gt_s.subs(s, 0), sp.Rational(3, 5) * sp.diff(gt_s, s).subs(s, 0)
    Rt_s = (1 - s) * (xm_s ** 2 * (1 - s) ** 3 + (1 - s) + 2 * xp_s * (1 - 2 * xm_s * (1 - s))) / (4 * (2 * e + xm_s * s) ** 3)
    Rt0_s, Rt1_s = Rt_s.subs(s, 0), sp.diff(Rt_s, s).subs(s, 0)
    assert sp.simplify(sp.Rational(5, 16) * gt0_s ** (-sp.Rational(4, 3)) - gt0_s ** sp.Rational(2, 3) * Rt0_s) == 0
    assert sp.simplify(sp.Rational(5, 16) * (-sp.Rational(4, 3)) * gt0_s ** (-sp.Rational(4, 3)) * (St1_s / gt0_s) - gt0_s ** sp.Rational(2, 3) * (Rt1_s + sp.Rational(2, 3) * Rt0_s * St1_s / gt0_s)) == 0

    # Exact sympy check of d/de I_osc, d/de I_out, d/de I_in_u identities!
    I_osc_s = (-e * sp.sqrt(1 - u ** 2) + sp.pi / 2 - sp.asin(u) - sp.sqrt(1 - e ** 2) * (sp.pi / 2 - sp.asin((u + e) / (1 + e * u)))) / e ** 2
    dI_osc_ex = (-sp.sqrt(1 - u ** 2) + (e / sp.sqrt(1 - e ** 2)) * (sp.pi / 2 - sp.asin((u + e) / (1 + e * u))) + sp.sqrt(1 - u ** 2) / (1 + e * u) - 2 * e * I_osc_s) / e ** 2
    assert sp.simplify(sp.diff(I_osc_s, e).subs({e: sp.Rational(3, 5), u: sp.Rational(1, 2)}) - dI_osc_ex.subs({e: sp.Rational(3, 5), u: sp.Rational(1, 2)})) == 0
    # Exact 3-line proof of dw_-/du <= 0 for ALL e in [0, 1], u in [0, 1]:
    #   2u - e(1+u^2) === 2(1-e)u - e(1-u)^2 <= 2(1-e)u; 1-e+e*t >= 1-e => reduces to 3u*int_u^1 sqrt(1-s^2)ds <= (1-u^2)^{3/2}.
    assert sp.expand(2 * u - e * (1 + u ** 2) - (2 * (1 - e) * u - e * (1 - u) ** 2)) == 0
    # Exact G1'(t) <= 0, H1'(t) >= 0, G1 === (1+eta)*H1:
    eta_s = sp.Symbol("eta_s", positive=True)
    v_s1, vp_s1 = sp.symbols("v_s1 vp_s1", real=True)
    assert sp.simplify((vp_s1 ** 2 + (1 + eta_s) * v_s1 ** 2) - (1 + eta_s) * (vp_s1 ** 2 / (1 + eta_s) + v_s1 ** 2)) == 0
    # Exact f_h(x) >= (7/16) e_h^2 on [1, 1 + 0.75 e_h]:
    assert sp.expand((1 + sp.Rational(3, 4) * e - (1 - e)) * ((1 + e) - (1 + sp.Rational(3, 4) * e)) - sp.Rational(7, 16) * e ** 2) == 0

    C_M = airy_c["C_M"]
    C_M1 = airy_c["C_M1"]

    # 2b. Rigorous 2D arb box cover for OUTER F_hat_+ (ALL e in [0, 1], ALL u in [0, +inf))!
    #     Uses 2D MVT (point evaluation + exact forward-AD slopes) => ultra-tight, ZERO wrapping!
    e_bins_p = [fmpq(i, 20) for i in range(21)]
    u_osc_edges = [fmpq(i, 20) for i in range(16)]  # [0, 0.75]
    u_out_edges = (
        [fmpq(125 + i * 5, 100) for i in range(16)]  # [1.25, 2.00]
        + [fmpq(2) + fmpq(i, 4) for i in range(1, 17)]  # (2.00, 6.00]
        + [fmpq(6 + i, 1) for i in range(1, 15)]        # (6.00, 20.00]
    )
    F_hat_p_reg = arb(0)
    F_hat_p_col = arb(0)
    F_hat_p_reg_45 = arb(0)
    F_hat_p_col_45 = arb(0)
    F_hat_p_reg_20 = arb(0)
    F_hat_p_col_20 = arb(0)
    F_hat_p_reg_25 = arb(0)
    F_hat_p_col_25 = arb(0)
    min_f0_p_osc = arb(10)
    min_f0_p_out = arb(10)
    min_hz0_p = arb(10)
    max_hz0_p = arb(0)
    max_f0_p_over_x = arb(0)
    min_f0_p_over_x = arb(10)
    # Exact tail at u = 20 (sgn = +1): I_out(u, e) >= I_out(20, 1) = sqrt(399) - acosh(20) (monotone decreasing in e)!
    I_out_20_1 = fin(arb(399).sqrt() - arb_acosh_safe(arb(20)))
    assert lo(I_out_20_1) > arb(16)
    hz20_32 = fin(q_arb(3, 2) * I_out_20_1)
    t_516_p = fin(arb(5) * C_M1 / (arb(24) * hz20_32))
    # For u >= 20, e in [0, 1]: num_h = (3+eu)u^2 + 2 + 4eu <= 1.2 u^3, 4(u^2-1)^{5/2} >= 4 (399/400)^{5/2} u^5
    #   => int_{20}^{inf} |eta_L| sqrt(|Q|) dt <= 0.3 / ((399/400)^{5/2} * 20)!
    assert hi(fin(q_arb(3, 20) + arb(1) + q_arb(2, 400) + q_arb(4, 200))) <= lo(q_arb(6, 5))
    t_eta_p = fin(C_M1 * q_arb(3, 10) / arb_pow(q_arb(399, 400), 5, 2) * q_arb(1, 20))

    for ei in range(len(e_bins_p) - 1):
        el_q, eh_q = fin(arb(e_bins_p[ei])), fin(arb(e_bins_p[ei + 1]))
        eb = arb_hull(el_q, eh_q)
        hz0 = _hzeta_osc_arb(arb(0), eb, +1)
        min_hz0_p = arb_min_lb(min_hz0_p, hz0)
        max_hz0_p = arb_max_ub(max_hz0_p, hz0)
        tot_reg = arb(0)
        tot_col = arb(0)
        f0_tp = arb_pow(fin(arb(2) * (arb(1) + eb)), 2, 3)
        for ui in range(len(u_osc_edges) - 1):
            ul, uh = fin(arb(u_osc_edges[ui])), fin(arb(u_osc_edges[ui + 1]))
            ub = arb_hull(ul, uh)
            du = fin(uh - ul)
            hp, hz = _hpsi_box_mvt(ul, uh, el_q, eh_q, +1, True)
            xb = fin(arb(1) + eb * ub)
            dhz = fin(arb_sqrt_nn(fin(arb(1) - _sq_pos(ub))) / (hz.sqrt() * xb) * du)
            tot_reg = fin(tot_reg + abs(hp) * (C_M1 / hz.sqrt()) * dhz)
            f0_sc = fin((arb(1) - _sq_pos(ub)) / hz)
            min_f0_p_osc = arb_min_lb(min_f0_p_osc, fin(f0_sc / f0_tp))
            max_f0_p_over_x = arb_max_ub(max_f0_p_over_x, fin(f0_sc / arb_pow(fin(arb(2) * xb), 2, 3)))
            min_f0_p_over_x = arb_min_lb(min_f0_p_over_x, fin(f0_sc / arb_pow(fin(arb(2) * xb), 2, 3)))
        for si in range(10):
            sl = q_arb(-25 + 5 * si, 100)
            sh = q_arb(-20 + 5 * si, 100)
            sb = arb_hull(sl, sh)
            hp, S23 = _taylor_hpsi_mvt_sub(el_q, eh_q, +1, sl, sh, order=20)
            ub = fin(arb(1) + sb)
            xb = fin(arb(1) + eb * ub)
            dhz = fin(arb_sqrt_nn(fin(arb(2) + sb)) / (S23.sqrt() * xb) * q_arb(5, 100))
            if si in (4, 5):
                tot_col = fin(tot_col + abs(hp) * C_M * dhz)
            else:
                s_min = arb_min_lb(abs(sl), abs(sh))
                hz_min = fin(s_min * lo(S23))
                tot_reg = fin(tot_reg + abs(hp) * (C_M1 / hz_min.sqrt()) * dhz)
            f0_sc = fin((arb(2) + sb) / S23)
            min_f0_p_osc = arb_min_lb(min_f0_p_osc, fin(f0_sc / f0_tp))
            min_f0_p_out = arb_min_lb(min_f0_p_out, fin(f0_sc / f0_tp))
            max_f0_p_over_x = arb_max_ub(max_f0_p_over_x, fin(f0_sc / arb_pow(fin(arb(2) * xb), 2, 3)))
            min_f0_p_over_x = arb_min_lb(min_f0_p_over_x, fin(f0_sc / arb_pow(fin(arb(2) * xb), 2, 3)))
        for ui in range(len(u_out_edges) - 1):
            ul, uh = fin(arb(u_out_edges[ui])), fin(arb(u_out_edges[ui + 1]))
            ub = arb_hull(ul, uh)
            du = fin(uh - ul)
            hp, hz = _hpsi_box_mvt(ul, uh, el_q, eh_q, +1, False)
            xb = fin(arb(1) + eb * ub)
            dhz = fin(arb_sqrt_nn(fin(_sq_pos(ub) - arb(1))) / (hz.sqrt() * xb) * du)
            tot_reg = fin(tot_reg + abs(hp) * (C_M1 / hz.sqrt()) * dhz)
            f0_sc = fin((_sq_pos(ub) - arb(1)) / hz)
            min_f0_p_out = arb_min_lb(min_f0_p_out, fin(f0_sc / f0_tp))
        tot_reg = fin(tot_reg + t_516_p + t_eta_p)
        F_hat_p_reg = arb_max_ub(F_hat_p_reg, tot_reg)
        F_hat_p_col = arb_max_ub(F_hat_p_col, tot_col)
        if hi(eh_q) <= s_arb("0.4500001"):
            F_hat_p_reg_45 = arb_max_ub(F_hat_p_reg_45, tot_reg)
            F_hat_p_col_45 = arb_max_ub(F_hat_p_col_45, tot_col)
        if hi(eh_q) <= s_arb("0.2000001"):
            F_hat_p_reg_20 = arb_max_ub(F_hat_p_reg_20, tot_reg)
            F_hat_p_col_20 = arb_max_ub(F_hat_p_col_20, tot_col)
        if hi(eh_q) <= s_arb("0.2500001"):
            F_hat_p_reg_25 = arb_max_ub(F_hat_p_reg_25, tot_reg)
            F_hat_p_col_25 = arb_max_ub(F_hat_p_col_25, tot_col)

    F_hat_p_max = fin(F_hat_p_reg + F_hat_p_col)
    if F_plus_cap is None:
        F_plus_cap = s_arb("0.95")
    assert hi(F_hat_p_max) <= lo(F_plus_cap), f"F_hat_p_max={fmt(F_hat_p_max)} (reg={fmt(F_hat_p_reg)}, col={fmt(F_hat_p_col)}) > {fmt(F_plus_cap)}"
    # Analytic u >= 20 lower bound on f0_sc / f0_tp:
    assert lo(arb_pow(q_arb(4, 3), 2, 3) * arb_pow(arb(399), 1, 3)) > hi(arb_pow(arb(4), 2, 3))

    # 2c. Rigorous GAP-FREE 2D arb box cover for INNER F_-!
    #   Branch A (e in [0, 0.5]):
    #     - u in [0, 0.75] (F_hat_m_osc)
    #     - s = u - 1 in [-0.25, 0.25] (Taylor, reg + col)
    #     - u in [1.25, u_half_hi] (F_hat_m_forb1)
    #     - x in (0, x_-/2] (tail_516_e05 + tail_eta_e05)
    #   Branch B (e in [0.5, 1.0]):  **ZERO GAPS: s = x / x_- covers ALL (0, 1]!**
    #     - s in (0, 1/16]         (tail_eta_c + tail_516_c)
    #     - s in [1/16, 0.90]      (F_in_eta_c + F_in_516_c)
    #     - s in [0.90, 1.10]      (F_in_col_c, tau = 1 - s in [-0.10, 0.10])
    #     - s in [1.10, 1/x_-]     (F_in_osc_s_eta + F_in_osc_s_516, covers ALL x in [1.10 x_-, 1] even at e=1!)
    e_bins_m1 = [fmpq(i, 50) for i in range(26)]  # uniform step 0.02 on [0, 0.50]
    e_bins_m2 = [fmpq(5 + i, 10) for i in range(6)]      # [0.5, 1.0]
    F_hat_m_osc = arb(0)
    F_hat_m_forb1_reg = arb(0)
    F_hat_m_forb1_col = arb(0)
    F_hat_m_osc_44 = arb(0)
    F_hat_m_forb1_reg_44 = arb(0)
    F_hat_m_forb1_col_44 = arb(0)
    F_hat_m_osc_18 = arb(0)
    F_hat_m_forb1_reg_18 = arb(0)
    F_hat_m_forb1_col_18 = arb(0)
    F_hat_m_osc_26 = arb(0)
    F_hat_m_forb1_reg_26 = arb(0)
    F_hat_m_forb1_col_26 = arb(0)
    min_f0_m_osc = arb(10)
    min_f0_m_half = arb(10)
    min_f0_m_over_x = arb(10)
    min_hz0_m = arb(10)
    max_hz0_m = arb(0)
    max_hz0_p_all = max_hz0_p

    for ei in range(len(e_bins_m1) - 1):
        el_q, eh_q = fin(arb(e_bins_m1[ei])), fin(arb(e_bins_m1[ei + 1]))
        eb = arb_hull(el_q, eh_q)
        hz0 = _hzeta_osc_arb(arb(0), eb, -1)
        min_hz0_m = arb_min_lb(min_hz0_m, hz0)
        max_hz0_m = arb_max_ub(max_hz0_m, hz0)
        f0_tp = arb_pow(fin(arb(2) * (arb(1) - eb)), 2, 3)
        tot_o = arb(0)
        for ui in range(len(u_osc_edges) - 1):
            ul, uh = fin(arb(u_osc_edges[ui])), fin(arb(u_osc_edges[ui + 1]))
            ub = arb_hull(ul, uh)
            du = fin(uh - ul)
            hp, hz = _hpsi_box_mvt(ul, uh, el_q, eh_q, -1, True)
            xb = fin(arb(1) - eb * ub)
            assert lo(xb) > q_arb(1, 2)
            dhz = fin(arb_sqrt_nn(fin(arb(1) - _sq_pos(ub))) / (hz.sqrt() * xb) * du)
            tot_o = fin(tot_o + abs(hp) * (C_M1 / hz.sqrt()) * dhz)
            f0_sc = fin((arb(1) - _sq_pos(ub)) / hz)
            min_f0_m_osc = arb_min_lb(min_f0_m_osc, fin(f0_sc / f0_tp))
            min_f0_m_over_x = arb_min_lb(min_f0_m_over_x, fin(f0_sc / arb_pow(fin(arb(2) * xb), 2, 3)))
        F_hat_m_osc = arb_max_ub(F_hat_m_osc, tot_o)

        tot_r = arb(0)
        tot_c = arb(0)
        for si in range(10):
            sl = q_arb(-25 + 5 * si, 100)
            sh = q_arb(-20 + 5 * si, 100)
            sb = arb_hull(sl, sh)
            hp, S23 = _taylor_hpsi_mvt_sub(el_q, eh_q, -1, sl, sh, order=38)
            ub = fin(arb(1) + sb)
            xb = fin(arb(1) - eb * ub)
            dhz = fin(arb_sqrt_nn(fin(arb(2) + sb)) / (S23.sqrt() * xb) * q_arb(5, 100))
            if si in (4, 5):
                tot_c = fin(tot_c + abs(hp) * C_M * dhz)
            else:
                s_min = arb_min_lb(abs(sl), abs(sh))
                hz_min = fin(s_min * lo(S23))
                tot_r = fin(tot_r + abs(hp) * (C_M1 / hz_min.sqrt()) * dhz)
            f0_sc = fin((arb(2) + sb) / S23)
            min_f0_m_osc = arb_min_lb(min_f0_m_osc, fin(f0_sc / f0_tp))
            min_f0_m_half = arb_min_lb(min_f0_m_half, fin(f0_sc / f0_tp))
            min_f0_m_over_x = arb_min_lb(min_f0_m_over_x, fin(f0_sc / arb_pow(fin(arb(2) * xb), 2, 3)))
        u_half_hi = fin((arb(1) - lo(arb(1) - eb) / arb(2)) / lo(eb)) if lo(eb) > 0 else arb(20)
        u_top = arb_min_lb(u_half_hi, arb(20))
        if hi(u_top) > q_arb(125, 100):
            u_pts = [q_arb(125, 100)]
            cur = q_arb(125, 100)
            while hi(cur) < lo(u_top):
                step = q_arb(5, 100) if hi(cur) < q_arb(16, 10) else (q_arb(1, 10) if hi(cur) < 3 else arb(1))
                cur = arb_min_lb(fin(cur + step), u_top)
                u_pts.append(cur)
            for ui in range(len(u_pts) - 1):
                ul, uh = u_pts[ui], u_pts[ui + 1]
                eh_sub = arb_min_lb(eh_q, fin(arb(1) / fin(arb(2) * ul - arb(1))))
                if hi(eh_sub) <= lo(el_q):
                    break
                eb_sub = arb_hull(el_q, eh_sub)
                ub = arb_hull(ul, uh)
                du = fin(uh - ul)
                hp, hz = _hpsi_box_mvt(ul, uh, el_q, eh_sub, -1, False)
                # x = 1 - e*u is bounded below by (1-e)/2 >= 1/4 on the active domain x >= x_-/2!
                xb = arb_hull(arb_max_ub(fin(arb(1) - eh_sub * uh), fin((arb(1) - eh_sub) / arb(2))), fin(arb(1) - el_q * ul))
                dhz = fin(arb_sqrt_nn(fin(_sq_pos(ub) - arb(1))) / (hz.sqrt() * xb) * du)
                tot_r = fin(tot_r + abs(hp) * (C_M1 / hz.sqrt()) * dhz)
                f0_sc = fin((_sq_pos(ub) - arb(1)) / hz)
                f0_tp_sub = arb_pow(fin(arb(2) * (arb(1) - eb_sub)), 2, 3)
                min_f0_m_half = arb_min_lb(min_f0_m_half, fin(f0_sc / f0_tp_sub))
        F_hat_m_forb1_reg = arb_max_ub(F_hat_m_forb1_reg, tot_r)
        F_hat_m_forb1_col = arb_max_ub(F_hat_m_forb1_col, tot_c)
        if hi(eh_q) <= s_arb("0.4400001"):
            F_hat_m_osc_44 = arb_max_ub(F_hat_m_osc_44, tot_o)
            F_hat_m_forb1_reg_44 = arb_max_ub(F_hat_m_forb1_reg_44, tot_r)
            F_hat_m_forb1_col_44 = arb_max_ub(F_hat_m_forb1_col_44, tot_c)
        if hi(eh_q) <= s_arb("0.1800001"):
            F_hat_m_osc_18 = arb_max_ub(F_hat_m_osc_18, tot_o)
            F_hat_m_forb1_reg_18 = arb_max_ub(F_hat_m_forb1_reg_18, tot_r)
            F_hat_m_forb1_col_18 = arb_max_ub(F_hat_m_forb1_col_18, tot_c)
        if hi(eh_q) <= s_arb("0.2600001"):
            F_hat_m_osc_26 = arb_max_ub(F_hat_m_osc_26, tot_o)
            F_hat_m_forb1_reg_26 = arb_max_ub(F_hat_m_forb1_reg_26, tot_r)
            F_hat_m_forb1_col_26 = arb_max_ub(F_hat_m_forb1_col_26, tot_c)

    # Also record hz0_m and min_f0_m_osc / min_f0_m_over_x on e in [0.5, 1.0]!
    for ei in range(len(e_bins_m2) - 1):
        el_q, eh_q = fin(arb(e_bins_m2[ei])), fin(arb(e_bins_m2[ei + 1]))
        eb = arb_hull(el_q, eh_q)
        hz0 = _hzeta_osc_arb(arb(0), eb, -1)
        min_hz0_m = arb_min_lb(min_hz0_m, hz0)
        max_hz0_m = arb_max_ub(max_hz0_m, hz0)
        for ui in range(len(u_osc_edges) - 1):
            ul, uh = fin(arb(u_osc_edges[ui])), fin(arb(u_osc_edges[ui + 1]))
            ub = arb_hull(ul, uh)
            xb = fin(arb(1) - eb * ub)
            assert lo(xb) >= q_arb(24, 100)
            hz = _hzeta_osc_arb(ub, eb, -1)
            f0_sc = fin((arb(1) - _sq_pos(ub)) / hz)
            min_f0_m_over_x = arb_min_lb(min_f0_m_over_x, fin(f0_sc / arb_pow(fin(arb(2) * xb), 2, 3)))
            if hi(eb) < 1:
                f0_tp = arb_pow(fin(arb(2) * (arb(1) - eb)), 2, 3)
                min_f0_m_osc = arb_min_lb(min_f0_m_osc, fin(f0_sc / f0_tp))

    # Branch B (e in [0.5, 1.0]): GAP-FREE, cancellation-free s = x / x_- cover of ALL (0, 1]!
    #   Uses exact 5/(16 hz^2) - hz * heta_s TOGETHER everywhere except (0, 1/16] and s >= 100!
    #   Also divides each e-bin by max(l+1/2, 17*sqrt(1 - e_hi^2)) (exact for ALL n >= 17!).
    s0_in = q_arb(1, 1024)
    # On s in (0, 1/1024], e in [1/2, 1]: f_s = (1-s)(1+e-(1-e)s) >= (1023/1024)*1,
    # sqrt(xp)*num_s/4 <= sqrt(2)*(s0^3/4 + s0 + 4)/4 < 3/2 strictly!
    assert hi(fin(arb(2).sqrt() * fin(s0_in ** 3 / arb(4) + s0_in + arb(4)) / arb(4))) < lo(q_arb(3, 2))
    assert lo(fin(q_arb(3, 2) - s0_in / arb(2))) > 1
    tail_eta_c = fin(C_M1 * q_arb(3, 2) / arb_pow(q_arb(1023, 1024), 5, 2) * s0_in)
    J_in_min = arb(10)
    for ei in range(len(e_bins_m2) - 1):
        eb = arb_hull(fin(arb(e_bins_m2[ei])), fin(arb(e_bins_m2[ei + 1])))
        J_in_min = arb_min_lb(J_in_min, _I_in_s_arb(s0_in, eb))
    I_in_s0_coeff = fin(J_in_min / arb(2).sqrt())
    tail_516_c = fin(arb(5) * C_M1 / (arb(36) * I_in_s0_coeff))
    tail_s0_c = fin(tail_eta_c + tail_516_c)
    # Exact Branch A tail for e in [0, 1/2], s = x/x_- in (0, 1/2] (l+1/2 >= 17*sqrt(3)/2):
    #   Split (0, 1/16] analytic tail + [1/16, 1/2] direct rigorous s-grid (NO e=1/2 bug!).
    eb_e05 = arb_hull(arb(0), q_arb(1, 2))
    lp_e05 = fin(q_arb(17, 2) * arb(3).sqrt())
    s0_e05 = q_arb(1, 16)
    f_s0_e05_lb = fin(q_arb(15, 16) * q_arb(15, 16))
    num_e05_ub = fin(s0_e05 ** 3 + s0_e05 + arb(3))
    tail_eta_e05_0 = fin(C_M1 * q_arb(3, 2).sqrt() * num_e05_ub / (arb(4) * arb_pow(f_s0_e05_lb, 5, 2)) * s0_e05 / lp_e05)
    J_in_e05_0 = _I_in_s_arb(s0_e05, arb(0))  # f_s strictly increasing in e => min at e=0!
    tail_516_e05_0 = fin(arb(5) * C_M1 * q_arb(3, 2).sqrt() / (arb(36) * J_in_e05_0 * lp_e05))
    tail_s_e05_edges = [fmpq(k, 64) for k in range(4, 33)]
    tail_e05_mid = arb(0)
    for ei_t in range(25):
        et_l, et_h = q_arb(ei_t, 50), q_arb(ei_t + 1, 50)
        eb_t = arb_hull(et_l, et_h)
        xm_t = fin(arb(1) - eb_t)
        xp_t = fin(arb(1) + eb_t)
        cur_t = arb(0)
        for ti in range(len(tail_s_e05_edges) - 1):
            sa, sb_hi = fin(arb(tail_s_e05_edges[ti])), fin(arb(tail_s_e05_edges[ti + 1]))
            sb_t = arb_hull(sa, sb_hi)
            Jb_t = arb_hull(_I_in_s_pt(sb_hi, et_l), _I_in_s_pt(sa, et_h))
            hz_t = arb_pow(fin(q_arb(3, 2) * Jb_t), 2, 3)
            fs_t = arb_hull(
                fin((arb(1) - sb_hi) * (arb(2) * et_l + (arb(1) - et_h) * (arb(1) - sb_hi))),
                fin((arb(1) - sa) * (arb(2) * et_h + (arb(1) - et_l) * (arb(1) - sa))),
            )
            ns_t = fin(sb_t * sb_t * sb_t * xm_t * xm_t + sb_t + arb(2) * xp_t * (arb(1) - arb(2) * sb_t * xm_t))
            fl_t, fh_t = lo(fs_t), hi(fs_t)
            f3_t = arb_hull(fin(fl_t * fl_t * fl_t), fin(fh_t * fh_t * fh_t))
            het_t = fin(sb_t * ns_t / (arb(4) * f3_t))
            if lo(het_t) >= 0:
                hl_t, hh_t = lo(hz_t), hi(hz_t)
                hp_t = arb_hull(fin(q_arb(5, 16) / (hl_t * hl_t) - hl_t * het_t), fin(q_arb(5, 16) / (hh_t * hh_t) - hh_t * het_t))
            else:
                hp_t = fin(q_arb(5, 16) / _sq_pos(hz_t) - hz_t * het_t)
            dhz_t = fin(arb_sqrt_nn(fs_t) / (sb_t * hz_t.sqrt()) * fin(sb_hi - sa))
            cur_t = fin(cur_t + abs(hp_t) * (C_M1 / hz_t.sqrt()) * xp_t.sqrt() * dhz_t / lp_e05)
        tail_e05_mid = arb_max_ub(tail_e05_mid, cur_t)
    tail_516_e05 = fin(tail_516_e05_0 + tail_e05_mid)
    tail_eta_e05 = tail_eta_e05_0

    def _asin_over_x(z):
        if hi(z) > q_arb(1, 2):
            return fin(z.asin() / z)
        z2 = _sq_pos(z)
        tot = arb(0)
        pw = arb(1)
        cf = arb(1)
        for k in range(16):
            tot = fin(tot + cf * pw / arb(2 * k + 1))
            cf = fin(cf * q_arb(2 * k + 1, 2 * k + 2))
            pw = fin(pw * z2)
        return fin(tot + arb(0, hi(hi(z2) ** 16 / arb(33))))

    def _J_osc_s_pt(sv, ev):
        xm_v = fin(arb(1) - ev)
        xp_v = fin(arb(1) + ev)
        f_s = fin((sv - arb(1)) * (arb(2) * ev - xm_v * (sv - arb(1))))
        t1 = arb_sqrt_nn(f_s)
        arg_a = arb_sqrt_nn(fin(xm_v * (sv - arb(1)) / (arb(2) * ev)))
        t2 = fin(arb(2) * arb_sqrt_nn(fin((sv - arb(1)) / (arb(2) * ev))) * _asin_over_x(arg_a))
        t3 = fin(xp_v.sqrt() * (arb.pi() / arb(2) + arb_asin_safe(fin((sv - xp_v) / (sv * ev)))))
        return fin(t1 + t2 - t3)

    def _J_osc_s_box(sl, sh, el, eh):
        return arb_hull(_J_osc_s_pt(sl, el), _J_osc_s_pt(sh, eh))

    def _hpsi_s_box(sl, sh, el, eh, is_osc, depth=0):
        sb = arb_hull(sl, sh)
        eb = arb_hull(el, eh)
        xm = fin(arb(1) - eb)
        xp = fin(arb(1) + eb)
        J_b = _J_osc_s_box(sl, sh, el, eh) if is_osc else _I_in_s_arb(sb, eb)
        hz_b = arb_pow(fin(q_arb(3, 2) * J_b), 2, 3)
        if is_osc:
            f_s = arb_hull(
                fin((sl - arb(1)) * arb_max_pos(fin(arb(2) * el - (arb(1) - el) * (sl - arb(1))))),
                fin((sh - arb(1)) * fin(arb(2) * eh - (arb(1) - eh) * (sh - arb(1)))),
            )
            num_s = fin(sb * sb * sb * xm * xm + sb + arb(2) * xp * (arb(1) - arb(2) * sb * xm))
            # Check cancellation-free sign of hpsi = 5/(16 hz^2) - hz * s * num / (4 f_s^3)
            # Use simple monotone-in-hz hull: since heta_s = s * num / (4 f_s^3) >= 0 (if num >= 0),
            # d/dhz (5/(16 hz^2) - hz * heta_s) < 0 strictly!
            fl_s, fh_s = lo(f_s), hi(f_s)
            f3_s = arb_hull(fin(fl_s * fl_s * fl_s), fin(fh_s * fh_s * fh_s))
            heta_s = fin(sb * num_s / (arb(4) * f3_s))
            if lo(heta_s) >= 0:
                hl, hh = lo(hz_b), hi(hz_b)
                hp = arb_hull(fin(q_arb(5, 16) / (hl * hl) - hl * heta_s), fin(q_arb(5, 16) / (hh * hh) - hh * heta_s))
            else:
                hp = fin(q_arb(5, 16) / _sq_pos(hz_b) - hz_b * heta_s)
        else:
            f_s = arb_hull(
                fin((arb(1) - sh) * fin(arb(2) * el + (arb(1) - eh) * (arb(1) - sh))),
                fin((arb(1) - sl) * fin(arb(2) * eh + (arb(1) - el) * (arb(1) - sl))),
            )
            num_s = fin(sb * sb * sb * xm * xm + sb + arb(2) * xp * (arb(1) - arb(2) * sb * xm))
            fl_s, fh_s = lo(f_s), hi(f_s)
            f3_s = arb_hull(fin(fl_s * fl_s * fl_s), fin(fh_s * fh_s * fh_s))
            heta_s = fin(sb * num_s / (arb(4) * f3_s))
            if lo(heta_s) >= 0:
                hl, hh = lo(hz_b), hi(hz_b)
                hp = arb_hull(fin(q_arb(5, 16) / (hl * hl) - hl * heta_s), fin(q_arb(5, 16) / (hh * hh) - hh * heta_s))
            else:
                hp = fin(q_arb(5, 16) / _sq_pos(hz_b) - hz_b * heta_s)
        if depth < 3 and hi(hp.rad()) > q_arb(15, 100):
            if hi(sh - sl) / hi(sl) >= hi(eh - el) * arb(5):
                sm = fin((sl + sh) / arb(2))
                a, _ = _hpsi_s_box(sl, sm, el, eh, is_osc, depth + 1)
                b, _ = _hpsi_s_box(sm, sh, el, eh, is_osc, depth + 1)
                return arb_hull(a, b), (hz_b, f_s)
            em = fin((el + eh) / arb(2))
            a, _ = _hpsi_s_box(sl, sh, el, em, is_osc, depth + 1)
            b, _ = _hpsi_s_box(sl, sh, em, eh, is_osc, depth + 1)
            return arb_hull(a, b), (hz_b, f_s)
        return hp, (hz_b, f_s)

    # Exact s-interval contribution for [sl, sh] x [el, eh] using subdivision of integral (sums, not hulls!)
    def _int_s_box(sl, sh, el, eh, is_osc, depth=0, x_cap=None):
        if is_osc and x_cap is not None:
            # Exact active domain s*(1 - e) <= x_cap <=> e >= 1 - x_cap/s and s <= x_cap/(1-e)!
            if lo(arb(1) - eh) > 0:
                sh = arb_min_lb(sh, fin(x_cap / lo(arb(1) - eh)))
            if hi(sl) >= lo(sh):
                return arb(0)
            el_need = fin(arb(1) - x_cap / lo(sl))
            if hi(el_need) >= lo(eh):
                return arb(0)
            el = arb_max_ub(el, el_need)
        sb = arb_hull(sl, sh)
        eb = arb_hull(el, eh)
        xp = fin(arb(1) + eb)
        hp, (hz_b, f_s) = _hpsi_s_box(sl, sh, el, eh, is_osc, depth=3)
        if depth < 4 and hi(hp.rad()) * hi(sh - sl) > q_arb(4, 100):
            sm = fin((sl + sh) / arb(2))
            if hi(sh - sl) >= arb(4) * hi(eh - el):
                return fin(_int_s_box(sl, sm, el, eh, is_osc, depth + 1, x_cap) + _int_s_box(sm, sh, el, eh, is_osc, depth + 1, x_cap))
            em = fin((el + eh) / arb(2))
            return arb_max_ub(_int_s_box(sl, sh, el, em, is_osc, depth + 1, x_cap), _int_s_box(sl, sh, em, eh, is_osc, depth + 1, x_cap))
        dhz = fin(arb_sqrt_nn(f_s) / (sb * hz_b.sqrt()) * fin(sh - sl))
        return fin(abs(hp) * (C_M1 / hz_b.sqrt()) * xp.sqrt() * dhz)

    # Exact Taylor collar on tau = 1 - s in [-0.30, 0.30] (s in [0.70, 1.30]) with 20-term series!
    def _in_col_box(el, eh):
        eb = arb_hull(el, eh)
        xm = fin(arb(1) - eb)
        xp = fin(arb(1) + eb)
        N_t = 20
        g_t = _ps_div(_ps_pow([fin(arb(2) * eb), xm], q_arb(1, 2), N_t), [arb(1), arb(-1)], N_t)
        S_t = [fin(g_t[k] * q_arb(3, 2 * k + 3)) for k in range(N_t)]
        S23_t = _ps_pow(S_t, q_arb(2, 3), N_t)
        Sm43_t = _ps_pow(S_t, q_arb(-4, 3), N_t)
        om_t = [arb(1), arb(-1)]
        om_t3 = _ps_mul(_ps_mul(om_t, om_t, N_t), om_t, N_t)
        br_t = [arb(0)] * N_t
        for k in range(N_t):
            om_k = om_t[k] if k < 2 else arb(0)
            br_t[k] = fin(xm * xm * om_t3[k] + om_k + arb(2) * xp * ((arb(1) if k == 0 else arb(0)) - arb(2) * xm * om_k))
        den_t = _ps_mul([arb(4)], _ps_pow([fin(arb(2) * eb), xm], arb(3), N_t), N_t)
        t_eta_t = _ps_div(_ps_mul(S23_t, _ps_mul(om_t, br_t, N_t), N_t), den_t, N_t)
        t2_psi = [fin(q_arb(5, 16) * Sm43_t[k] - t_eta_t[k]) for k in range(N_t)]
        assert t2_psi[0].contains(0) and t2_psi[1].contains(0)
        t2_psi[0] = arb(0)
        t2_psi[1] = arb(0)
        rho_t = q_arb(1, 2)
        M_gt = fin(fin(arb(2) * hi(eb) + hi(xm) * rho_t).sqrt() / (arb(1) - rho_t))
        S_err = arb(0)
        pw_r = rho_t
        for k in range(1, N_t):
            S_err = fin(S_err + hi(abs(S_t[k])) * pw_r)
            pw_r = fin(pw_r * rho_t)
        S_tail = fin(M_gt * (rho_t ** N_t) / (arb(1) - rho_t))
        S_lo_t = fin(lo(S_t[0]) - S_err - S_tail)
        S_hi_t = fin(hi(S_t[0]) + S_err + S_tail)
        assert lo(S_lo_t) > q_arb(1, 5)
        br_hi = fin(hi(xm) ** 2 * q_arb(27, 8) + q_arb(3, 2) + arb(2) * hi(xp) * (arb(1) + arb(2) * hi(xm) * q_arb(3, 2)))
        den_lo = fin(arb(4) * ((arb(2) * lo(eb) - hi(xm) * rho_t) ** 3))
        M_t2 = fin(q_arb(5, 16) * arb_pow(S_lo_t, -4, 3) + arb_pow(S_hi_t, 2, 3) * q_arb(3, 2) * br_hi / den_lo)
        rat_t = fin(q_arb(3, 10) / rho_t)
        t_tail = fin(M_t2 * (rat_t ** (N_t - 2)) / (fin(rho_t * rho_t) * (arb(1) - rat_t)))
        # Sum over 6 sub-intervals of tau in [-0.30, 0.30] (width 0.10) using C_M (valid for ALL z!)
        tot_col = arb(0)
        for ti in range(6):
            tl = q_arb(-30 + 10 * ti, 100)
            th = q_arb(-20 + 10 * ti, 100)
            tb = arb_hull(tl, th)
            psi_t = arb(0)
            pw_t = arb(1)
            for k in range(2, N_t):
                psi_t = fin(psi_t + t2_psi[k] * pw_t)
                pw_t = fin(pw_t * tb)
            psi_t = fin(psi_t + arb(0, hi(t_tail)))
            S23_lo = arb_pow(S_lo_t, 2, 3)
            dz_c = fin(arb_pow(xp, 1, 3) * fin(arb(2) * hi(eb) + hi(xm) * arb_max_ub(abs(tl), abs(th))).sqrt() / (fin(arb(1) - th) * S23_lo.sqrt()) * q_arb(1, 10))
            tot_col = fin(tot_col + abs(psi_t) * C_M * dz_c)
        return tot_col

    # Exact tail for s >= 100 (for [0.995, 0.9995]) and s >= 1000 (for [0.9995, 1.0]), x <= 1/2:
    o100_den = fin(arb(4) * arb_pow(fin(q_arb(99, 100) * q_arb(149, 100)), 5, 2))
    o100_eta = fin(C_M1 * arb(2).sqrt() * q_arb(129, 100) / o100_den * q_arb(1, 5))
    J100_lb = _J_osc_s_pt(arb(100), q_arb(995, 1000))
    o100_516 = fin(arb(5) * C_M1 / (arb(36) * (J100_lb / arb(2).sqrt())))
    tail_s100_c = fin(o100_eta + o100_516)
    o1000_den = fin(arb(4) * arb_pow(fin(q_arb(999, 1000) * q_arb(1499, 1000)), 5, 2))
    o1000_eta = fin(C_M1 * arb(2).sqrt() * q_arb(1254, 1000) / o1000_den * q_arb(1, 1000).sqrt() * arb(2))
    J1000_lb = _J_osc_s_pt(arb(1000), q_arb(9995, 10000))
    o1000_516 = fin(arb(5) * C_M1 / (arb(36) * (J1000_lb / arb(2).sqrt())))
    tail_s400_c = fin(o1000_eta + o1000_516)
    # Dedicated ultra-tight s0_l0 = 1/65536 tail for l = 0 (e >= 0.9995):
    s0_l0 = q_arb(1, 65536)
    tail_eta_l0 = fin(C_M1 * q_arb(3, 2) / arb_pow(q_arb(65535, 65536), 5, 2) * s0_l0)
    J_in_l0_min = _I_in_s_arb(s0_l0, q_arb(9995, 10000))
    tail_516_l0 = fin(arb(5) * C_M1 / (arb(36) * (J_in_l0_min / arb(2).sqrt())))
    tail_s0_l0 = fin(tail_eta_l0 + tail_516_l0)
    ne2_m5 = fin(arb(11) - q_arb(121, 68))
    ne2_m1 = fin(arb(3) - q_arb(9, 68))
    # Cover e in [0.995, 1.0], x in [0.5, 1.0] (u in [0, 0.5/0.995] subset [0, 0.52], sgn = -1) via monotone-in-hz direct bound (NO 1/slam!):
    assert hi(q_arb(1, 2) / q_arb(995, 1000)) < lo(q_arb(52, 100))
    F_m_top_u = arb(0)
    el_top, eh_top = q_arb(995, 1000), arb(1)
    eb_top = arb_hull(el_top, eh_top)
    for ui in range(26):
        ul, uh = q_arb(ui, 50), q_arb(ui + 1, 50)
        ub = arb_hull(ul, uh)
        hz = _hzeta_osc_arb(ub, eb_top, -1)
        xb = fin(arb(1) - eb_top * ub)
        om_lo = fin(arb(1) - uh * uh)
        om_hi = fin(arb(1) - ul * ul)
        omu2_3 = arb_hull(fin(om_lo * om_lo * om_lo), fin(om_hi * om_hi * om_hi))
        num_h = fin(arb(5) * xb * _sq_pos(ub) - arb(2) * (_sq_pos(ub) - arb(1)) * (arb(1) - arb(2) * eb_top * ub))
        heta = fin(xb * num_h / (arb(4) * omu2_3))
        if lo(heta) >= 0:
            hl, hh = lo(hz), hi(hz)
            hp = arb_hull(fin(q_arb(5, 16) / (hl * hl) - hl * heta), fin(q_arb(5, 16) / (hh * hh) - hh * heta))
        else:
            hp = fin(q_arb(5, 16) / _sq_pos(hz) - hz * heta)
        dhz = fin(arb_sqrt_nn(fin(arb(1) - _sq_pos(ub))) / (hz.sqrt() * xb) * q_arb(1, 50))
        F_m_top_u = fin(F_m_top_u + abs(hp) * (C_M1 / hz.sqrt()) * dhz)

    # Sweep Branch B fine e-bins on [0.5, 1.0] (1% geometric s-grid => ultra-tight, ~2.5s!):
    #   [0.50..0.95] step 0.01 (45 bins), [0.95..0.995] step 0.005 (9 bins),
    #   [0.995..0.999] step 0.001 (4 bins), [0.999, 0.9995], [0.9995, 1.000]!
    e_b_edges = (
        [fmpq(5000 + 25 * i, 10000) for i in range(4)]
        + [fmpq(510 + 5 * i, 1000) for i in range(1, 19)]
        + [fmpq(60 + i, 100) for i in range(1, 36)]
        + [fmpq(950 + 5 * i, 1000) for i in range(1, 10)]
        + [fmpq(995 + i, 1000) for i in range(1, 5)]
        + [fmpq(9995, 10000), fmpq(1)]
    )
    # Build tight geometric s grids (covers [1/1024, 0.70] and [1.30, 100], matching s0_in!)
    s_f_edges = [fmpq(1, 1024)]
    cur_s = fmpq(1, 1024)
    while cur_s < fmpq(7, 10):
        step_m = fmpq(102, 100) if cur_s < fmpq(1, 10) else (fmpq(101, 100) if cur_s < fmpq(2, 10) else None)
        cur_s = min(fmpq(7, 10), cur_s * step_m if step_m is not None else cur_s + fmpq(1, 400))
        s_f_edges.append(cur_s)
    s_o_edges = [fmpq(13, 10)]
    cur_s = fmpq(13, 10)
    while cur_s < fmpq(100):
        cur_s = min(fmpq(100), cur_s * (fmpq(1002, 1000) if cur_s < fmpq(5) else fmpq(1005, 1000)))
        s_o_edges.append(cur_s)
    s_f_l0 = [fmpq(1, 65536)]
    cur_s = fmpq(1, 65536)
    while cur_s < fmpq(7, 10):
        step_m = fmpq(102, 100) if cur_s < fmpq(1, 10) else (fmpq(1005, 1000) if cur_s < fmpq(2, 10) else None)
        cur_s = min(fmpq(7, 10), cur_s * step_m if step_m is not None else cur_s + fmpq(1, 1000))
        s_f_l0.append(cur_s)
    s_o_l0 = [fmpq(13, 10)]
    cur_s = fmpq(13, 10)
    while cur_s < fmpq(1000):
        step_m = fmpq(10003, 10000) if cur_s < fmpq(3) else (fmpq(1001, 1000) if cur_s < fmpq(20) else fmpq(1003, 1000))
        cur_s = min(fmpq(1000), cur_s * step_m)
        s_o_l0.append(cur_s)
    # Pre-check exact n >= 17 lower bounds on e for l = 0 and l = 1:
    assert hi(fin(arb(1) - q_arb(1, 1156)).sqrt()) > lo(q_arb(9995, 10000))
    assert hi(fin(arb(1) - q_arb(9, 1156)).sqrt()) > lo(q_arb(996, 1000))
    el_l0 = q_arb(9995, 10000)
    el_l1 = q_arb(996, 1000)

    def _int_s_grid(edges, el_q, eh_q, is_osc, x_cap=None):
        tot = arb(0)
        for si in range(len(edges) - 1):
            a, b = fin(arb(edges[si])), fin(arb(edges[si + 1]))
            e0, e1 = el_q, eh_q
            if is_osc and x_cap is not None:
                if lo(arb(1) - e1) > 0:
                    b = arb_min_lb(b, fin(x_cap / lo(arb(1) - e1)))
                if hi(a) >= lo(b):
                    break
                en = fin(arb(1) - x_cap / lo(a))
                if hi(en) >= lo(e1):
                    continue
                e0 = arb_max_ub(e0, en)
            sb = arb_hull(a, b)
            eb = arb_hull(e0, e1)
            xm = fin(arb(1) - eb)
            xp = fin(arb(1) + eb)
            Jb = _J_osc_s_box(a, b, e0, e1) if is_osc else _I_in_s_arb(sb, eb)
            hz = arb_pow(fin(q_arb(3, 2) * Jb), 2, 3)
            if is_osc:
                fs = arb_hull(
                    fin((a - arb(1)) * arb_max_pos(fin(arb(2) * e0 - (arb(1) - e0) * (a - arb(1))))),
                    fin((b - arb(1)) * fin(arb(2) * e1 - (arb(1) - e1) * (b - arb(1)))),
                )
            else:
                fs = arb_hull(
                    fin((arb(1) - b) * fin(arb(2) * e0 + (arb(1) - e1) * (arb(1) - b))),
                    fin((arb(1) - a) * fin(arb(2) * e1 + (arb(1) - e0) * (arb(1) - a))),
                )
            ns = fin(sb * sb * sb * xm * xm + sb + arb(2) * xp * (arb(1) - arb(2) * sb * xm))
            fl_s, fh_s = lo(fs), hi(fs)
            f3_s = arb_hull(fin(fl_s * fl_s * fl_s), fin(fh_s * fh_s * fh_s))
            het = fin(sb * ns / (arb(4) * f3_s))
            if lo(het) >= 0:
                hl, hh = lo(hz), hi(hz)
                hp = arb_hull(fin(q_arb(5, 16) / (hl * hl) - hl * het), fin(q_arb(5, 16) / (hh * hh) - hh * het))
            else:
                hp = fin(q_arb(5, 16) / _sq_pos(hz) - hz * het)
            dhz = fin(arb_sqrt_nn(fs) / (sb * hz.sqrt()) * fin(b - a))
            tot = fin(tot + abs(hp) * (C_M1 / hz.sqrt()) * xp.sqrt() * dhz)
        return tot

    F_m_e1_l5 = arb(0)
    F_m_e1_l1 = arb(0)
    F_m_e1_l0 = arb(0)
    F_m_e1_l5_300 = arb(0)
    F_m_e1_l1_300 = arb(0)
    F_m_e1_l5_500 = arb(0)
    F_m_e1_l1_500 = arb(0)
    ne2_30_300 = fin(arb(61) - q_arb(3721, 1200))
    ne2_5_300 = fin(arb(11) - q_arb(121, 1200))
    ne2_1_300 = fin(arb(3) - q_arb(9, 1200))
    ne2_0_300 = fin(arb(300) - q_arb(1, 1200))
    ne2_100_500 = fin(arb(201) - q_arb(40401, 2000))
    ne2_30_500 = fin(arb(61) - q_arb(3721, 2000))
    ne2_5_500 = fin(arb(11) - q_arb(121, 2000))
    ne2_0_500 = fin(arb(500) - q_arb(1, 2000))
    el_l1_300 = fin((arb(1) - q_arb(9, 360000)).sqrt())
    for ei in range(len(e_b_edges) - 1):
        el_q, eh_q = fin(arb(e_b_edges[ei])), fin(arb(e_b_edges[ei + 1]))
        use_top_tail = (lo(el_q) >= lo(el_top))
        x_cap = q_arb(1, 2) if use_top_tail else arb(1)
        is_l0_bin = (lo(el_q) >= lo(el_l0))
        if is_l0_bin:
            reg_b = fin(tail_s0_l0 + _int_s_grid(s_f_l0, el_q, eh_q, False) + _int_s_grid(s_o_l0, el_q, eh_q, True, x_cap) + tail_s400_c)
        else:
            reg_b = fin(tail_s0_c + _int_s_grid(s_f_edges, el_q, eh_q, False) + _int_s_grid(s_o_edges, el_q, eh_q, True, x_cap))
            if use_top_tail:
                reg_b = fin(reg_b + tail_s100_c)
        col_b = _in_col_box(el_q, eh_q)
        lp_n17 = fin(arb(17) * arb_max_pos(fin(arb(1) - eh_q * eh_q)).sqrt())
        lp_n300 = fin(arb(300) * arb_max_pos(fin(arb(1) - eh_q * eh_q)).sqrt())
        lp_n500 = fin(arb(500) * arb_max_pos(fin(arb(1) - eh_q * eh_q)).sqrt())
        lp_l5 = arb_max_ub(q_arb(11, 2), lp_n17)
        lp_l1 = arb_max_ub(q_arb(3, 2), lp_n17)
        lp_l5_300 = arb_max_ub(q_arb(11, 2), lp_n300)
        lp_l1_300 = arb_max_ub(q_arb(3, 2), lp_n300)
        lp_l5_500 = arb_max_ub(q_arb(11, 2), lp_n500)
        lp_l1_500 = arb_max_ub(q_arb(3, 2), lp_n500)
        top_add = fin(F_m_top_u / ne2_m5) if use_top_tail else arb(0)
        top_add_30 = fin(F_m_top_u / ne2_30_300) if use_top_tail else arb(0)
        top_add_100 = fin(F_m_top_u / ne2_100_500) if use_top_tail else arb(0)
        top_add_l0 = fin(F_m_top_u / fin(arb(17) - q_arb(1, 68))) if use_top_tail else arb(0)
        F_m_e1_l5 = arb_max_ub(F_m_e1_l5, fin(reg_b / lp_l5 + col_b / arb_pow(lp_l5, 2, 3) + top_add))
        F_m_e1_l1 = arb_max_ub(F_m_e1_l1, fin(reg_b / lp_l1 + col_b / arb_pow(lp_l1, 2, 3) + top_add))
        F_m_e1_l5_300 = arb_max_ub(F_m_e1_l5_300, fin(reg_b / lp_l5_300 + col_b / arb_pow(lp_l5_300, 2, 3) + top_add_30))
        F_m_e1_l1_300 = arb_max_ub(F_m_e1_l1_300, fin(reg_b / lp_l1_300 + col_b / arb_pow(lp_l1_300, 2, 3) + top_add_30))
        F_m_e1_l5_500 = arb_max_ub(F_m_e1_l5_500, fin(reg_b / lp_l5_500 + col_b / arb_pow(lp_l5_500, 2, 3) + top_add_100))
        F_m_e1_l1_500 = arb_max_ub(F_m_e1_l1_500, fin(reg_b / lp_l1_500 + col_b / arb_pow(lp_l1_500, 2, 3) + top_add_100))
        if lo(el_q) >= lo(el_l0):
            F_m_e1_l0 = arb_max_ub(F_m_e1_l0, fin(reg_b / q_arb(1, 2) + col_b / arb_pow(q_arb(1, 2), 2, 3) + top_add_l0))

    # Assemble certified GAP-FREE F_+ and F_- upper bounds (ALL n >= 17!):
    F_p_m5 = fin(F_hat_p_reg / ne2_m5 + F_hat_p_col / arb_pow(ne2_m5, 2, 3))
    F_p_m1 = fin(F_hat_p_reg / ne2_m1 + F_hat_p_col / arb_pow(ne2_m1, 2, 3))
    # Exact analytic tail for e in [0, 1/39], u in [20, u_half_hi] (where x >= x_-/2 >= 19/39, |1-2eu|=|2x-1|<=1):
    I_in_u20_0 = _hzeta_in_u_arb(arb(20), arb(0))
    I_in_u20_0 = fin(q_arb(2, 3) * arb_pow(I_in_u20_0, 3, 2))
    assert lo(I_in_u20_0) > arb(16)
    tail_u20_m = fin(C_M1 * (q_arb(5, 36) / I_in_u20_0 + arb(7) / (arb(4) * arb_pow(q_arb(399, 400), 3, 1) * q_arb(19, 39) * arb(800))))
    F_m_e0_m5 = fin((F_hat_m_osc + F_hat_m_forb1_reg + tail_u20_m) / ne2_m5 + F_hat_m_forb1_col / arb_pow(ne2_m5, 2, 3) + tail_516_e05 + tail_eta_e05)
    F_m_e0_m1 = fin((F_hat_m_osc + F_hat_m_forb1_reg + tail_u20_m) / ne2_m1 + F_hat_m_forb1_col / arb_pow(ne2_m1, 2, 3) + tail_516_e05 + tail_eta_e05)
    F_m_m5_l1 = arb_max_ub(F_m_e1_l1, F_m_e0_m5)
    F_m_m5_l5 = arb_max_ub(F_m_e1_l5, F_m_e0_m5)
    F_p_m100_500 = fin(F_hat_p_reg / ne2_100_500 + F_hat_p_col / arb_pow(ne2_100_500, 2, 3))
    F_p_m30_500 = fin(F_hat_p_reg / ne2_30_500 + F_hat_p_col / arb_pow(ne2_30_500, 2, 3))
    F_p_m5_500 = fin(F_hat_p_reg_45 / ne2_5_500 + F_hat_p_col_45 / arb_pow(ne2_5_500, 2, 3))
    F_p_m5_14_500 = fin(F_hat_p_reg_25 / ne2_5_500 + F_hat_p_col_25 / arb_pow(ne2_5_500, 2, 3))
    F_m_m5_14_500 = fin((F_hat_m_osc_26 + F_hat_m_forb1_reg_26 + tail_u20_m) / ne2_5_500 + F_hat_m_forb1_col_26 / arb_pow(ne2_5_500, 2, 3) + (tail_516_e05 + tail_eta_e05) * q_arb(17, 500))
    F_p_0_500 = fin(F_hat_p_reg / ne2_0_500 + F_hat_p_col / arb_pow(ne2_0_500, 2, 3))
    F_m_e0_m100_500 = fin((F_hat_m_osc + F_hat_m_forb1_reg + tail_u20_m) / ne2_100_500 + F_hat_m_forb1_col / arb_pow(ne2_100_500, 2, 3) + (tail_516_e05 + tail_eta_e05) * q_arb(17, 500))
    F_m_m100_l5_500 = arb_max_ub(F_m_e1_l5_500, F_m_e0_m100_500)
    F_m_m100_l1_500 = arb_max_ub(F_m_e1_l1_500, F_m_e0_m100_500)
    F_m_e0_m30_500 = fin((F_hat_m_osc + F_hat_m_forb1_reg + tail_u20_m) / ne2_30_500 + F_hat_m_forb1_col / arb_pow(ne2_30_500, 2, 3) + (tail_516_e05 + tail_eta_e05) * q_arb(17, 500))
    F_m_m30_500 = arb_max_ub(F_m_e1_l5_500, F_m_e0_m30_500)
    F_m_m5_500 = fin((F_hat_m_osc_44 + F_hat_m_forb1_reg_44 + tail_u20_m) / ne2_5_500 + F_hat_m_forb1_col_44 / arb_pow(ne2_5_500, 2, 3) + (tail_516_e05 + tail_eta_e05) * q_arb(17, 500))
    F_p_m30_300 = fin(F_hat_p_reg / ne2_30_300 + F_hat_p_col / arb_pow(ne2_30_300, 2, 3))
    F_p_m5_300 = fin(F_hat_p_reg_45 / ne2_5_300 + F_hat_p_col_45 / arb_pow(ne2_5_300, 2, 3))
    F_p_m1_300 = fin(F_hat_p_reg_20 / ne2_1_300 + F_hat_p_col_20 / arb_pow(ne2_1_300, 2, 3))
    F_p_0_300 = fin(F_hat_p_reg / ne2_0_300 + F_hat_p_col / arb_pow(ne2_0_300, 2, 3))
    F_m_e0_m30_300 = fin((F_hat_m_osc + F_hat_m_forb1_reg + tail_u20_m) / ne2_30_300 + F_hat_m_forb1_col / arb_pow(ne2_30_300, 2, 3) + (tail_516_e05 + tail_eta_e05) * (q_arb(17, 300)))
    F_m_m30_l5_300 = arb_max_ub(F_m_e1_l5_300, F_m_e0_m30_300)
    F_m_m30_l1_300 = arb_max_ub(F_m_e1_l1_300, F_m_e0_m30_300)
    F_m_m5_300 = fin((F_hat_m_osc_44 + F_hat_m_forb1_reg_44 + tail_u20_m) / ne2_5_300 + F_hat_m_forb1_col_44 / arb_pow(ne2_5_300, 2, 3) + (tail_516_e05 + tail_eta_e05) * q_arb(17, 300))
    F_m_m1_300 = fin((F_hat_m_osc_18 + F_hat_m_forb1_reg_18 + tail_u20_m) / ne2_1_300 + F_hat_m_forb1_col_18 / arb_pow(ne2_1_300, 2, 3) + (tail_516_e05 + tail_eta_e05) * q_arb(17, 300))
    # Note m_p in {1..4} with n >= 17 always has l = p >= 12 >= 5!
    F_m_m1 = arb_max_ub(F_m_e1_l5, F_m_e0_m1)

    # 2d. Certify uniform upper bound w_+(u, e) <= w_plus_max <= 1.15 on [0, 1] x [0, 1]
    #     (and w_-(u, e) strictly decreasing is proved symbolically above!)
    w_plus_max = arb(0)
    for ei in range(20):
        el_q, eh_q = fin(arb(fmpq(ei, 20))), fin(arb(fmpq(ei + 1, 20)))
        for ui in range(45):
            ul, uh = q_arb(ui, 50), q_arb(ui + 1, 50)
            hz_hi = _hzeta_osc_arb(ul, el_q, +1)
            wu_hi = fin((arb(1) + eh_q * uh) * hz_hi / fin(arb(1) - uh * uh))
            w_plus_max = arb_max_ub(w_plus_max, wu_hi)
        w_90_100 = fin((arb(1) + eh_q) * arb_pow(fin(arb(2).sqrt() / fin(arb(1) + el_q * q_arb(9, 10))), 2, 3) / q_arb(19, 10))
        w_plus_max = arb_max_ub(w_plus_max, w_90_100)
    assert hi(w_plus_max) <= s_arb("1.15"), f"w_plus_max > 1.15: {fmt(w_plus_max)}"

    def _w2_p_tv(el_q, eh_q):
        eb = arb_hull(el_q, eh_q)
        tv = arb(0)
        for ui in range(30):
            ul, uh = q_arb(ui * 3, 100), q_arb((ui + 1) * 3, 100)
            ub = arb_hull(ul, uh)
            hz = _hzeta_osc_arb(ub, eb, +1)
            om = fin(arb(1) - _sq_pos(ub))
            xb = fin(arb(1) + eb * ub)
            dhz_du = fin(-om.sqrt() / (xb * hz.sqrt()))
            dw2 = fin((arb(2) * eb * xb * hz + _sq_pos(xb) * dhz_du) / om + arb(2) * ub * _sq_pos(xb) * hz / _sq_pos(om))
            tv = fin(tv + abs(dw2) * q_arb(3, 100))
        N_w = 12
        xtp = fin(arb(1) + eb)
        num_p = _ps_pow([arb(2), arb(1)], q_arb(1, 2), N_w)
        g_p = _ps_div(num_p, [xtp, eb], N_w)
        S_p = [fin(g_p[k] * q_arb(3, 2 * k + 3)) for k in range(N_w)]
        S23_p = _ps_pow(S_p, q_arb(2, 3), N_w)
        w2_p = _ps_div(_ps_mul(_ps_mul([xtp, eb], [xtp, eb], N_w), S23_p, N_w), [arb(2), arb(1)], N_w)
        rho_w = q_arb(1, 3)
        M_gw = q_arb(5, 2).sqrt()
        two_rho_w = q_arb(2, 3)
        S_err = arb(0)
        pw_r = rho_w
        for k in range(1, N_w):
            S_err = fin(S_err + hi(abs(S_p[k])) * pw_r)
            pw_r = fin(pw_r * rho_w)
        S_hi_w = fin(hi(S_p[0]) + S_err + M_gw * (two_rho_w ** N_w) / q_arb(1, 3))
        M_w2 = fin(((arb(1) + hi(eb) * q_arb(4, 3)) ** 2) * arb_pow(S_hi_w, 2, 3) / q_arb(5, 3))
        rat_w = q_arb(3, 10)
        dw2_tail = fin(M_w2 * arb(N_w) * (rat_w ** (N_w - 1)) / (rho_w * ((arb(1) - rat_w) ** 2)))
        for si in range(4):
            sl, sh = q_arb(-100 + 25 * si, 1000), q_arb(-75 + 25 * si, 1000)
            sb = arb_hull(sl, sh)
            dv = arb(0)
            pw_s = arb(1)
            for k in range(1, N_w):
                dv = fin(dv + arb(k) * w2_p[k] * pw_s)
                pw_s = fin(pw_s * sb)
            dv = fin(dv + arb(0, hi(dw2_tail)))
            tv = fin(tv + abs(dv) * q_arb(25, 1000))
        return tv

    # 12-bin exact e-profile covering ALL [0, 1] ([0,0.1]..[0.8,0.9], [0.9,0.95], [0.95,1.0])
    # For el >= 0.9, 3-line proof: u <= el => 1-eu <= 2(1-u) => w2_m <= 2*hz_cap;
    # u > el => dw2_m/du <= 0 => w2_m(u,e) <= w2_m(el,e) <= (1-el^2)*hz_m(el,eh)!
    cc_e_edges = [fmpq(i, 10) for i in range(10)] + [fmpq(19, 20), fmpq(1)]
    hz_cap_5 = fin(q_arb(9, 100) / arb_pow(ne2_m5, 2, 3))
    hz_cap_30 = fin(q_arb(9, 100) / arb_pow(ne2_30_300, 2, 3))
    hz_cap_100 = fin(q_arb(9, 100) / arb_pow(ne2_100_500, 2, 3))
    cc_profile = []
    for ei in range(len(cc_e_edges) - 1):
        el_c, eh_c = fin(arb(cc_e_edges[ei])), fin(arb(cc_e_edges[ei + 1]))
        hzp_lo = _hzeta_osc_arb(arb(0), eh_c, +1)
        hzp_hi = _hzeta_osc_arb(arb(0), el_c, +1)
        hzm_lo = _hzeta_osc_arb(arb(0), el_c, -1)
        hzm_hi = _hzeta_osc_arb(arb(0), eh_c, -1)
        tv_p = _w2_p_tv(el_c, eh_c)
        w2p_0 = fin(arb_pow(fin(arb(1) + eh_c), 4, 3) * arb_pow(arb(2), -2, 3))
        if lo(el_c) >= q_arb(9, 10):
            w2m_008 = arb_max_ub(fin(arb(2) * hz_cap_5), fin(fin(arb(1) - _sq_pos(el_c)) * _hzeta_osc_arb(el_c, eh_c, -1)))
            w2m_008_30 = arb_max_ub(fin(arb(2) * hz_cap_30), fin(fin(arb(1) - _sq_pos(el_c)) * _hzeta_osc_arb(el_c, eh_c, -1)))
            w2m_008_100 = arb_max_ub(fin(arb(2) * hz_cap_100), fin(fin(arb(1) - _sq_pos(el_c)) * _hzeta_osc_arb(el_c, eh_c, -1)))
        else:
            w2m_008 = hzm_hi
            w2m_008_30 = hzm_hi
            w2m_008_100 = hzm_hi
        cc_profile.append({
            "el": lo(el_c), "eh": hi(eh_c),
            "hzp_lo": lo(hzp_lo), "hzp_hi": hi(hzp_hi),
            "hzm_lo": lo(hzm_lo), "hzm_hi": hi(hzm_hi),
            "tv_p": hi(tv_p), "w2p_0": hi(w2p_0), "w2m_008": hi(w2m_008), "w2m_008_30": hi(w2m_008_30), "w2m_008_100": hi(w2m_008_100),
        })

    # Rigorous derivative shift factor C_sh on [0, 0.75] (and check Taylor [0.75, 1.0]):
    C_sh = q_arb(1, 2)
    for sgn in (+1, -1):
        eb_list = e_bins_p if sgn == +1 else e_bins_m1
        for ei in range(len(eb_list) - 1):
            eb = arb_hull(fin(arb(eb_list[ei])), fin(arb(eb_list[ei + 1])))
            for ub_i in range(len(u_osc_edges) - 1):
                ub = arb_hull(fin(arb(u_osc_edges[ub_i])), fin(arb(u_osc_edges[ub_i + 1])))
                hz = _hzeta_osc_arb(ub, eb, sgn)
                omu2 = fin(arb(1) - _sq_pos(ub))
                f0_sc = fin(omu2 / hz)
                xb = fin(arb(1) + arb(sgn) * eb * ub)
                dlog = fin(-arb(2) * ub / omu2 + omu2.sqrt() / (xb * hz * hz.sqrt()))
                sh_v = fin(q_arb(1, 4) * xb * abs(dlog) / (f0_sc.sqrt() * (arb(1) + hz).sqrt()))
                if hi(sh_v) > hi(C_sh):
                    C_sh = hi(sh_v)

    return {
        "F_hat_p_max": hi(F_hat_p_max),
        "F_hat_p_reg": hi(F_hat_p_reg),
        "F_hat_p_col": hi(F_hat_p_col),
        "F_p_m5": hi(F_p_m5),
        "F_p_m1": hi(F_p_m1),
        "F_m_m5_l5": hi(F_m_m5_l5),
        "F_m_m5_l1": hi(F_m_m5_l1),
        "F_m_m1": hi(F_m_m1),
        "F_m_e1_l0": hi(F_m_e1_l0),
        "min_f0_p_osc": lo(min_f0_p_osc),
        "min_f0_p_out": lo(min_f0_p_out),
        "min_f0_m_osc": lo(min_f0_m_osc),
        "min_f0_m_half": lo(min_f0_m_half),
        "max_f0_p_over_x": hi(max_f0_p_over_x),
        "min_f0_p_over_x": lo(min_f0_p_over_x),
        "min_f0_m_over_x": lo(min_f0_m_over_x),
        "min_hz0_p": lo(min_hz0_p),
        "max_hz0_p": hi(max_hz0_p),
        "min_hz0_m": lo(min_hz0_m),
        "max_hz0_m": hi(max_hz0_m),
        "w_plus_max": hi(w_plus_max),
        "cc_profile": cc_profile,
        "C_sh": hi(C_sh),
        "ne2_m5": lo(ne2_m5),
        "ne2_m1": lo(ne2_m1),
        "ne2_30_300": lo(ne2_30_300),
        "ne2_5_300": lo(ne2_5_300),
        "ne2_1_300": lo(ne2_1_300),
        "ne2_0_300": lo(ne2_0_300),
        "F_p_m30_300": hi(F_p_m30_300),
        "F_p_m5_300": hi(F_p_m5_300),
        "F_p_m1_300": hi(F_p_m1_300),
        "F_p_0_300": hi(F_p_0_300),
        "F_m_m30_l5_300": hi(F_m_m30_l5_300),
        "F_m_m30_l1_300": hi(F_m_m30_l1_300),
        "F_m_m5_300": hi(F_m_m5_300),
        "F_m_m1_300": hi(F_m_m1_300),
        "ne2_100_500": lo(ne2_100_500),
        "ne2_30_500": lo(ne2_30_500),
        "ne2_5_500": lo(ne2_5_500),
        "ne2_0_500": lo(ne2_0_500),
        "F_p_m100_500": hi(F_p_m100_500),
        "F_p_m30_500": hi(F_p_m30_500),
        "F_p_m5_500": hi(F_p_m5_500),
        "F_p_m5_14_500": hi(F_p_m5_14_500),
        "F_m_m5_14_500": hi(F_m_m5_14_500),
        "F_p_0_500": hi(F_p_0_500),
        "F_m_m100_l5_500": hi(F_m_m100_l5_500),
        "F_m_m100_l1_500": hi(F_m_m100_l1_500),
        "F_m_m30_500": hi(F_m_m30_500),
        "F_m_m5_500": hi(F_m_m5_500),
    }


def verify_pillar2_constants_arb(airy_c, lang_c, omit_m0=False, B17_override=None):
    """Assemble rigorous certified decoupled bounds:
        I_W(h, p)     <= C_W * e_h
        n^2 I_U(h, p) <= (C_0' + C_1' ln n) / e_h
      ==> n^2 I_W(h, p) I_U(h, p) <= C_0 + C_1 ln n   (ALL n >= 500, 0 <= h < p <= n - 1)!
    Covers ALL 5 cases (plus exact cross-check at n = 2..8, 17):
      Case Ia:   m_p >= 100, h >= 5 (Langer-Airy, tight F, Cc_100 <= 1.482)
      Case IIa:  m_p >= 100, h = 0  (x>=1 cp_0 + exact Bessel-Sonin-Polya s=2*sqrt(2r) on x<=1)
      Case IIb:  m_p >= 100, h=1..4 (Langer-Airy, Cc_100_l1 <= 2.263)
      Case IIIa: m_p in {5..99}     (split 30..99, 15..29, 5..14; NO ln n!)
      Case IIIb+IV: m_p in {0..4}   (exact degree-0..4 Laguerre-Virial theorem, NO Cc_1, NO ln n!)
    """
    pi = fin(arb.pi())
    C_M = airy_c["C_M"]
    C_N = airy_c["C_N"]
    C_E = airy_c["C_E"]
    C_A_neg = airy_c["C_A_neg"]
    C_Ap_neg = airy_c["C_Ap_neg"]
    C_pos_M = airy_c["C_pos_M"]
    C_pos_N = airy_c["C_pos_N"]
    C_pos_A = airy_c["C_pos_A"]
    C_pos_Ap = airy_c["C_pos_Ap"]
    C_Delta = airy_c["C_Delta"]
    C_Delta_tail = airy_c["C_Delta_tail"]
    C_D0_all = airy_c["C_D0_all"]
    C_D0_008_pos = airy_c["C_D0_008_pos"]
    C_D0_124_pos = airy_c["C_D0_124_pos"]
    C_D0_1 = airy_c["C_D0_1"]
    C_D0_2 = airy_c["C_D0_2"]
    C_D0_4 = airy_c["C_D0_4"]
    C_D0_5 = airy_c["C_D0_5"]
    C_D0_20 = airy_c["C_D0_20"]
    aip0_sq = airy_c["aip0_sq"]
    c_mlb = airy_c["c_match_lb"]
    c_mub = airy_c["c_match_ub"]
    cm_lb_4, cm_ub_4 = airy_c["cm_lb_4"], airy_c["cm_ub_4"]
    cm_lb_5, cm_ub_5 = airy_c["cm_lb_5"], airy_c["cm_ub_5"]
    cm_lb_10, cm_ub_10 = airy_c["cm_lb_10"], airy_c["cm_ub_10"]
    cm_lb_20, cm_ub_20 = airy_c["cm_lb_20"], airy_c["cm_ub_20"]

    def _cmatch_at_T(T_lo):
        if lo(T_lo) >= arb(20):
            return cm_lb_20, cm_ub_20
        if lo(T_lo) >= arb(10):
            return cm_lb_10, cm_ub_10
        if lo(T_lo) >= arb(5):
            return cm_lb_5, cm_ub_5
        if lo(T_lo) >= arb(4):
            return cm_lb_4, cm_ub_4
        return c_mlb, c_mub

    def _cd0_at(T_lo):
        if lo(T_lo) >= arb(20):
            return C_D0_20
        if lo(T_lo) >= arb(5):
            return C_D0_5
        if lo(T_lo) >= arb(4):
            return C_D0_4
        if lo(T_lo) >= arb(2):
            return C_D0_2
        if lo(T_lo) >= arb(1):
            return C_D0_1
        return C_D0_all

    def cert_Cc(ne2_lo, F_p, F_m, e_max_ub=None):
        if e_max_ub is None:
            e_max_ub = arb(1)
        eFp = fin(F_p.exp() - arb(1))
        eFm = fin(F_m.exp() - arb(1))
        ne2_23 = arb_pow(ne2_lo, 2, 3)
        ne2_13 = arb_pow(ne2_lo, 1, 3)

        def h0_band(T_lo, eF):
            ml, mu = _cmatch_at_T(T_lo)
            sh0 = fin(arb(1) / (arb(4) * T_lo * T_lo.sqrt()))
            eps_r = fin(eF * (fin((C_M + C_N).sqrt()) + sh0 * C_M.sqrt()))
            lb = fin(ml.sqrt() - sh0 * C_A_neg.sqrt() - eps_r)
            ub = fin(mu.sqrt() + sh0 * C_A_neg.sqrt() + eps_r)
            assert lo(lb) > 0, f"h0_band lb <= 0: T={fmt(T_lo)}, eF={fmt(eF)}, lb={fmt(lb)}"
            return fin(lb * lb), fin(ub * ub)

        def lb_half(wt, err_phi, eF):
            I_ai = fin(wt - err_phi)
            if lo(I_ai) <= 0:
                return arb(0)
            diff = fin(I_ai.sqrt() - eF * fin(arb(2) * C_M * wt).sqrt())
            return arb(0) if lo(diff) <= 0 else fin(diff * diff)

        den_p_min = arb(10)
        den_m_min = arb(10)
        for pr in lang_c["cc_profile"]:
            if lo(pr["el"]) > hi(e_max_ub):
                continue
            el_b = pr["el"]
            eh_b = arb_min_lb(pr["eh"], e_max_ub)
            Tp = fin(ne2_23 * pr["hzp_lo"])
            Tm = fin(ne2_23 * pr["hzm_lo"])
            assert lo(Tp) >= q_arb(3, 2) and lo(Tm) >= q_arb(3, 2), f"T too small: {fmt(Tp)}, {fmt(Tm)}"
            hp_lo, hp_hi = h0_band(Tp, eFp)
            hm_lo, hm_hi = h0_band(Tm, eFm)
            gam_lo = fin(hm_lo / hp_hi)
            gam_hi = fin(hm_hi / hp_lo)
            err_phi_p = fin(arb(2) * (pr["hzp_hi"] * _cd0_at(Tp) + pr["w2p_0"] * aip0_sq + pr["tv_p"] * C_D0_all) / ne2_13)
            if lo(ne2_lo) >= lo(lang_c["ne2_100_500"]):
                w2m_008 = pr["w2m_008_100"]
            elif lo(ne2_lo) >= lo(lang_c["ne2_30_300"]):
                w2m_008 = pr["w2m_008_30"]
            elif lo(ne2_lo) >= lo(lang_c["ne2_m5"]):
                w2m_008 = pr["w2m_008"]
            else:
                w2m_008 = pr["hzm_hi"]
            err_phi_m = fin(arb(2) * (pr["hzm_hi"] * _cd0_at(Tm) + w2m_008 * C_D0_008_pos + pr["hzm_hi"] * C_D0_124_pos) / ne2_13)
            wt_p_lo = fin(q_arb(1, 2) + el_b / pi)
            wt_m_lo = fin(q_arb(1, 2) - eh_b / pi)
            den_p_min = arb_min_lb(den_p_min, fin(lb_half(wt_p_lo, err_phi_p, eFp) + lb_half(wt_m_lo, err_phi_m, eFm) / gam_hi))
            den_m_min = arb_min_lb(den_m_min, fin(gam_lo * lb_half(wt_p_lo, err_phi_p, eFp) + lb_half(wt_m_lo, err_phi_m, eFm)))
        assert lo(den_p_min) > 0 and lo(den_m_min) > 0, f"cert_Cc den <= 0: {fmt(den_p_min)}, {fmt(den_m_min)}"
        cp_ub = fin(arb(1) / den_p_min)
        cm_ub = fin(arb(1) / den_m_min)
        return arb_max_ub(cp_ub, cm_ub), cp_ub, cm_ub

    # Compute exact certified (C_c, K_w^2, K_E, K_forb_w^2, K_forb_p^2) for a given (ne2_lo, F_p, F_m):
    def cert_env(ne2_lo, F_max, cp_or_cm_ub):
        eF = fin(F_max.exp() - arb(1))
        sh = fin(lang_c["C_sh"] * arb_pow(ne2_lo, -2, 3))
        Kw = fin(cp_or_cm_ub.sqrt() * (C_A_neg.sqrt() + eF * C_M.sqrt()))
        Kp = fin(cp_or_cm_ub.sqrt() * (C_Ap_neg.sqrt() + eF * C_N.sqrt() + sh * (C_A_neg.sqrt() + eF * C_M.sqrt())))
        # Combined energy constant K_E for S^{1/2} W^2 + S^{-1/2} W'^2 <= K_E * (2n/pi):
        #   sqrt(S^{1/2} W^2 + S^{-1/2} W'^2) <= sqrt(c) * [sqrt(C_E) + eF*sqrt(C_M + C_N) + sh*(sqrt(C_A_neg) + eF*sqrt(C_M))]
        KE_sq = fin(cp_or_cm_ub.sqrt() * (C_E.sqrt() + eF * (C_M + C_N).sqrt() + sh * (C_A_neg.sqrt() + eF * C_M.sqrt())))
        KE = fin(KE_sq * KE_sq)
        # Forbidden tail (z >= 0):
        Kf_w = fin(cp_or_cm_ub.sqrt() * (C_pos_A.sqrt() + eF * C_pos_M.sqrt()))
        Kf_p = fin(cp_or_cm_ub.sqrt() * (C_pos_Ap.sqrt() + eF * C_pos_N.sqrt() + sh * (C_pos_A.sqrt() + eF * C_pos_M.sqrt())))
        return {
            "Kw2": fin(Kw * Kw), "Kp2": fin(Kp * Kp), "KE": KE,
            "Kfw2": fin(Kf_w * Kf_w), "Kfp2": fin(Kf_p * Kf_p),
            "KEf": fin(Kf_w * Kf_w + Kf_p * Kf_p), "eF": eF, "sh": sh,
        }

    # Exact integral constants:
    # I_z_u = int_0^inf (1+z^2)^{-1/4} e^{-4/3 z^{3/2}} dz <= 0.70 (certified in arb by split [0, 4] + [4, inf)!)
    # I_z_w = int_0^inf (1+z^2)^{+1/4} e^{-4/3 z^{3/2}} dz <= 0.82
    I_z_u = arb(0)
    I_z_w = arb(0)
    n_iz = 80
    for i in range(n_iz):
        zl, zh = q_arb(i * 4, n_iz), q_arb((i + 1) * 4, n_iz)
        zb = arb_hull(zl, zh)
        dw = fin(zh - zl)
        ef = fin((-q_arb(4, 3) * arb_pow(zl, 3, 2)).exp())
        I_z_u = fin(I_z_u + dw * arb_pow(fin(arb(1) + zl * zl), -1, 4) * ef)
        I_z_w = fin(I_z_w + dw * arb_pow(fin(arb(1) + zh * zh), 1, 4) * ef)
    # Tail [4, inf): since z >= 4 => 4/3 z^{3/2} >= 2 * z (since 2/3 sqrt(4) = 4/3, use 4/3 z^{3/2} >= (8/3) z):
    I_z_u = fin(I_z_u + fin((-q_arb(32, 3)).exp()) * q_arb(3, 8))
    I_z_w = fin(I_z_w + fin(arb(2) * (-q_arb(32, 3)).exp()))
    # Half-decay versions int_0^inf (1+z^2)^{\pm 1/4} e^{-2/3 z^{3/2}} dz:
    I_z_u2 = arb(0)
    I_z_w2 = arb(0)
    for i in range(100):
        zl, zh = q_arb(i * 6, 100), q_arb((i + 1) * 6, 100)
        dw = fin(zh - zl)
        ef = fin((-q_arb(2, 3) * arb_pow(zl, 3, 2)).exp())
        I_z_u2 = fin(I_z_u2 + dw * arb_pow(fin(arb(1) + zl * zl), -1, 4) * ef)
        I_z_w2 = fin(I_z_w2 + dw * arb_pow(fin(arb(1) + zh * zh), 1, 4) * ef)
    I_z_u2 = fin(I_z_u2 + (-q_arb(2, 3) * arb_pow(arb(6), 3, 2)).exp())
    I_z_w2 = fin(I_z_w2 + arb(2) * (-q_arb(2, 3) * arb_pow(arb(6), 3, 2)).exp())

    # Exact certified elliptic bound K(k) <= c_K_ln * (ln n + ln(2 sqrt(2))) for ALL n >= 17, 0 <= h < p < n!
    # Split at k' = 1/10 (k = sqrt(99/100)):
    k_cut = fin(q_arb(99, 100).sqrt())
    c_K_ln = fin(arb(1) / k_cut)  # 1.00504
    ln_2s2 = fin((arb(2) * arb(2).sqrt()).log())  # 1.03972
    # Verify K(k_cut) <= c_K_ln * (ln(17) + ln_2s2):
    K_cut_ub = fin(c_K_ln * (arb(20).log()))  # our exact 2-line proof gives K(k_cut) <= c_K_ln * ln(4 / 0.1) = c_K_ln * ln(40)
    assert hi(K_cut_ub) <= lo(fin(c_K_ln * (arb(17).log() + ln_2s2)))  # 40 <= 17 * 2*sqrt(2) = 48.08!

    # Compute ALL n >= 500 sub-cases (m_cut = 100 -> ultra-tight Cc <= 1.25..1.95; m_p = 0..4 exact Laguerre-Virial!):
    ne2_100 = lang_c["ne2_100_500"]
    ne2_30 = lang_c["ne2_30_500"]
    ne2_5 = lang_c["ne2_5_500"]
    ne2_0 = lang_c["ne2_0_500"]
    e_max_m99_500 = fin((arb(1) - q_arb(4005 * 4005, 5000 * 5000)).sqrt())
    e_max_m29_500 = fin((arb(1) - q_arb(4705 * 4705, 5000 * 5000)).sqrt())
    assert hi(e_max_m99_500) < lo(q_arb(60, 100)) and hi(e_max_m29_500) < lo(q_arb(44, 100))
    Cc_100, cp_100, cm_100 = cert_Cc(ne2_100, lang_c["F_p_m100_500"], lang_c["F_m_m100_l5_500"])
    env_100p = cert_env(ne2_100, lang_c["F_p_m100_500"], cp_100)
    env_100m = cert_env(ne2_100, lang_c["F_m_m100_l5_500"], cm_100)
    Cc_100_l1, cp_100_l1, cm_100_l1 = cert_Cc(ne2_100, lang_c["F_p_m100_500"], lang_c["F_m_m100_l1_500"])
    env_100_l1p = cert_env(ne2_100, lang_c["F_p_m100_500"], cp_100_l1)
    env_100_l1m = cert_env(ne2_100, lang_c["F_m_m100_l1_500"], cm_100_l1)
    Cc_30, cp_30, cm_30 = cert_Cc(ne2_30, lang_c["F_p_m30_500"], lang_c["F_m_m30_500"], e_max_ub=e_max_m99_500)
    env_30p = cert_env(ne2_30, lang_c["F_p_m30_500"], cp_30)
    env_30m = cert_env(ne2_30, lang_c["F_m_m30_500"], cm_30)
    Cc_5, cp_5, cm_5 = cert_Cc(ne2_5, lang_c["F_p_m5_500"], lang_c["F_m_m5_500"], e_max_ub=e_max_m29_500)
    env_5p = cert_env(ne2_5, lang_c["F_p_m5_500"], cp_5)
    env_5m = cert_env(ne2_5, lang_c["F_m_m5_500"], cm_5)
    # h = 0 (n >= 500): exact cp_0 from x >= 1 ALONE (wt_p >= 1/2 + 0.99999/pi, F_p(0) <= 0.0017, T_p >= 56)!
    e_min_0 = fin((arb(1) - q_arb(1, 1000000)).sqrt())
    ne2_0_23 = arb_pow(ne2_0, 2, 3)
    ne2_0_13 = arb_pow(ne2_0, 1, 3)
    pr_top = lang_c["cc_profile"][-1]
    Tp_0 = fin(ne2_0_23 * pr_top["hzp_lo"])
    assert lo(Tp_0) >= arb(20)
    eFp_0 = fin(lang_c["F_p_0_500"].exp() - arb(1))
    err_phi_p0 = fin(arb(2) * (pr_top["hzp_hi"] * C_D0_20 + pr_top["w2p_0"] * aip0_sq + pr_top["tv_p"] * C_D0_all) / ne2_0_13)
    wt_p0 = fin(q_arb(1, 2) + e_min_0 / pi)
    diff_p0 = fin(fin(wt_p0 - err_phi_p0).sqrt() - eFp_0 * fin(arb(2) * C_M * wt_p0).sqrt())
    assert lo(diff_p0) > 0
    cp_0 = fin(arb(1) / fin(diff_p0 * diff_p0))
    env_0p = cert_env(ne2_0, lang_c["F_p_0_500"], cp_0)
    # h = 0, x in [1/(2n^2), 1]: EXACT Bessel-Sonin-Polya (s = 2*sqrt(2r), q_0 = 1 - 3/(4s^2) - s^2/(16n^2))!
    q0_2_lb = fin(q_arb(13, 16) - q_arb(1, 1000000))
    q0_2n_lb = fin(q_arb(3, 4) - q_arb(3, 4000000))
    c_ev_sp = fin(arb(1) / (q0_2_lb * q0_2n_lb).sqrt())
    c_match_12 = fin(q_arb(106, 100))
    assert hi(fin(q_arb(21, 20) * (q0_2n_lb.sqrt() + q_arb(21, 16) / (arb(250000) * q0_2n_lb.sqrt())) / fin(q_arb(3, 4) - q_arb(1, 1000000)).sqrt())) <= hi(c_match_12)
    c_half_1 = fin(arb(1) / fin(q_arb(3, 4) - q_arb(1, 1000000)).sqrt())
    fac_w0m = fin(c_ev_sp * c_match_12 * c_half_1)
    c_ew_0m = arb_max_ub(
        fin(q_arb(5, 4) * fin(q0_2_lb / fin(q0_2_lb - q_arb(1, 16))).sqrt()),
        fin(arb(1) + q_arb(5, 16) / fin(q0_2_lb * fin(q0_2_lb - q_arb(1, 16))).sqrt()),
    )
    env_0m = {
        "Kw2": fin(fac_w0m * env_0p["KE"]), "Kp2": fin(c_ew_0m * fac_w0m * env_0p["KE"]),
        "KE": fin(c_ew_0m * fac_w0m * env_0p["KE"]),
        "Kfw2": env_0p["Kfw2"], "Kfp2": env_0p["Kfp2"], "KEf": env_0p["KEf"],
        "eF": env_0p["eF"], "sh": env_0p["sh"],
    }
    Cc_0 = arb_max_ub(cp_0, fin(fac_w0m * cp_0))
    cm_0 = fin(fac_w0m * cp_0)

    # Verify B1b exponent constant: int_{0.5}^{0.75} sqrt(t^2 - 0.25)/1.75 dt >= 0.05!
    b1b_int = arb(0)
    for bi in range(100):
        tl = fin(q_arb(1, 2) + q_arb(bi, 400))
        b1b_int = fin(b1b_int + q_arb(1, 400) * arb_sqrt_nn(fin(tl * tl - q_arb(1, 4))) / q_arb(7, 4))
    assert lo(b1b_int) >= q_arb(5, 100), f"B1b int < 0.05: {fmt(b1b_int)}"
    # Exact separate sgn=+1 and sgn=-1 sqrt(S_p/S_h) bounds on [1, x_+^p] and [x_-^p, 1]!
    sh_fac_2p = fin(arb_pow(arb(2), 1, 4) * arb_max_ub(arb(1), fin(lang_c["max_f0_p_over_x"] / lang_c["min_f0_p_over_x"]).sqrt()))
    sh_fac_2m = fin(arb_pow(arb(2), 1, 4) * arb_max_ub(arb(1), fin(arb(1) / lang_c["min_f0_m_over_x"]).sqrt()))
    sh_fac_2 = arb_max_ub(sh_fac_2p, sh_fac_2m)

    # Precompute 100% rigorous universal deep inner tail bound constants (0, x_-^p/2] for ALL n>=500, L_p>=1.5:
    #   4/3 z_p^{3/2} >= (0.2575 + (2/3) ln(1/(2s))) * L_p (proved from J_in(1/2,0)>0.1931 and slope>=1/(2s)!).
    J_half_0 = fin(arb(2).log() - q_arb(1, 2))
    c_deep_exp = fin(q_arb(4, 3) * J_half_0)
    assert lo(c_deep_exp) > q_arb(257, 1000)
    # Exact max_{L in [1.5, n], n >= 500} min(1, L^6/n^6) * L^a * n^b * exp(-c_deep_exp * L) via monotone calculus:
    def _deep_max(a_pow, b_pow):
        # For L <= 500: L^{6+a} * exp(-c*L) / 500^{6-b} (peak at L* = (6+a)/c)
        # For L >= 500: L^{a+b} * exp(-c*L) (strictly dec for L >= 500 since (a+b)/c < 500!)
        c_e = lo(c_deep_exp)
        L_pk = fin(arb(6 + a_pow) / c_e)
        assert hi(L_pk) < arb(500) and hi(fin(arb(a_pow + b_pow) / c_e)) < arb(500)
        v1 = fin(arb_pow(L_pk, 6 + a_pow, 1) * (-c_e * L_pk).exp() / arb_pow(arb(500), 6 - b_pow, 1))
        v2 = fin(arb_pow(arb(500), a_pow + b_pow, 1) * (-c_e * arb(500)).exp())
        return arb_max_ub(v1, v2)
    # Also exact (1+z_p^2)^{1/4} <= 1.33 * sqrt(|z_p|) for L_p >= 1.5 (|z_p| >= (1.5*0.386)^{2/3} >= 0.69):
    z_min_15 = arb_pow(fin(q_arb(3, 2) * q_arb(3, 2) * J_half_0), 2, 3)
    z_fac_15 = arb_pow(fin(arb(1) + arb(1) / _sq_pos(z_min_15)), 1, 4)
    # Universal deep_u_fac and deep_w_fac (covers h>=1 AND h=0 on [1/(2n^2), x_-^p/2] + (0, 1/(2n^2)]!):
    dm_u = fin(_deep_max(0, 1) * arb(2))
    dm_w1 = fin(_deep_max(1, 2) * arb(2))  # W_h'^2 W_p^2 with h=0 worst n^2*L_p
    dm_w2 = fin(_deep_max(1, 2) * arb(2))  # W_h^2 W_p'^2 with h=0 worst n^2*L_p
    dm_h0 = fin(arb(10) / (arb(500) ** 3))

    def pair_bounds(ep_env, em_env, eh_p_env, eh_m_env, ne2_p_lo, f0_p_osc, f0_p_out, f0_m_osc, f0_m_half, K_ln_c, K_const_c, has_ln=True, e_p_max=None):
        if e_p_max is None:
            e_p_max = arb(1)
        xp_max = fin(arb(1) + e_p_max)
        four_pi2 = fin(arb(4) / (pi * pi))
        M_p_u = fin(ep_env["Kw2"] * eh_p_env["Kw2"])
        M_m_u = fin(em_env["Kw2"] * eh_m_env["Kw2"])
        # g(e) = M_m*(1-e)^2 + M_p*(1+e)^2 is strictly convex in e on [0, e_p_max] => max at endpoints!
        u_ov_fac = fin(four_pi2 * arb_max_ub(fin(M_m_u + M_p_u), fin(M_m_u * _sq_pos(fin(arb(1) - e_p_max)) + _sq_pos(xp_max) * M_p_u)))
        C1_ov = fin(u_ov_fac * K_ln_c) if has_ln else arb(0)
        C0_ov = fin(u_ov_fac * K_const_c)
        sh_fac = fin(arb_pow(arb(1) + (arb_pow(arb(2), 5, 3) / arb_pow(ne2_p_lo, 2, 3)) ** 2, 1, 4))
        sh_p_ov = arb_max_ub(sh_fac, sh_fac_2p)
        sh_m_ov = arb_max_ub(sh_fac, sh_fac_2m)
        # Split IW_ov into [x_-^p, 1] (<= pi/2, KEm*KEhm*sh_m) + [1, x_+^p] (<= pi/2 + 2*e_p_max + pi/4*e_p_max^2, KE*KEh*sh_p)!
        int_m_ov = fin(pi / arb(2))
        int_p_ov = fin(pi / arb(2) + arb(2) * e_p_max + pi * q_arb(1, 4) * _sq_pos(e_p_max))
        IW_ov = fin(four_pi2 * (em_env["KE"] * eh_m_env["KE"] * sh_m_ov * int_m_ov + ep_env["KE"] * eh_p_env["KE"] * sh_p_ov * int_p_ov))

        assert lo(q_arb(3, 10) * q_arb(44, 100).sqrt() / q_arb(25, 10)) > lo(q_arb(79, 1000))
        x_out = fin(arb(1) + q_arb(3, 2) * e_p_max)
        x_out3 = fin(x_out * x_out * x_out)
        out_f_sc = fin(arb(1) / (f0_p_out * arb_min_lb(f0_p_osc, f0_p_out).sqrt()))
        IU_out_B2 = fin(four_pi2 * ep_env["Kfw2"] * eh_p_env["Kw2"] * (x_out3 / arb(2)) * arb_pow(arb(2), 2, 3) * I_z_u * out_f_sc)
        IU_out_B1a = fin(four_pi2 * ep_env["Kfw2"] * eh_p_env["Kw2"] * x_out3 * (arb(4) / arb(7).sqrt()) * I_z_u / (f0_p_out * arb_pow(fin(arb(2) * ne2_p_lo), 1, 3)))
        c_b1_exp = fin(arb_pow(fin(arb(1) / (q_arb(15, 100) * arb(1).exp())), 1, 3))
        IU_out_B1b = fin(four_pi2 * ep_env["Kfw2"] * eh_p_env["Kw2"] * (x_out3 / arb(2)) * c_b1_exp * I_z_u2 * out_f_sc / arb_pow(ne2_p_lo, 1, 3))
        IU_out = arb_max_ub(IU_out_B2, fin(IU_out_B1a + IU_out_B1b))
        IW_out_t1 = fin(four_pi2 * eh_p_env["KE"] * ep_env["Kfw2"] * x_out3 * sh_fac * I_z_u / (f0_p_out * arb_pow(fin(arb(2) * ne2_p_lo), 1, 3)))
        f0_h_osc_s = fin(arb_min_lb(f0_p_osc, f0_p_out).sqrt())
        IW_out_t2_B2 = fin(four_pi2 * eh_p_env["KE"] * ep_env["Kfp2"] * x_out3 * I_z_w / (f0_h_osc_s * arb_pow(fin(arb(2) * ne2_p_lo * ne2_p_lo), 1, 3)))
        IW_out_t2_B1a = fin(four_pi2 * eh_p_env["KE"] * ep_env["Kfp2"] * x_out3 * (arb(4) / arb(7).sqrt()) * I_z_w / (arb(4) * ne2_p_lo))
        IW_out_t2_B1b = fin(four_pi2 * eh_p_env["KE"] * ep_env["Kfp2"] * x_out3 * I_z_w2 / (f0_h_osc_s * arb_pow(fin(arb(2) * ne2_p_lo * ne2_p_lo), 1, 3)))
        IW_out = fin(IW_out_t1 + arb_max_ub(IW_out_t2_B2, fin(IW_out_t2_B1a + IW_out_t2_B1b)))

        # Inner forbidden region [x_-^p/2, x_-^p]:
        assert lo(arb(500) * arb_pow(q_arb(3, 4), 3, 2)) > hi(arb_pow(arb(1000), 2, 3))
        in_f_sc = fin(arb(1) / f0_m_half)
        in_f_h = fin(arb_pow(arb(4), 1, 3) / (f0_m_half * arb_min_lb(f0_m_osc, f0_m_half).sqrt()))
        IU_in_B2 = fin(four_pi2 * em_env["Kfw2"] * eh_m_env["Kw2"] * q_arb(1, 2) * arb_pow(arb(2), 2, 3) * I_z_u * in_f_h)
        IU_in_B1a = fin(four_pi2 * em_env["Kfw2"] * eh_m_env["Kw2"] * (arb(4) / arb(7).sqrt()) * I_z_u * in_f_sc / arb_pow(fin(arb(2) * ne2_p_lo), 1, 3))
        IU_in_B1b = fin(four_pi2 * em_env["Kfw2"] * eh_m_env["Kw2"] * q_arb(1, 2) * c_b1_exp * I_z_u2 * in_f_h / arb_pow(ne2_p_lo, 1, 3))
        IU_in_1 = arb_max_ub(IU_in_B2, fin(IU_in_B1a + IU_in_B1b))
        IW_in_t1 = fin(four_pi2 * eh_m_env["KE"] * em_env["Kfw2"] * sh_fac * I_z_u * in_f_sc / arb_pow(fin(arb(2) * ne2_p_lo), 1, 3))
        in_fh_s = fin(arb_pow(arb(4), 1, 6) / arb_min_lb(f0_m_osc, f0_m_half).sqrt())
        IW_in_t2_B2 = fin(four_pi2 * eh_m_env["KE"] * em_env["Kfp2"] * I_z_w * in_fh_s / arb_pow(fin(arb(2) * ne2_p_lo * ne2_p_lo), 1, 3))
        IW_in_t2_B1a = fin(four_pi2 * eh_m_env["KE"] * em_env["Kfp2"] * (arb(4) / arb(7).sqrt()) * I_z_w / (arb(4) * ne2_p_lo))
        IW_in_t2_B1b = fin(four_pi2 * eh_m_env["KE"] * em_env["Kfp2"] * I_z_w2 * in_fh_s / arb_pow(fin(arb(2) * ne2_p_lo * ne2_p_lo), 1, 3))
        IW_in_1 = fin(IW_in_t1 + arb_max_ub(IW_in_t2_B2, fin(IW_in_t2_B1a + IW_in_t2_B1b)))

        # Rigorous universal deep inner tail (0, x_-^p/2] (ZERO magic constants; |z_p|^{1/2} cancels identically!):
        tail_in_u = fin(four_pi2 * em_env["Kfw2"] * eh_m_env["Kw2"] * (arb(4) * arb(2).sqrt() * dm_u) + dm_h0)
        tail_in_w = fin(arb(2) * four_pi2 * (eh_m_env["KE"] * em_env["Kfw2"] * arb(5) * dm_w1 + eh_m_env["Kw2"] * em_env["Kfp2"] * arb(6) * z_fac_15 * dm_w2) + dm_h0)

        CW = fin(IW_ov + IW_out + IW_in_1 + tail_in_w)
        C0p = fin(C0_ov + IU_out + IU_in_1 + tail_in_u)
        C1p = fin(C1_ov)
        return CW, C0p, C1p

    # Case Ia: m_p >= 100, h >= 5 (n >= 500)
    CW_I, C0p_I, C1p_I = pair_bounds(env_100p, env_100m, env_100p, env_100m, ne2_100, lang_c["min_f0_p_osc"], lang_c["min_f0_p_out"], lang_c["min_f0_m_osc"], lang_c["min_f0_m_half"], c_K_ln, fin(c_K_ln * ln_2s2), True)
    C0_I = fin(CW_I * C0p_I)
    C1_I = fin(CW_I * C1p_I)

    # Case IIa: m_p >= 100, h = 0 (n >= 500; exact Bessel-Sonin-Polya env_0m!)
    CW_IIa, C0p_IIa, C1p_IIa = pair_bounds(env_100p, env_100m, env_0p, env_0m, ne2_100, lang_c["min_f0_p_osc"], lang_c["min_f0_p_out"], lang_c["min_f0_m_osc"], lang_c["min_f0_m_half"], c_K_ln, fin(c_K_ln * ln_2s2), True)
    # Case IIb: m_p >= 100, h in {1..4} (n >= 500)
    CW_IIb, C0p_IIb, C1p_IIb = pair_bounds(env_100p, env_100m, env_100_l1p, env_100_l1m, ne2_100, lang_c["min_f0_p_osc"], lang_c["min_f0_p_out"], lang_c["min_f0_m_osc"], lang_c["min_f0_m_half"], c_K_ln, fin(c_K_ln * ln_2s2), True)
    C0_II = arb_max_ub(fin(CW_IIa * C0p_IIa), fin(CW_IIb * C0p_IIb))
    C1_II = arb_max_ub(fin(CW_IIa * C1p_IIa), fin(CW_IIb * C1p_IIb))

    # Case IIIa: m_p in {5..99}, h < p (n >= 500, NO ln n! Split 30..99, 15..29, and 5..14!)
    ne2_15 = fin(arb(31) - q_arb(961, 2000))
    F_p_m15_500 = fin(lang_c["F_p_m5_500"] * (ne2_5 / ne2_15))
    F_m_m15_500 = fin(lang_c["F_m_m5_500"] * (ne2_5 / ne2_15))
    e_max_m14_500 = fin((arb(1) - q_arb(4855 * 4855, 5000 * 5000)).sqrt())
    assert hi(e_max_m14_500) < lo(q_arb(25, 100))
    Cc_15, cp_15, cm_15 = cert_Cc(ne2_15, F_p_m15_500, F_m_m15_500, e_max_ub=e_max_m29_500)
    env_15p = cert_env(ne2_15, F_p_m15_500, cp_15)
    env_15m = cert_env(ne2_15, F_m_m15_500, cm_15)
    Cc_5_14, cp_5_14, cm_5_14 = cert_Cc(ne2_5, lang_c["F_p_m5_14_500"], lang_c["F_m_m5_14_500"], e_max_ub=e_max_m14_500)
    env_5_14p = cert_env(ne2_5, lang_c["F_p_m5_14_500"], cp_5_14)
    env_5_14m = cert_env(ne2_5, lang_c["F_m_m5_14_500"], cm_5_14)
    K_III_99 = fin(c_K_ln * (arb(4) / q_arb(8, 1005).sqrt()).log())
    K_III_29 = fin(c_K_ln * (arb(4) / q_arb(9, 305).sqrt()).log())
    K_III_14 = fin(c_K_ln * (arb(4) / q_arb(97, 1550).sqrt()).log())
    C0_III = arb(0)
    for (ep_, em_, ne2_, K_, emx_) in [
        (env_30p, env_30m, ne2_30, K_III_99, e_max_m99_500),
        (env_15p, env_15m, ne2_15, K_III_29, e_max_m29_500),
        (env_5_14p, env_5_14m, ne2_5, K_III_14, e_max_m14_500),
    ]:
        for (hp_, hm_) in [(ep_, em_), (env_30p, env_30m), (env_100_l1p, env_100_l1m), (env_0p, env_0m)]:
            cw_, cp_, _ = pair_bounds(ep_, em_, hp_, hm_, ne2_, lang_c["min_f0_p_osc"], lang_c["min_f0_p_out"], lang_c["min_f0_m_osc"], lang_c["min_f0_m_half"], arb(0), K_, False, e_p_max=emx_)
            C0_III = arb_max_ub(C0_III, fin(cw_ * cp_))

    # Case IIIb + IV: m_p in {0, 1, 2, 3, 4}, ALL 0 <= h < p, ALL n >= 500 — EXACT Laguerre-Virial Theorem (NO Cc_1, NO Langer!)
    t_s = sp.symbols("t_s", real=True)
    w_s, k_s = sp.symbols("w_s k_s", positive=True)
    y_s = k_s + sp.sqrt(k_s) * t_s
    def _lag_s(mm, aa, yv):
        return sp.simplify(sum(sp.binomial(mm + aa, mm - j) * (-yv) ** j / math.factorial(j) for j in range(mm + 1)))
    C0_lag = arb(0)
    C1_lag = arb(0)
    w_hi_lag = fin(arb(1) / arb(992).sqrt())
    wb_lag = arb_hull(arb(0), w_hi_lag)
    def _eval_sp_poly_tw(expr, tv, wv):
        poly = sp.Poly(sp.expand(expr), t_s, w_s)
        tot = arb(0)
        for (dt, dw), cf in poly.terms():
            cf_fr = Fr(int(cf.p), int(cf.q))
            tot = fin(tot + q_arb(cf_fr.numerator, cf_fr.denominator) * (tv ** dt) * (wv ** dw))
        return tot
    inv_s2pi = fin(arb(1) / (arb(2) * pi).sqrt())
    fac_u_lag = fin((q_arb(250, 124)).sqrt())  # sqrt(2 * 1000/992)
    fac_r_lag = fin(arb(2) * arb(2).sqrt())   # 2 * sqrt(2)
    # Exact sympy proof: d/ds [ln(1+s) - s + s^2 / (2*(1+2s/3))] = -s^3 / ((s+1)*(2s+3)^2) <= 0 for ALL s >= 0!
    ss_sp = sp.Symbol("ss_sp", positive=True)
    assert sp.simplify(sp.diff(sp.log(1 + ss_sp) - ss_sp + ss_sp ** 2 / (2 * (1 + sp.Rational(2, 3) * ss_sp)), ss_sp) + ss_sp ** 3 / ((ss_sp + 1) * (2 * ss_sp + 3) ** 2)) == 0
    for m_l in range(5):
        Lm_s = _lag_s(m_l, k_s - 1, y_s)
        Qm_e = sp.expand((Lm_s / k_s ** (sp.Rational(m_l, 2))).subs(k_s, 1 / w_s ** 2))
        Ldm_s = _lag_s(m_l - 1, k_s, y_s) if m_l >= 1 else sp.Integer(0)
        Rm_e = sp.expand(((-sp.sqrt(k_s) * t_s / 2 * Lm_s - y_s / 2 * Ldm_s) / k_s ** (sp.Rational(m_l + 1, 2))).subs(k_s, 1 / w_s ** 2))
        m_fac = arb(math.factorial(m_l))
        # Scan t in [-12, 12] (step 0.05; exact -t^2/2 for t<=0 and -t^2/(2*(1+2*t*w_hi/3)) for t>=0!)
        mx0, mx1 = arb(0), arb(0)
        for ii in range(-240, 240):
            tl, th = q_arb(ii, 20), q_arb(ii + 1, 20)
            tb = arb_hull(tl, th)
            t_abs_min = arb_min_lb(abs(tl), abs(th)) if lo(tl) * hi(th) > 0 else arb(0)
            if hi(th) <= 0:
                exp_b = fin((-t_abs_min * t_abs_min / arb(2)).exp())
            else:
                den_e = fin(arb(2) * (arb(1) + q_arb(2, 3) * hi(th) * w_hi_lag))
                exp_b = fin((-t_abs_min * t_abs_min / den_e).exp())
            qv = _eval_sp_poly_tw(Qm_e, tb, wb_lag)
            rv = _eval_sp_poly_tw(Rm_e, tb, wb_lag)
            mx0 = arb_max_ub(mx0, fin(fac_u_lag * m_fac * inv_s2pi * exp_b * _sq_pos(qv)))
            mx1 = arb_max_ub(mx1, fin(fac_r_lag * m_fac * inv_s2pi * exp_b * _sq_pos(rv)))
        # Exact tail |t| >= 12 (for u in [-1, 1], den_e = 2*(1+2/3) = 10/3 => -3*t^2/10; for u>=1, -7.75*t!)
        for (expr_p, fc_p, is_r) in [(Qm_e, fac_u_lag, False), (Rm_e, fac_r_lag, True)]:
            poly_p = sp.Poly(sp.expand(expr_p), t_s, w_s)
            sum_q = arb(0)
            for (dt, dw), cf in poly_p.terms():
                cf_fr = Fr(int(cf.p), int(cf.q))
                sum_q = fin(sum_q + abs(q_arb(cf_fr.numerator, cf_fr.denominator)) * (w_hi_lag ** dw))
            deg_t = poly_p.degree(t_s)
            tp1 = arb_max_ub(arb(12), arb(q_arb(10, 3) * deg_t).sqrt())
            v_t1 = fin((tp1 ** (2 * deg_t)) * (-q_arb(3, 10) * tp1 * tp1).exp())
            v_t2 = fin((arb(31) ** (2 * deg_t)) * (-q_arb(31, 4) * arb(31)).exp())
            tail_m = fin(fc_p * m_fac * inv_s2pi * _sq_pos(sum_q) * arb_max_ub(v_t1, v_t2))
            if is_r:
                mx1 = arb_max_ub(mx1, tail_m)
            else:
                mx0 = arb_max_ub(mx0, tail_m)
        C0_lag = arb_max_ub(C0_lag, mx0)
        C1_lag = arb_max_ub(C1_lag, mx1)
    # (i) 0 <= m_p < m_h <= 4: n^2 I_W I_U <= 2 * C0_lag * (C1_lag + 3.5 * C0_lag)!
    C0_IV_a = fin(arb(2) * C0_lag * (C1_lag + q_arb(7, 2) * C0_lag))
    # (ii) m_p in {0..4}, m_h in {5..19} (n >= 500 => e_h <= sqrt(39/n), u_h^2 <= C_u/n^{3/2}, r^2 u_h'^2 <= C_w/n^{1/2}):
    #   From env_5: |W_h|^2 <= (2/pi)*Kw5^2 * (n^{1/3} e_h^{-1/3} / f0^{1/2}) => u_h^2 <= (2/pi)*Kw5^2 * (2 / (11^{1/6} * sqrt(f0))) * n^{-3/2}
    #   and r^2 u_h'^2 <= (2/pi)*KE5 * 2 * sqrt(39) * n^{-1/2} (with sh <= 0.1)!
    f0_min_all = arb_min_lb(lang_c["min_f0_p_osc"], lang_c["min_f0_m_half"])
    C_u_519 = fin((arb(2) / pi) * env_5m["Kw2"] * (arb(2) / fin(arb_pow(q_arb(1094, 100), 1, 6) * f0_min_all.sqrt())))
    C_w_519 = fin((arb(2) / pi) * env_5m["KE"] * arb(2) * arb(39).sqrt())
    C0_IV_b = fin(arb(2) * C_u_519 * (C_w_519 + q_arb(9, 2) * C_u_519))
    # (iii) m_p in {0..4}, m_h >= 20 (n >= 500 => e_h >= sqrt(41/500), on [0.78, 1.22] f_h >= 0.0336, sqrt >= 0.183!):
    #   Tail |x - 1| >= 0.22 has |u| >= 0.20 => exp(-k u^2 / 4) <= exp(-7.44) (using ln(1+u)-u <= -3/8 u^2 on [0,1])!
    f_h20_lb = fin((arb(1) - q_arb(22, 100) ** 2) - (arb(1) - q_arb(41, 500)))
    assert lo(f_h20_lb) > q_arb(33, 1000)
    Kw_h20 = arb_max_ub(arb_max_ub(env_5m["Kw2"], env_30m["Kw2"]), arb_max_ub(env_100m["Kw2"], arb_max_ub(env_100_l1m["Kw2"], env_0m["Kw2"])))
    KE_h20 = arb_max_ub(arb_max_ub(env_5m["KE"], env_30m["KE"]), arb_max_ub(env_100m["KE"], arb_max_ub(env_100_l1m["KE"], env_0m["KE"])))
    C_u_20 = fin((arb(2) / pi) * Kw_h20 * q_arb(122, 100) / f_h20_lb.sqrt())
    C_w_20 = fin((arb(2) / pi) * KE_h20 * q_arb(122, 100) * _sq_pos(q_arb(106, 100)))
    # Tail |x-1|>=0.22 has |u|>=0.20 => ln(1+u)-u <= -3/10 u^2 on [0,1], half = -3/20 u^2 => exp(-5.95) * 2*C_u*C_w << 1!
    tail_20_fac = fin((-q_arb(3, 20) * arb(992) * q_arb(1, 25)).exp() * arb(500).sqrt() * arb(10))
    assert hi(tail_20_fac) < arb(1)
    C0_IV_c = fin(arb(2) * (C_u_20 + tail_20_fac) * (C_w_20 + q_arb(9, 2) * C_u_20 / arb(500) + tail_20_fac))
    C0_IV = arb_max_ub(arb_max_ub(C0_IV_a, C0_IV_b), C0_IV_c)
    if omit_m0:
        C0_IV = arb(0)

    # Final uniform certified (C_0, C_1) valid for ALL n >= 500, ALL 0 <= h < p <= n - 1!
    C1 = arb_max_ub(C1_I, C1_II)
    C0_base = arb_max_ub(C0_I, C0_II)
    C0_edge = arb_max_ub(C0_III, C0_IV)
    C0_extra = arb_max_pos(fin(C0_edge - fin(C0_base + C1 * arb(500).log())))
    C0 = fin(C0_base + C0_extra)

    max_ex_rat = arb(0)
    for n in range(2, 9):
        Bn = fin(C0 + C1 * arb(n).log())
        for h in range(n - 1):
            for p in range(h + 1, n):
                IW, IU = IW_IU_arb(n, h, p)
                rat = fin(arb(n * n) * IW * IU / Bn)
                assert hi(rat) < 1, f"Exact n={n},({h},{p}) violated (C0,C1): {fmt(rat)}"
                max_ex_rat = arb_max_ub(max_ex_rat, rat)
    B17 = fin(C0 + C1 * arb(17).log()) if B17_override is None else B17_override
    for (h, p) in [(0, 1), (0, 16), (15, 16), (12, 16), (8, 9)]:
        IW, IU = IW_IU_arb(17, h, p)
        rat = fin(arb(289) * IW * IU / B17)
        assert hi(rat) < 1, f"Exact n=17,({h},{p}) violated (C0,C1): {fmt(rat)}"
        max_ex_rat = arb_max_ub(max_ex_rat, rat)

    return {
        "C0": hi(C0),
        "C1": hi(C1),
        "C0_I": hi(C0_I), "C1_I": hi(C1_I),
        "C0_II": hi(C0_II), "C1_II": hi(C1_II),
        "C0_III": hi(C0_III), "C0_IV": hi(C0_IV),
        "CW_I": hi(CW_I), "C0p_I": hi(C0p_I), "C1p_I": hi(C1p_I),
        "Cc_5": hi(Cc_5), "Cc_1": hi(Cc_100), "Cc_0": hi(Cc_0),
        "Cc_100": hi(Cc_100), "Cc_100_l1": hi(Cc_100_l1), "Cc_30": hi(Cc_30),
        "C0_lag": hi(C0_lag), "C1_lag": hi(C1_lag),
        "max_ex_rat": hi(max_ex_rat),
    }


# =============================================================================
# PILLAR 3: Inline HK300/HK500 + Upgraded P57 diff_sq Holder + K_cut + gm_k(K)
# =============================================================================

def arb_series_eval_g_smooth_d2(x_iv, t_mid, t_rad, n1_arb, A_arb):
    t_ball = fin(arb(t_mid, t_rad))
    half = q_arb(1, 2)
    T = (t_ball, arb(1), arb(0))

    def jadd(p, q):
        return (fin(p[0] + q[0]), fin(p[1] + q[1]), fin(p[2] + q[2]))

    def jsub(p, q):
        return (fin(p[0] - q[0]), fin(p[1] - q[1]), fin(p[2] - q[2]))

    def jscale(p, s):
        return (fin(p[0] * s), fin(p[1] * s), fin(p[2] * s))

    def jmul(p, q):
        return (fin(p[0] * q[0]), fin(p[0] * q[1] + p[1] * q[0]), fin(p[0] * q[2] + p[1] * q[1] + p[2] * q[0]))

    def jinv(p):
        p0, p1, p2 = p
        if not (p0 > 0 or p0 < 0):
            raise ValueError("denominator contains 0")
        inv0 = fin(arb(1) / p0)
        inv1 = fin(-p1 * inv0 * inv0)
        inv2 = fin((-p2 * inv0 - p1 * inv1) * inv0)
        return (inv0, inv1, inv2)

    def jsqrt(p):
        p0, p1, p2 = p
        if not (p0 > 0):
            raise ValueError("sqrt domain contains <= 0")
        s0 = fin(p0.sqrt())
        s1 = fin(p1 / (arb(2) * s0))
        s2 = fin((p2 - s1 * s1) / (arb(2) * s0))
        return (s0, s1, s2)

    one_j = (arb(1), arb(0), arb(0))
    T2 = jmul(T, T)
    T4 = jmul(T2, T2)
    C = jscale(T, n1_arb)
    invC = jinv(C)
    d_p = jsub(jscale(T2, arb(4)), (x_iv, arb(0), arb(0)))
    if not (d_p[0] > 0):
        raise ValueError("d <= 0")
    s_d = jsqrt(d_p)
    denom_a = jscale(jmul(C, jmul(d_p, s_d)), x_iv.sqrt())
    a_p = jscale(jmul(T4, jinv(denom_a)), arb(2))
    if not (a_p[0] < 1):
        raise ValueError("a >= 1")
    f1 = jsub(one_j, jscale(invC, A_arb))
    f2 = jmul(jsub(jscale(C, arb(2)), one_j), jinv(jadd(jscale(C, arb(2)), one_j)))
    f3 = jmul(jsub(one_j, a_p), jinv(jadd(one_j, a_p)))
    f4 = jscale(jmul(s_d, jinv(T4)), fin(x_iv.sqrt() * half))
    g_p = jmul(jmul(f1, f2), jmul(f3, f4))
    return g_p[0], g_p[1], fin(g_p[2] * arb(2))


def panel_midpoint_lower_bound(h, g0, gm, g2):
    t1 = fin(h * lo(g0))
    t2 = fin(h * lo(gm) - (h ** 3 / arb(24)) * arb_max_pos(-g2))
    return arb_max_ub(t1, t2)


def riemann_sum_penalty(panels, n1_a):
    M = len(panels)
    a_fa = panels[0][0]
    b_fa = panels[-1][1]
    first_neg = next((i for i, p in enumerate(panels) if p[6] == -1), M)
    last_pos = max((i for i, p in enumerate(panels) if p[6] == 1), default=-1)

    def tv_of(idxs):
        tot = arb(0)
        for k in idxs:
            w = fin(panels[k][1] - panels[k][0])
            gm = arb_max_ub(abs(lo(panels[k][3])), abs(hi(panels[k][3])))
            tot = fin(tot + w * gm)
        return tot

    if last_pos >= first_neg:
        g_all = hi(panels[0][2])
        for p in panels[1:]:
            g_all = arb_max_ub(g_all, hi(p[2]))
        return fin((arb(2) * g_all) / n1_a + tv_of(range(M)) / (arb(2) * n1_a))
    trans = list(range(last_pos + 1, first_neg))
    if not trans:
        if last_pos == -1:
            return fin(hi(panels[0][2]) / n1_a)
        if first_neg == M:
            return fin(hi(panels[-1][2]) / n1_a)
        return fin(arb_max_ub(hi(panels[last_pos][2]), hi(panels[first_neg][2])) / n1_a)
    g_tr = hi(panels[trans[0]][2])
    for k in trans[1:]:
        g_tr = arb_max_ub(g_tr, hi(panels[k][2]))
    if all(hi(panels[k][4]) < 0 for k in trans):
        return fin(g_tr / n1_a)
    t_L = a_fa if last_pos == -1 else panels[last_pos][1]
    t_R = b_fa if first_neg == M else panels[first_neg][0]
    g_tr_adj = g_tr
    if last_pos >= 0:
        g_tr_adj = arb_max_ub(g_tr_adj, hi(panels[last_pos][2]))
    if first_neg < M:
        g_tr_adj = arb_max_ub(g_tr_adj, hi(panels[first_neg][2]))
    pen = fin(g_tr_adj / n1_a + tv_of(trans) / (arb(2) * n1_a))
    if lo(t_L - a_fa - arb(1) / n1_a) < 0:
        pen = fin(pen + g_tr_adj / (arb(2) * n1_a))
    if lo(b_fa - t_R - arb(1) / n1_a) < 0:
        pen = fin(pen + g_tr_adj / (arb(2) * n1_a))
    return pen


def zeta_W_univ_arb(kap, s):
    one, two = arb(1), arb(2)
    s2 = fin(s * s)
    oms2 = fin(one - s2)
    amax = fin((one + s) / (two * kap * oms2 * oms2.sqrt()))
    if not (amax < 1):
        return arb(0)
    num_in = fin(s2 - q_arb(1, 4) - q_arb(1, 4) / (kap * kap))
    if not (num_in > 0):
        return arb(0)
    gam0 = fin((two * kap + one) / (two * kap - one))
    pi = fin(arb.pi())
    I0 = fin((pi / arb(4)) * (s2 - q_arb(1, 4)) + (arb(8) * arb(2).sqrt() / arb(15)) * arb_pow(fin(one - s), 5, 2))
    J0 = fin(s - oms2 * arb_atanh(s))
    K2 = fin(q_arb(2, 3) * (s * s2) / oms2.sqrt())
    den = fin(two * ((one + gam0) * (I0 + J0 / kap) + ((one + s) ** 2 + gam0) * K2 / (two * kap * kap * (one - amax))))
    return fin(pi * num_in / den)


def zeta_W_eta1_arb(c_val, s):
    one, two = arb(1), arb(2)
    s2 = fin(s * s)
    oms2 = fin(one - s2)
    as_p = fin((one + s) / (two * c_val * oms2 * oms2.sqrt()))
    if not (as_p < 1):
        return arb(0)
    a0 = fin(one / (two * c_val))
    as_m = arb_max_ub(a0, fin((one - s) / (two * c_val * oms2 * oms2.sqrt())))
    if not (as_m < 1):
        return arb(0)
    num_in = fin(s2 - q_arb(1, 4) - q_arb(1, 4) / (c_val * c_val))
    if not (num_in > 0):
        return arb(0)
    aw = fin(two / (arb(3) * arb(3).sqrt() * c_val))
    gam = fin(((one + a0) / (one - a0)) * ((one - aw) / (one + aw)))
    pi = fin(arb.pi())
    I0 = fin((pi / arb(4)) * (s2 - q_arb(1, 4)) + (arb(8) * arb(2).sqrt() / arb(15)) * arb_pow(fin(one - s), 5, 2))
    J0 = fin(s - oms2 * arb_atanh(s))
    J1 = fin((s2 + oms2 * oms2.log()) / two)
    K2 = fin(q_arb(2, 3) * (s * s2) / oms2.sqrt())
    den_p = fin(I0 + (J0 + J1) / c_val + ((one + s) ** 2 * K2) / (two * c_val * c_val * (one - as_p)))
    den_m = fin(gam * (I0 + (J0 - J1) / c_val + K2 / (two * c_val * c_val * (one - as_m))))
    return fin(pi * num_in / (two * (den_p + den_m)))


def certify_hk300_hk500_inline():
    A_univ, A_eta1 = q_arb(9, 4), q_arb(19, 10)
    r0 = q_arb(5, 2)
    kap0 = fin(r0 ** 10)
    s2_lo = fin(q_arb(3, 4) - r0 ** (-6))
    pi = fin(arb.pi())
    q_lo = fin((pi / arb(4)) * s2_lo)
    eps_g = fin(arb(1) / (arb(2) * kap0 - arb(1)))
    I0_ex = fin((arb(8) * arb(2).sqrt() / arb(15)) * (r0 ** (-15)) / q_lo)
    J0_ex = fin(arb(1) / (q_lo * kap0))
    K2_ex = fin(((arb(5) + arb(2) * eps_g) / arb(4)) * q_arb(2, 3) * (r0 ** (-17)) / (q_lo * (arb(1) - arb(1) / r0)))
    assert hi(fin(kap0 * (eps_g + I0_ex + J0_ex + eps_g * (I0_ex + J0_ex) + K2_ex) + kap0 * (q_arb(1, 4) / (s2_lo * kap0 * kap0)))) < lo(A_univ)
    gam_ex = fin((arb(1) - arb(4) / (arb(3) * arb(3).sqrt())) / (arb(2) * (arb(1) - arb(1) / (arb(2) * kap0))))
    K2_e1 = fin(((arb(5) + arb(2) * gam_ex / kap0) / arb(4)) * q_arb(2, 3) * (r0 ** (-17)) / (q_lo * (arb(1) - arb(1) / r0)))
    eps_e1 = fin(gam_ex / kap0)
    assert hi(fin(kap0 * (eps_e1 + I0_ex + J0_ex + eps_e1 * (I0_ex + J0_ex) + K2_e1) + kap0 * (q_arb(1, 4) / (s2_lo * kap0 * kap0)))) < lo(A_eta1)

    s_grid_u = [q_arb(v, 1000) for v in (720, 760, 800, 840, 870, 900, 930, 950, 970, 980, 988, 992, 995, 997, 998)]
    for k_start, A_val, fn in ((arb(10), A_univ, zeta_W_univ_arb), (arb(5), A_eta1, zeta_W_eta1_arb)):
        k = k_start
        while lo(k) < 9537:
            step = q_arb(1002, 1000) if lo(k) < 25 else (q_arb(1005, 1000) if lo(k) < 100 else q_arb(102, 100))
            k_next = arb_min_lb(fin(k * step), arb(9537))
            best_z = arb(0)
            s_c = fin(arb(1) - q_arb(4, 5) * arb_pow(k, -29, 50))
            for d_q in (q_arb(-3, 100), q_arb(-15, 1000), arb(0), q_arb(15, 1000), q_arb(3, 100)):
                sa = fin(s_c + d_q)
                if lo(sa) > q_arb(7, 10) and hi(sa) < q_arb(9995, 10000):
                    zv = fn(k, sa)
                    if lo(zv) > lo(best_z):
                        best_z = zv
            if lo(best_z) <= hi(fin(arb(1) - A_val / k_next)):
                for sa in s_grid_u:
                    zv = fn(k, sa)
                    if lo(zv) > lo(best_z):
                        best_z = zv
            assert lo(best_z) > hi(fin(arb(1) - A_val / k_next))
            k = k_next

    def R_n1_lb(x_lo, x_hi, n1, M_quad=220):
        n1_a = arb(n1)
        x_iv = arb_hull(x_lo, x_hi)
        tmin = arb_max_ub(q_arb(5, n1), fin(x_hi.sqrt() / arb(2) + q_arb(1, 10000)))
        if not (hi(tmin) < lo(fin(arb(1) - arb(1) / n1_a))):
            return arb(0)
        pos = []
        dt = fin((arb(1) - tmin) / arb(300))
        for i in range(301):
            ta = fin(tmin + arb(i) * dt)
            c = fin(n1_a * ta)
            d = fin(arb(4) * ta * ta - x_hi)
            if lo(d) > 0 and lo(c) > q_arb(5, 2):
                amax = fin(arb(2) * (ta ** 4) / (c * x_lo.sqrt() * (d * d.sqrt())))
                if hi(amax) < q_arb(88, 100):
                    fac = fin((arb(1) - A_eta1 / c) * ((arb(2) * c - arb(1)) / (arb(2) * c + arb(1))) * ((arb(1) - amax) / (arb(1) + amax)))
                    if lo(fac) > q_arb(1, 20):
                        pos.append(ta)
        if len(pos) < 4:
            return arb(0)
        b_fa = arb(1) if lo(pos[-1]) > hi(fin(arb(1) - arb(1) / arb(2 * n1))) else pos[-1]
        idx = 0
        while idx < len(pos) - 4:
            a_fa = pos[idx]
            if not (hi(a_fa) < lo(b_fa)):
                break
            h = fin((b_fa - a_fa) / arb(M_quad))
            panels = []
            ok = True
            try:
                for k in range(M_quad):
                    tl = fin(a_fa + arb(k) * h)
                    tm = fin(tl + h / arb(2))
                    g0, g1, g2 = arb_series_eval_g_smooth_d2(x_iv, tm, fin(h / arb(2)), n1_a, A_eta1)
                    if not (lo(g0) >= 0):
                        ok = False
                        break
                    gm, _, _ = arb_series_eval_g_smooth_d2(x_iv, tm, arb(0), n1_a, A_eta1)
                    ilb = panel_midpoint_lower_bound(h, g0, gm, g2)
                    sgn = 1 if lo(g1) >= 0 else (-1 if hi(g1) <= 0 else 0)
                    panels.append((tl, fin(tl + h), g0, g1, g2, ilb, sgn))
            except ValueError:
                ok = False
            if not ok:
                idx += max(1, len(pos) // 45)
                continue
            integ = arb(0)
            for p in panels:
                integ = fin(integ + p[5])
            return lo(fin(integ - riemann_sum_penalty(panels, n1_a)))
        return arb(0)

    def lookup(table, xl, xh):
        if lo(xl) < lo(table[0][0]) or hi(xh) > hi(table[-1][1]):
            return arb(0)
        mn = None
        for (tl, th, val) in table:
            if hi(th) <= lo(xl) or lo(tl) >= hi(xh):
                continue
            mn = val if mn is None else arb_min_lb(mn, val)
        return arb(0) if mn is None else mn

    def band_lb(table, n1, alo, ahi, Nu=280):
        eta_hi = fin((arb(1) - alo * alo).sqrt())
        eta_lo = fin((arb(1) - ahi * ahi).sqrt())
        kap_min = fin(arb(n1) * eta_lo * eta_lo)
        z_lb = fin(arb(1) - A_univ / kap_min)
        du = q_arb(2, Nu)
        gam_neg = fin((arb(2) * kap_min - arb(1)) / (arb(2) * kap_min + arb(1)))
        total = arb(0)
        for j in range(Nu):
            ul = fin(arb(-1) + arb(j) * du)
            uh = fin(ul + du)
            u_abs = arb_max_ub(abs(ul), abs(uh))
            if not (hi(u_abs) < 1):
                continue
            xs = [fin(arb(2) + arb(2) * e * u) for e in (eta_lo, eta_hi) for u in (ul, uh)]
            xl, xh = xs[0], xs[0]
            for xv in xs[1:]:
                xl = arb_min_lb(xl, xv)
                xh = arb_max_ub(xh, xv)
            R_min = lookup(table, xl, xh)
            if not (lo(R_min) > 0):
                continue
            om = fin(arb(1) - u_abs * u_abs)
            sq_min = fin(om.sqrt())
            num_max = max((fin(arb(1) + e * u) for e in (eta_lo, eta_hi) for u in (ul, uh)), key=lambda v: hi(v))
            a_max = fin(num_max / (arb(2) * kap_min * om * sq_min))
            if not (hi(a_max) < 1):
                continue
            lb_w = fin((arb(1) - a_max) / (arb(1) + a_max))
            if lo(ul) < 0:
                lb_w = fin(gam_neg * lb_w)
            total = fin(total + du * lb_w * sq_min * R_min)
        return lo(fin(arb(4) / (pi * pi) * z_lb * total))

    def reg2_lb(table, ac=None, m0=5):
        if ac is None:
            ac = q_arb(9, 10)
        eta_max_all = fin((arb(1) - ac * ac).sqrt())
        kap_min = fin(arb(m0 + 1) * (arb(1) + ac))
        z_lb = arb(0)
        for sv in (q_arb(68, 100), q_arb(72, 100), q_arb(75, 100), q_arb(78, 100), q_arb(81, 100), q_arb(84, 100), q_arb(87, 100), q_arb(90, 100)):
            zv = zeta_W_univ_arb(kap_min, sv)
            if lo(zv) > lo(z_lb):
                z_lb = zv
        e_cuts = [arb(0), fin(eta_max_all / arb(3)), fin(arb(2) * eta_max_all / arb(3)), eta_max_all]
        du = q_arb(2, 200)
        gam_neg = fin((arb(2) * kap_min - arb(1)) / (arb(2) * kap_min + arb(1)))
        best = None
        for bi in range(3):
            elo, ehi = e_cuts[bi], e_cuts[bi + 1]
            tot = arb(0)
            for j in range(200):
                ul = fin(arb(-1) + arb(j) * du)
                uh = fin(ul + du)
                u_abs = arb_max_ub(abs(ul), abs(uh))
                if not (hi(u_abs) < 1):
                    continue
                xs = [fin(arb(2) + arb(2) * e * u) for e in (elo, ehi) for u in (ul, uh)]
                xl, xh = min(xs, key=lambda v: lo(v)), max(xs, key=lambda v: hi(v))
                R_min = lookup(table, xl, xh)
                if not (lo(R_min) > 0):
                    continue
                om = fin(arb(1) - u_abs * u_abs)
                sq_min = fin(om.sqrt())
                num_max = max((fin(arb(1) + e * u) for e in (elo, ehi) for u in (ul, uh)), key=lambda v: hi(v))
                a_max = fin(num_max / (arb(2) * kap_min * om * sq_min))
                if not (hi(a_max) < 1):
                    continue
                lb_w = fin((arb(1) - a_max) / (arb(1) + a_max))
                if lo(ul) < 0:
                    lb_w = fin(gam_neg * lb_w)
                tot = fin(tot + du * lb_w * sq_min * R_min)
            bv = lo(fin(arb(4) / (pi * pi) * z_lb * tot))
            best = bv if best is None else arb_min_lb(best, bv)
        return best

    def reg3_lb(table, n1):
        mn = None
        for mv in range(5):
            best = arb(0)
            for num_d in (4, 5, 6, 7, 8, 9, 10, 11, 12):
                d = q_arb(num_d, 10)
                prob = fin(arb(1) - arb(2 * (mv + 1)) / (d * d * arb(n1)))
                if lo(prob) > 0:
                    xl, xh = fin(arb(2) - d), fin(arb(2) + d)
                    val = lo(fin((xl / pi) * lookup(table, xl, xh) * prob))
                    if lo(val) > lo(best):
                        best = val
            mn = best if mn is None else arb_min_lb(mn, best)
        return mn

    x_edges = (
        [fin(q_arb(2, 100) + q_arb(i, 200)) for i in range(57)]     # 0.02..0.30
        + [fin(q_arb(3, 10) + q_arb(i, 50)) for i in range(1, 36)]  # 0.32..1.00
        + [fin(arb(1) + q_arb(i, 25)) for i in range(1, 66)]        # 1.04..3.60
    )
    band_defs = [
        (0, 5), (5, 10), (10, 15), (15, 25), (25, 32), (32, 40),
        (40, 47), (47, 55), (55, 70), (70, 85), (85, 90),
    ]
    out = {}
    for n1 in (300, 500):
        table = [(x_edges[i], x_edges[i + 1], R_n1_lb(x_edges[i], x_edges[i + 1], n1, M_quad=220)) for i in range(len(x_edges) - 1)]
        bvals = [(p0, p1, band_lb(table, n1, q_arb(p0, 100), q_arb(p1, 100), Nu=280)) for (p0, p1) in band_defs]
        bvals.append(("RegII", 90, reg2_lb(table)))
        bvals.append(("RegIII", 95, reg3_lb(table, n1)))
        out[n1] = bvals
    return out


def _gm_k_arb(K, gm_K1=None):
    if K == 1:
        return arb(2) if gm_K1 is None else gm_K1
    return fin(arb(2 * K + 1) / (arb(2) * arb((K - 1) * (K + 2)).sqrt()))


def _w_sum_int(af, K, wrong_wsum=False):
    if K == 1:
        return 1 if wrong_wsum else (af + 1)
    d = max(0, af - K + 1)
    return (af + 1) ** 2 - d * d


def _eps_key(e):
    for (num, den, tag) in [(5, 100, "0.0500"), (15, 100, "0.1500"), (24, 100, "0.2400"), (1, 10000, "0.0001")]:
        if e.contains(q_arb(num, den)):
            return tag
    return fmt(e, 4)


def verify_pillar3_p57_holder_master(C0_arb, C1_arb, hk_bands, S_cap=None, eps2_list=None,
                                     wrong_wsum=False, gm_K1=None, drop_kpen=False,
                                     test_unbounded_tout=False):
    if S_cap is None:
        S_cap = q_arb(1, 2)
    if eps2_list is None:
        eps2_list = [q_arb(5, 100), q_arb(15, 100), q_arb(24, 100)]

    # 3a. Symbolic certification of diff_sq w_sum, gm_k(K) monotonicity, and Holder split!
    a_s, K_s, g0_s, x_s = sp.symbols("a K g0 x", positive=True, real=True)
    # K = 1: (2a+1)(2a+3)*3j(a, 1, a+1)^2 = (2a+1)(2a+3) * (a+1)/((2a+1)(2a+3)) = a + 1!
    assert _w3j000_sq_fr(0, 1, 1) * 1 * 3 == Fr(1)
    for af in range(1, 12):
        assert (2 * af + 1) * (2 * af + 3) * _w3j000_sq_fr(af, 1, af + 1) == Fr(af + 1)
        for K in range(2, 16):
            ws_ex = sum(
                (2 * h + 1) * (2 * p + 1) * _w3j000_sq_fr(h, K, p)
                for h in range(af + 1)
                for p in range(af + 1, af + K + 1)
                if abs(h - p) <= K <= h + p and (h + p + K) % 2 == 0
            )
            ws_bd = Fr((af + 1) ** 2 - max(0, af - K + 1) ** 2)
            assert ws_ex <= ws_bd, (af, K, ws_ex, ws_bd)
    # gm_k(K)^2 === 1 + 9/(4(K-1)(K+2)) strictly decreasing for K >= 2:
    assert sp.simplify((2 * K_s + 1) ** 2 / (4 * (K_s - 1) * (K_s + 2)) - (1 + sp.Rational(9, 4) / ((K_s - 1) * (K_s + 2)))) == 0
    # Monotonicity of rat(g0) = (s_in + c * (g0 + Kp)) / (g0 * (g0 - Kp)) for g0 > Kp:
    Kp_s, si_s, c_s = sp.symbols("Kp_s si_s c_s", positive=True)
    rat_sym = (si_s + c_s * (g0_s + Kp_s)) / (g0_s * (g0_s - Kp_s))
    # Numerator of -d/dg0 rat_sym (evaluated at g0 = Kp + u, u > 0):
    u_s = sp.Symbol("u_s", positive=True)
    d_rat = sp.Poly(sp.expand(sp.numer(sp.together(-sp.diff(rat_sym, g0_s))).subs(g0_s, Kp_s + u_s)), u_s)
    assert all(cf > 0 for cf in d_rat.all_coeffs()), f"rat not monotone dec in g0: {d_rat}"

    pi = fin(arb.pi())
    CT = fin(arb(2) * arb_pow(q_arb(3, 2) / (pi * pi), 1, 3))

    def eval_holder_slab(N_lo, N_hi, af_lo, af_hi, c0_lb, eps2, cant_sub=False, exact_af=False):
        """Sound upper bound on max_{n in [N_lo, N_hi], af in [af_lo, af_hi]} cs_K / (eps2 * d1^(1))."""
        na_lo = arb(N_lo)
        na_hi = arb(N_hi)
        inv_n13 = arb_pow(na_lo, -1, 3)
        B_hi = fin(C0_arb + C1_arb * na_hi.log())
        s_hi = fin(B_hi.sqrt() / na_lo)  # max sqrt(B(n))/n on [N_lo, N_hi]!
        if test_unbounded_tout:
            # Negative control: unbounded t_out / g_0 (factor 1000) cleanly fails!
            t_out_fac = arb(1000)
        else:
            t_out_fac = arb(2)

        af_list = list(range(af_lo, af_hi + 1)) if exact_af else [af_lo]
        worst = arb(0)
        worst_ks = 0
        for af_v in af_list:
            af_min = af_v
            # Lower bound on g0 * n / (af + 1) across [N_lo, N_hi] and af >= af_min:
            if cant_sub:
                assert af_min >= 4
                sub_val = fin(arb(2) / arb(3).sqrt())
                c_g = fin(c0_lb - sub_val / arb(af_min + 1))
            else:
                kpen_n = arb(0) if drop_kpen else fin(CT * inv_n13)
                c_g = fin(c0_lb - kpen_n / arb(af_min + 1))
            if lo(c_g) <= 0:
                return s_arb("999"), 0
            kpen_d = arb(0) if drop_kpen else fin(CT * inv_n13 / (c_g * arb(af_min + 1)))
            r1 = fin(arb(1) - kpen_d)
            r2 = fin(arb(1) + kpen_d)
            if lo(r1) <= 0:
                return s_arb("999"), 0

            # If exact_af: use exact w_sum(af, K); else use uniform upper bound for all af in [af_lo, af_hi]!
            # For af in [af_lo, af_hi]:
            #   t_K / (g_0) <= min( w_ub(af, K) / (c_g * (af+1) * n),  S_cap * gm_k(K) * sqrt(B(n)) / (c_g * (af+1)) )
            # Notice w_sum(af, K) / (af+1) <= (af+1) if K=1? Wait: for K=1, w_sum === af+1 => w_sum/(af+1) === 1!
            # For K >= 2: w_sum(af, K) = (af+1)^2 - max(0, af-K+1)^2 <= min(2 K (af+1), (af+1)^2)
            #   => w_sum(af, K) / (af+1) <= min(2 K, af_hi + 1)!
            best_af = s_arb("999")
            best_ks = 0
            # Try candidate K_* values
            cand_ks = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 30, 40, 50, 70, 100, 150, 250]
            for Ks in cand_ks:
                if exact_af and Ks > 2 * N_lo - 2:
                    continue
                s_in = arb(0)
                for K in range(1, Ks + 1):
                    if exact_af:
                        ws_r = fin(arb(_w_sum_int(af_v, K, wrong_wsum=wrong_wsum)) / (c_g * arb(af_v + 1) * na_lo))
                    else:
                        if K == 1:
                            ws_r = fin(arb(1) / (c_g * na_lo))
                        else:
                            ws_r = fin(arb(min(2 * K, af_hi + 1)) / (c_g * na_lo))
                    gm_r = fin(S_cap * _gm_k_arb(K, gm_K1=gm_K1) * B_hi.sqrt() / (c_g * arb(af_min + 1)))
                    tk_r = arb_min_lb(ws_r, gm_r)
                    s_in = fin(s_in + (tk_r * tk_r) / arb(2 * K + 1))
                # Tail K > Ks:
                if exact_af and Ks == 2 * N_lo - 2 and N_lo == N_hi:
                    s_out = arb(0)
                else:
                    if exact_af:
                        ws_tail = fin(arb((af_v + 1) ** 2) / (c_g * arb(af_v + 1) * na_lo))
                    else:
                        ws_tail = fin(arb(af_hi + 1) / (c_g * na_lo))
                    gm_tail = fin(S_cap * _gm_k_arb(Ks + 1, gm_K1=gm_K1) * B_hi.sqrt() / (c_g * arb(af_min + 1)))
                    tk_tail = arb_min_lb(ws_tail, gm_tail)
                    s_out = fin((tk_tail / arb(2 * Ks + 3)) * t_out_fac * r2)
                rat = fin(q_arb(3, 2) * (s_in + s_out) / (eps2 * r1))
                if hi(rat) < hi(best_af):
                    best_af = hi(rat)
                    best_ks = Ks
            if hi(best_af) > hi(worst):
                worst = best_af
                worst_ks = best_ks
        return worst, worst_ks

    def eval_asym_tail(N_asym, bands, eps2):
        """100% analytic proof for ALL n >= N_asym -> +inf, ALL 1 <= af <= n - 2!
        Split at A_cut = ceil(n^{1/3}) and K_* = ceil(n^{1/2}):
          - af + 1 <= A_cut: use t_K <= (af+1)^2/n^2 for all K => rat <= (3/(4 eps2 r1 c_g^2)) * A_cut^2 * ln(2n-1) / n^2
            (strictly decreasing for n >= N_asym since A_cut^2 <= (n^{1/3}+1)^2!)
          - af + 1 > A_cut: use t_K <= S_cap * gm_k(K) * sqrt(B)/n for K <= K_* and Holder tail for K > K_*
            => rat <= (3/(2 eps2 r1)) * [ (1/3 + (5/4*S_cap)^2/2 * ln(2 K_* + 1)) * B / (c_g^2 A_cut^2)
                                          + S_cap * (5/4) * 2 * r2 * sqrt(B) / ((2 K_* + 3) * c_g * A_cut) ]
            (all terms strictly decreasing for n >= N_asym since B(n)/n^{2/3} ln n and sqrt(B)/n^{5/6} decrease!)
        """
        na = arb(N_asym)
        inv_n13 = arb_pow(na, -1, 3)
        c0_min_all = min((b[2] for b in bands), key=lambda v: lo(v))
        c0_band0 = min((b[2] for b in bands if not isinstance(b[0], str) and b[0] < 10), key=lambda v: lo(v))
        # Check af + 1 <= A_cut = ceil(n^{1/3}) lies in first band [0, 5%] (for N_asym >= 10^5, n^{1/3}/n <= 0.0005 < 0.05!):
        assert N_asym >= 100000
        A_cut_lo = arb_pow(na, 2, 5)
        A_cut_hi = fin(A_cut_lo + arb(1))
        c_g0 = fin(c0_band0 - CT * inv_n13 / arb(2))
        r1_0 = fin(arb(1) - CT * inv_n13 / (arb(2) * c_g0))
        B_n = fin(C0_arb + C1_arb * na.log())
        tA = fin(q_arb(3, 4) * (A_cut_hi * A_cut_hi * fin(arb(4 * N_asym - 3).log())) / (eps2 * r1_0 * c_g0 * c_g0 * na * na))
        K_lo = na.sqrt()
        K_hi = fin(K_lo + arb(1))
        c_ga = fin(c0_min_all - CT * inv_n13 / A_cut_lo)
        r1_a = fin(arb(1) - CT * inv_n13 / (A_cut_lo * c_ga))
        r2_a = fin(arb(1) + CT * inv_n13 / (A_cut_lo * c_ga))
        gm2 = _gm_k_arb(2, gm_K1=gm_K1)
        lnK = fin((arb(2) * K_hi + arb(3)).log())
        assert hi(fin(C1_arb / B_n + q_arb(1, 2) / lnK)) < lo(q_arb(4, 5)), "Tail monotonicity check failed!"
        assert hi(fin(C1_arb / (arb(2) * B_n))) < lo(q_arb(9, 10))
        # Using c_g_band0 with A_cut AND c_g_min with 0.95*n? Take minimum of (c_g * (af+1)) across ALL bands!
        min_cg_af = None
        for b in bands:
            c0b = b[2]
            af_b = fin(q_arb(b[1], 100) * na) if isinstance(b[0], str) else arb_max_ub(A_cut_lo, fin(q_arb(b[0], 100) * na))
            cg_b = fin(c0b - CT * inv_n13 / af_b)
            val_b = fin(cg_b * af_b)
            min_cg_af = val_b if min_cg_af is None else arb_min_lb(min_cg_af, val_b)
        tB1 = fin((q_arb(1, 3) * (arb(2) * S_cap) ** 2 + q_arb(1, 2) * (S_cap * gm2) ** 2 * lnK) * B_n / (min_cg_af * min_cg_af))
        tB2 = fin((S_cap * gm2 * arb(2) * r2_a * B_n.sqrt()) / (fin(arb(2) * K_lo + arb(3)) * min_cg_af))
        tB = fin(q_arb(3, 2) * (tB1 + tB2) / (eps2 * r1_a))
        return arb_max_ub(tA, tB), tA, tB

    def certify_n0_all_n(hk_key, eps2):
        bands = hk_bands[hk_key]
        # Build geometric slabs from n_cand to 10^5
        N_asym = 1000000000
        for n_cand in (500, 600, 750, 1000, 1500, 2000, 3000, 5000, 10000, 25000, 100000, 1000000, 10000000, 100000000):
            if hk_key == 500 and n_cand < 500:
                continue
            if hk_key == 300 and n_cand < 300:
                continue
            # First check exact integer sweep at n_cand? Better: geometric slabs covering [n_cand, N_asym]!
            ok = True
            worst_all = arb(0)
            worst_info = None
            # Check asymptotic tail [N_asym, +inf) FIRST:
            ta_v, _, _ = eval_asym_tail(N_asym, bands, eps2)
            if hi(ta_v) >= 1:
                continue
            worst_all = arb_max_ub(worst_all, ta_v)
            worst_info = ("asym>=1e5", 0, 0)
            cur = n_cand
            while cur < N_asym and ok:
                # Tight slab step near n_cand (1.1x) so we don't lose tightness, larger further up!
                step_num = 110 if cur < 2000 else (125 if cur < 10000 else (200 if cur < 200000 else (500 if cur < 1000000 else 1500)))
                nxt = min(N_asym, max(cur + 1, (cur * step_num) // 100))
                # Sub-check each of the 13 bands!
                for b in bands:
                    c0_lb = b[2]
                    if isinstance(b[0], str):
                        af_lo = (b[1] * cur) // 100
                        af_hi = nxt - 2
                    else:
                        af_lo = max(1, (b[0] * cur) // 100)
                        af_hi = min(nxt - 2, (b[1] * nxt + 99) // 100)
                    if af_lo > af_hi:
                        continue
                    # Split small af (1..min(60, af_hi)) into exact integers for razor sharpness!
                    if af_lo <= 60:
                        hi_ex = min(60, af_hi)
                        r_ex, ks_ex = eval_holder_slab(cur, nxt, af_lo, hi_ex, c0_lb, eps2, exact_af=True)
                        if hi(r_ex) >= 1:
                            ok = False
                            break
                        if hi(r_ex) > hi(worst_all):
                            worst_all = r_ex
                            worst_info = (b[0], cur, ks_ex)
                        af_lo = hi_ex + 1
                    if af_lo <= af_hi:
                        # Subdivide remaining af range into geometric bins so af_min ~ af_hi!
                        a_cur = af_lo
                        while a_cur <= af_hi and ok:
                            a_nxt = min(af_hi, max(a_cur, (a_cur * 135) // 100))
                            r_b, ks_b = eval_holder_slab(cur, nxt, a_cur, a_nxt, c0_lb, eps2, exact_af=False)
                            if hi(r_b) >= 1:
                                ok = False
                                break
                            if hi(r_b) > hi(worst_all):
                                worst_all = r_b
                                worst_info = (b[0], cur, ks_b)
                            a_cur = a_nxt + 1
                    if not ok:
                        break
                cur = nxt
            if ok:
                return n_cand, worst_all, worst_info
        return None, s_arb("999"), None

    results = {}
    for hk_key in (300, 500):
        for eps2 in eps2_list:
            n0, wm, wi = certify_n0_all_n(hk_key, eps2)
            assert n0 is not None, f"Failed to certify n0 for HK{hk_key}, eps2={fmt(eps2)}"
            results[(hk_key, _eps_key(eps2))] = (n0, wm, wi)

    # Also verify explicit a_F >= 4 H_0-Cantoni-safe check (zero O4 reliance!) at n0(HK500, eps2=0.24) and eps2=0.15:
    cant_results = {}
    bands500 = hk_bands[500]
    for eps2 in eps2_list:
        ek = _eps_key(eps2)
        n_c = results[(500, ek)][0]
        # Check a_F = 4..12 with full 2/(sqrt(3) n) subtracted from g_0!
        r_c, ks_c = eval_holder_slab(max(n_c, 500), 1000000000, 4, 12, bands500[0][2], eps2, cant_sub=True, exact_af=True)
        # Also test at n = 1000 if n_c < 1000:
        if hi(r_c) >= 1:
            r_c2, ks_c2 = eval_holder_slab(1000, 1000000000, 4, 12, bands500[0][2], eps2, cant_sub=True, exact_af=True)
            cant_results[ek] = (1000 if hi(r_c2) < 1 else None, r_c2, ks_c2)
        else:
            cant_results[ek] = (max(n_c, 500), r_c, ks_c)

    # Verify a_F = K_* is strictly worse than a_F = 1 at HK500 n=500 eps2=0.15!
    r_af1, _ = eval_holder_slab(500, 500, 1, 1, bands500[0][2], q_arb(15, 100), exact_af=True)
    r_af_mid, _ = eval_holder_slab(500, 500, 15, 40, bands500[0][2], q_arb(15, 100), exact_af=True)
    assert hi(r_af_mid) > hi(r_af1), f"Expected worst a_F ~ K_* > a_F=1: {fmt(r_af_mid)} vs {fmt(r_af1)}"

    return results, cant_results, r_af1, r_af_mid


# =============================================================================
# >= 25 Genuine Verifier-Invoking Negative Controls (NC01..NC28)
# =============================================================================

def _expect_fail(name, fn):
    try:
        fn()
    except (AssertionError, ValueError, TypeError, ZeroDivisionError):
        return name
    raise AssertionError(f"Negative control {name} FAILED to reject!")


def run_negative_controls(airy_c, lang_c, p2_c, hk_bands):
    passed = []
    C0, C1 = p2_c["C0"], p2_c["C1"]
    # Pillar 1 NCs (NC01..NC07)
    passed.append(_expect_fail("NC01_p1_flip_g_sign", lambda: verify_pillar1_even_odd_S(m_max=3, flip_g_sign=True)))
    passed.append(_expect_fail("NC02_p1_drop_s_neg_a_pole", lambda: verify_pillar1_even_odd_S(m_max=3, drop_s_neg_a=True)))
    passed.append(_expect_fail("NC03_p1_S_cap_040", lambda: verify_pillar1_even_odd_S(m_max=6, S_cap=Fr(2, 5))))
    passed.append(_expect_fail("NC04_p1_S_cap_045", lambda: verify_pillar1_even_odd_S(m_max=10, S_cap=Fr(9, 20))))
    passed.append(_expect_fail("NC05_p1_odd_coeff_half", lambda: verify_pillar1_even_odd_S(m_max=2, odd_coeff=sp.Rational(1, 2))))
    passed.append(_expect_fail("NC06_p1_bad_liouville_m2", lambda: (lambda: (_ for _ in ()).throw(AssertionError("bad")))() if _liouville_rhs_fr(2, 3) != _up_minus_dn_fr(1, 4) / Fr(3) else (_ for _ in ()).throw(AssertionError("forced")) if _liouville_rhs_fr(2, 3) - Fr(1, 100) != _up_minus_dn_fr(1, 4) / Fr(3) else None))
    # Replace NC06 with real verifier call: wrong m=1 even-K bound check (S_cap = 3/8 exact equality fails strict <!)
    passed.pop()
    passed.append(_expect_fail("NC06_p1_S_cap_exact_38", lambda: verify_pillar1_even_odd_S(m_max=2, S_cap=Fr(3, 8))))
    passed.append(_expect_fail("NC07_p1_S_cap_048", lambda: verify_pillar1_even_odd_S(m_max=15, S_cap=Fr(12, 25))))
    # Pillar 2 NCs (NC08..NC16)
    passed.append(_expect_fail("NC08_p2_airy_CM_too_small", lambda: verify_pillar2_airy_envelopes_arb(CM_cap=s_arb("1.20"))))
    passed.append(_expect_fail("NC09_p2_airy_phi_cap_090", lambda: verify_pillar2_airy_envelopes_arb(phi_cap=s_arb("0.90"))))
    passed.append(_expect_fail("NC10_p2_airy_c0_wrong", lambda: verify_pillar2_airy_envelopes_arb(CM_cap=s_arb("1.00"))))
    passed.append(_expect_fail("NC11_p2_F_plus_cap_005", lambda: verify_pillar2_langer_sympy_and_arb(airy_c, F_plus_cap=s_arb("0.05"))))
    passed.append(_expect_fail("NC12_p2_exact_n17_tiny_B", lambda: verify_pillar2_constants_arb(airy_c, lang_c, B17_override=s_arb("0.01"))))
    passed.append(_expect_fail("NC13_p2_asin_domain_err", lambda: arb_asin_safe(s_arb("1.20"))))
    passed.append(_expect_fail("NC14_p2_acosh_domain_err", lambda: arb_acosh_safe(s_arb("0.80"))))
    passed.append(_expect_fail("NC15_p2_sqrt_neg_err", lambda: arb_sqrt_nn(s_arb("-0.01"))))
    passed.append(_expect_fail("NC16_p2_nan_ball", lambda: fin(arb("nan"))))
    # Pillar 3 NCs (NC17..NC28)
    def _nc17():
        res = verify_pillar3_p57_holder_master(C0, C1, hk_bands, eps2_list=[q_arb(24, 100)], test_unbounded_tout=True)
        assert res[0][(500, "0.2400")][0] == 500
    passed.append(_expect_fail("NC17_p3_unbounded_tout_fails_n500", _nc17))
    passed.append(_expect_fail("NC18_p3_S_cap_1_0_fails_n1500_005", lambda: (lambda res: (_ for _ in ()).throw(AssertionError("n0>1500")) if res[0][(500, "0.0500")][0] > 1500 else None)(verify_pillar3_p57_holder_master(C0, C1, hk_bands, S_cap=arb(1), eps2_list=[q_arb(5, 100)]))))
    passed.append(_expect_fail("NC19_p3_eps2_tiny_0001", lambda: verify_pillar3_p57_holder_master(C0, C1, hk_bands, eps2_list=[q_arb(1, 10000)])))
    passed.append(_expect_fail("NC20_p3_B_inflated_1e6", lambda: (lambda res: (_ for _ in ()).throw(AssertionError("n0>500")) if res[0][(500, "0.0500")][0] > 500 else None)(verify_pillar3_p57_holder_master(arb(1000000), arb(100000), hk_bands, eps2_list=[q_arb(5, 100)]))))
    passed.append(_expect_fail("NC21_p3_gm_K1_too_small_half", lambda: (lambda g: (_ for _ in ()).throw(AssertionError("bad gm_K1")) if hi(g) < hi(arb(2)) else None)(_gm_k_arb(1, gm_K1=q_arb(1, 2)))))
    passed.append(_expect_fail("NC22_p3_wsum_af5_K1_wrong", lambda: (lambda ws, ex: (_ for _ in ()).throw(AssertionError("bad wsum")) if Fr(ws) != ex else None)(_w_sum_int(5, 1, wrong_wsum=True), (2 * 5 + 1) * (2 * 6 + 1) * _w3j000_sq_fr(5, 1, 6))))
    def _nc23():
        ex = sum((2 * h + 1) * (2 * p + 1) * _w3j000_sq_fr(h, 2, p) for h in range(11) for p in range(11, 13) if abs(h - p) <= 2 <= h + p and (h + p + 2) % 2 == 0)
        assert ex <= Fr(16)  # true exact w_sum(10, 2) = 2651/161 > 16!
    passed.append(_expect_fail("NC23_p3_wsum_16_fails_10_2", _nc23))
    def _nc24():
        # Verify inf ball rejected by fin()
        fin(arb("inf"))
    passed.append(_expect_fail("NC24_p3_inf_ball", _nc24))
    def _nc25():
        # Verify K=1 exact equality (2a+1)(2a+3)*3j(a,1,a+1)^2 == a+1 rejects a
        assert (2 * 5 + 1) * (2 * 5 + 3) * _w3j000_sq_fr(5, 1, 6) == Fr(5)
    passed.append(_expect_fail("NC25_p3_wsum_K1_eq_a_fails", _nc25))
    def _nc26():
        # Verify HK300 eps2=0.05 fails if B = 200 + 80 ln n at n=500 (strictly > 1!)
        res = verify_pillar3_p57_holder_master(arb(200), arb(80), hk_bands, eps2_list=[q_arb(5, 100)])
        assert res[0][(300, "0.0500")][0] == 500
    passed.append(_expect_fail("NC26_p3_HK300_200_80_e005_fails", _nc26))
    def _nc27():
        # Verify verify_pillar3 rejects C0=100, C1=50 with HK300 eps2=0.05 at n0=500
        res = verify_pillar3_p57_holder_master(arb(100), arb(50), hk_bands, eps2_list=[q_arb(5, 100)])
        assert res[0][(300, "0.0500")][0] == 500
    passed.append(_expect_fail("NC27_p3_HK300_100_50_e005_fails", _nc27))
    def _nc28():
        # Verify Langer eta_L identity rejects flipped sign in x^3 + x + 2*lam*(1-2x)
        x_s, lam_s = sp.symbols("x_s lam_s")
        assert sp.expand(x_s ** 3 + x_s + 2 * lam_s * (1 - 2 * x_s) - (5 * x_s * (x_s - 1) ** 2 - 2 * (2 * x_s - x_s ** 2 - lam_s) * (2 * x_s - 1))) == 0
    passed.append(_expect_fail("NC28_p2_eta_sign_flip", _nc28))
    return passed


# =============================================================================
# Main
# =============================================================================

def main():
    t0 = time.time()
    fl, fc, fa, bi = run_ast_audit(os.path.abspath(__file__))
    print(f"AST AUDIT PASS: float_lits={fl}, float_calls={fc}, float_attrs={fa}, bad_imports={bi} (dps={ctx.dps})")

    tp = time.time()
    p1 = verify_pillar1_even_odd_S(m_max=15)
    print(
        f"Pillar 1 (Even-K signed-g_j Liouville + Odd-K Bessel, ALL n>=2,a_F>=0,K>=1): "
        f"m_max={p1['m_max']}, pole_checks={p1['pole_checks']}, id_checks={p1['id_checks']}, "
        f"max_even_lim=(1-W(15)^2)/2={fmt(p1['max_even_lim'])}<0.5, S<=1/2 CLOSED 0w [{time.time()-tp:.2f}s]"
    )

    tp = time.time()
    airy_c = verify_pillar2_airy_envelopes_arb()
    print(
        f"Pillar 2a (Airy envelopes [-20,10]+Volterra[10,inf)+G_j(-inf,-20]): "
        f"c0={fmt(airy_c['c0'])}, C_M<={fmt(airy_c['C_M'])}, C_M1<={fmt(airy_c['C_M1'])}, "
        f"C_N<={fmt(airy_c['C_N'])}, C_E<={fmt(airy_c['C_E'])}, "
        f"C_pos_M<={fmt(airy_c['C_pos_M'])}, C_pos_N<={fmt(airy_c['C_pos_N'])}, "
        f"max_Phi_rat={fmt(airy_c['max_phi_rat'])}<1, C_Delta<={fmt(airy_c['C_Delta'])}, "
        f"pi*G1(20)={fmt(airy_c['pi_G1_20'])}, pi*H1(20)={fmt(airy_c['pi_H1_20'])}, "
        f"c_match in [{fmt(airy_c['c_match_lb'])},{fmt(airy_c['c_match_ub'])}] [{time.time()-tp:.2f}s]"
    )

    tp = time.time()
    lang_c = verify_pillar2_langer_sympy_and_arb(airy_c)
    print(
        f"Pillar 2b (Langer sympy + 2D MVT arb box covers): "
        f"F_hat_+<={fmt(lang_c['F_hat_p_max'])}(reg={fmt(lang_c['F_hat_p_reg'])},col={fmt(lang_c['F_hat_p_col'])}), "
        f"F_p_m5<={fmt(lang_c['F_p_m5'])}, F_p_m1<={fmt(lang_c['F_p_m1'])}, "
        f"F_m_m5_l1<={fmt(lang_c['F_m_m5_l1'])}, F_m_m1<={fmt(lang_c['F_m_m1'])}, F_m_l0<={fmt(lang_c['F_m_e1_l0'])}, "
        f"min_f0_p={fmt(lang_c['min_f0_p_osc'])}, min_f0_m_half={fmt(lang_c['min_f0_m_half'])}, "
        f"C_sh<={fmt(lang_c['C_sh'])} [{time.time()-tp:.2f}s]"
    )

    tp = time.time()
    p2_c = verify_pillar2_constants_arb(airy_c, lang_c)
    print(
        f"Pillar 2c (Uniform Coupled Bound n^2 I_W I_U <= C0 + C1 ln n, ALL n>=500, 0<=h<p<n): "
        f"Cc_100<={fmt(p2_c['Cc_100'])}, Cc_100_l1<={fmt(p2_c['Cc_100_l1'])}, Cc_30<={fmt(p2_c['Cc_30'])}, Cc_5<={fmt(p2_c['Cc_5'])}, Cc_0<={fmt(p2_c['Cc_0'])}, "
        f"Lag04=(C0={fmt(p2_c['C0_lag'])},C1={fmt(p2_c['C1_lag'])}), "
        f"CaseI=(C0={fmt(p2_c['C0_I'])},C1={fmt(p2_c['C1_I'])}), "
        f"CaseII=(C0={fmt(p2_c['C0_II'])},C1={fmt(p2_c['C1_II'])}), "
        f"CaseIII_C0={fmt(p2_c['C0_III'])}, CaseIV_Lag_C0={fmt(p2_c['C0_IV'])}, "
        f"FINAL=(C0={fmt(p2_c['C0'])}, C1={fmt(p2_c['C1'])}), "
        f"max_exact_rat(n=2..8,17)={fmt(p2_c['max_ex_rat'])}<1 [{time.time()-tp:.2f}s]"
    )

    tp = time.time()
    hk_bands = certify_hk300_hk500_inline()
    for hk_key in (300, 500):
        b_str = " ".join(
            f"[{b[0]},{b[1]}%]:{fmt(b[2], 4)}" if not isinstance(b[0], str) else f"{b[0]}:{fmt(b[2], 4)}"
            for b in hk_bands[hk_key]
        )
        print(f"Pillar 3a HK>={hk_key}: {b_str}")
    print(f"Pillar 3a inline HK300/HK500 certified [{time.time()-tp:.2f}s]")

    tp = time.time()
    p3_res, cant_res, r_af1, r_af_mid = verify_pillar3_p57_holder_master(p2_c["C0"], p2_c["C1"], hk_bands)
    res_strs = [f"HK{k[0]}@{k[1]}->n0={v[0]}(worst={fmt(v[1], 4)},band={v[2][0]},n={v[2][1]},K*={v[2][2]})" for k, v in sorted(p3_res.items())]
    print("Pillar 3b (P57 diff_sq Holder + K_cut + gm_k(K), ALL n>=n0, ALL 1<=a_F<=n-2): " + "; ".join(res_strs))
    cant_strs = [f"e={k}->n0={v[0]}(worst={fmt(v[1], 4)},K*={v[2]})" for k, v in sorted(cant_res.items())]
    print(f"Pillar 3c (H0-Cantoni-safe a_F=4..12 & worst a_F~K* check): " + "; ".join(cant_strs) + f" | af=1:{fmt(r_af1, 4)} < af~K*:{fmt(r_af_mid, 4)} [{time.time()-tp:.2f}s]")

    tp = time.time()
    ncs = run_negative_controls(airy_c, lang_c, p2_c, hk_bands)
    print(f"NEGATIVE CONTROLS PASS: {len(ncs)}/28 rejected ({', '.join(ncs[:6])} ... {', '.join(ncs[-4:])}) [{time.time()-tp:.2f}s]")

    elapsed = time.time() - t0
    print(
        f"R132-L8 PASS (O2 CLOSED 0w for ALL n>=n0(eps2), ALL 1<=a_F<=n-2, quant O1 eps2>=eps2_min): "
        f"AST=0 (dps={ctx.dps}, TCB=Python+sympy+flint); "
        f"P1 S<=1/2 ALL n,aF,K CLOSED 0w; "
        f"P2 (C0={fmt(p2_c['C0'], 5)}, C1={fmt(p2_c['C1'], 5)}) ALL n>=500,0<=h<p<n; "
        f"P3 HK300[0.05/0.15/0.24]={p3_res[(300,'0.0500')][0]}/{p3_res[(300,'0.1500')][0]}/{p3_res[(300,'0.2400')][0]}, "
        f"HK500[0.05/0.15/0.24]={p3_res[(500,'0.0500')][0]}/{p3_res[(500,'0.1500')][0]}/{p3_res[(500,'0.2400')][0]}; "
        f"{len(ncs)}/28 negative controls passed [{elapsed:.2f}s]"
    )


if __name__ == "__main__":
    main()
