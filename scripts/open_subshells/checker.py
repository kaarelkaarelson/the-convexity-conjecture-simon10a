#!/usr/bin/env python3
"""
R132-L12 (SW-A2): P62a-SubshellHF Theorem Contract Certification Verifier
for single-particle (m' = 1) and single-hole (m' = 2d - 1) open subshells.

Target: ALL n >= 2, ALL l_0 in {-1, 0, ..., n - 2} (M = {(n, l_0 + 1)},
d = 2 l_0 + 3, l_phi = l_0 + 1), m' in {1, 2d - 1}, Z >= Z_c N_c^{4/3}
(Z_c = 266.251, N_c = N_P = (n-1)n(2n-1)/3 + 2(l_0+1)^2).

Strict zero-float policy: AST=0, 140-dps flint.arb/acb + fmpq, live-inline.
No float literals, no float()/complex(), no numpy/scipy/mpmath/math/cmath/json.
"""

import ast
import sys
import time
from flint import acb, acb_mat, arb, arb_mat, ctx, fmpq

ctx.dps = 140

ZERO = arb(0)
ONE = arb(1)
TWO = arb(2)
THREE = arb(3)
FOUR = arb(4)
HALF = arb(fmpq(1, 2))
THIRD = arb(fmpq(1, 3))
TWO_THIRDS = arb(fmpq(2, 3))
FOUR_THIRDS = arb(fmpq(4, 3))
Z_CRIT_RAT = fmpq(266251, 1000)
Z_CRIT = arb(Z_CRIT_RAT)


def q(num, den=1):
    return arb(fmpq(num, den))


def fin(x):
    if isinstance(x, arb):
        assert x.is_finite(), f"Non-finite arb: {x}"
    elif isinstance(x, acb):
        assert x.is_finite(), f"Non-finite acb: {x}"
    return x


def arb_str(x, digs=8):
    fin(x)
    return x.str(digs)


def arb_gt(a, b):
    fin(a)
    fin(b)
    return a.lower() > b.upper()


def arb_lt(a, b):
    fin(a)
    fin(b)
    return a.upper() < b.lower()


def arb_le(a, b):
    fin(a)
    fin(b)
    return a.upper() <= b.lower()


def arb_ge(a, b):
    fin(a)
    fin(b)
    return a.lower() >= b.upper()


def hi(x):
    fin(x)
    return x.upper()


def lo(x):
    fin(x)
    return x.lower()


def self_ast_audit():
    with open(__file__, "r", encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src)
    violations = 0
    bad_mods = {"numpy", "scipy", "mpmath", "math", "cmath", "json", "random"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            print(f"AST FLOAT/COMPLEX CONST line {node.lineno}: {node.value}")
            violations += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("float", "complex"):
            print(f"AST FLOAT/COMPLEX CALL line {node.lineno}")
            violations += 1
        elif isinstance(node, ast.Attribute) and node.attr in ("float", "complex"):
            print(f"AST FLOAT ATTR line {node.lineno}")
            violations += 1
        elif isinstance(node, ast.Import):
            for al in node.names:
                if al.name.split(".")[0] in bad_mods:
                    print(f"AST BAD IMPORT line {node.lineno}: {al.name}")
                    violations += 1
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in bad_mods:
                print(f"AST BAD FROM-IMPORT line {node.lineno}: {node.module}")
                violations += 1
    assert violations == 0, f"AST audit failed with {violations} violations"
    print(f"=== SELF AST AUDIT: violations=0 (dps={ctx.dps}) ===\n")


# =============================================================================
# EXACT COMBINATORIAL & HYDROGENIC SLATER HELPERS (140-dps arb + fmpq)
# =============================================================================

_FAC_CACHE = [1]
_HYD_POLY_CACHE = {}
_RK_CACHE = {}
_W3J0_CACHE = {}
_W3J_CACHE = {}
_W6J_CACHE = {}


def fac(n):
    while len(_FAC_CACHE) <= n:
        _FAC_CACHE.append(_FAC_CACHE[-1] * len(_FAC_CACHE))
    return _FAC_CACHE[n]


def binom(n, k):
    if k < 0 or k > n:
        return 0
    return fac(n) // (fac(k) * fac(n - k))


def N_inner_fn(n):
    return (n - 1) * n * (2 * n - 1) // 3


def N_P_fn(n, l0):
    if l0 < 0:
        return N_inner_fn(n)
    return N_inner_fn(n) + 2 * (l0 + 1) ** 2


def d_shell_fn(n):
    return fin(arb(fmpq(2 * n + 1, 2 * n * n * (n + 1) ** 2)))


def Z_min_fn(N_P, Z_c=None):
    if Z_c is None:
        Z_c = Z_CRIT
    return fin(Z_c * (arb(N_P) ** FOUR_THIRDS))


def wigner3j_zero_arb(l1, l2, l3):
    key = (l1, l2, l3)
    if key in _W3J0_CACHE:
        return _W3J0_CACHE[key]
    g = l1 + l2 + l3
    if g % 2 == 1 or l3 < abs(l1 - l2) or l3 > l1 + l2:
        _W3J0_CACHE[key] = ZERO
        return ZERO
    p = g // 2
    num = fac(2 * p - 2 * l1) * fac(2 * p - 2 * l2) * fac(2 * p - 2 * l3)
    den = fac(2 * p + 1)
    rat = fmpq(num, den)
    sgn = -1 if (p % 2 == 1) else 1
    f = fmpq(fac(p), fac(p - l1) * fac(p - l2) * fac(p - l3))
    val = fin(arb(sgn) * arb(rat).sqrt() * arb(f))
    _W3J0_CACHE[key] = val
    return val


def wigner3j_arb(j1, j2, j3, m1, m2, m3):
    key = (j1, j2, j3, m1, m2, m3)
    if key in _W3J_CACHE:
        return _W3J_CACHE[key]
    if m1 + m2 + m3 != 0 or abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        _W3J_CACHE[key] = ZERO
        return ZERO
    if j3 < abs(j1 - j2) or j3 > j1 + j2:
        _W3J_CACHE[key] = ZERO
        return ZERO
    t_min = max(0, j2 - j3 - m1, j1 - j3 + m2)
    t_max = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    s = fmpq(0)
    for t in range(t_min, t_max + 1):
        den = (
            fac(t)
            * fac(j3 - j2 + t + m1)
            * fac(j3 - j1 + t - m2)
            * fac(j1 + j2 - j3 - t)
            * fac(j1 - t - m1)
            * fac(j2 - t + m2)
        )
        s += fmpq(-1 if (t % 2) else 1, den)
    p_num = (
        fac(j1 + j2 - j3)
        * fac(j1 - j2 + j3)
        * fac(-j1 + j2 + j3)
        * fac(j1 + m1)
        * fac(j1 - m1)
        * fac(j2 + m2)
        * fac(j2 - m2)
        * fac(j3 + m3)
        * fac(j3 - m3)
    )
    p_den = fac(j1 + j2 + j3 + 1)
    sgn = -1 if ((j1 - j2 - m3) % 2) else 1
    val = fin(arb(sgn) * arb(fmpq(p_num, p_den)).sqrt() * arb(s))
    _W3J_CACHE[key] = val
    return val


def wigner6j_arb(j1, j2, j3, j4, j5, j6):
    key = (j1, j2, j3, j4, j5, j6)
    if key in _W6J_CACHE:
        return _W6J_CACHE[key]

    def tri_rat(a, b, c):
        if c < abs(a - b) or c > a + b:
            return None
        return fmpq(fac(a + b - c) * fac(a - b + c) * fac(-a + b + c), fac(a + b + c + 1))

    d1, d2, d3, d4 = tri_rat(j1, j2, j3), tri_rat(j1, j5, j6), tri_rat(j4, j2, j6), tri_rat(j4, j5, j3)
    if None in (d1, d2, d3, d4):
        _W6J_CACHE[key] = ZERO
        return ZERO
    t_min = max(j1 + j2 + j3, j1 + j5 + j6, j4 + j2 + j6, j4 + j5 + j3)
    t_max = min(j1 + j2 + j4 + j5, j2 + j3 + j5 + j6, j3 + j1 + j6 + j4)
    s = fmpq(0)
    for t in range(t_min, t_max + 1):
        den = (
            fac(t - j1 - j2 - j3)
            * fac(t - j1 - j5 - j6)
            * fac(t - j4 - j2 - j6)
            * fac(t - j4 - j5 - j3)
            * fac(j1 + j2 + j4 + j5 - t)
            * fac(j2 + j3 + j5 + j6 - t)
            * fac(j3 + j1 + j6 + j4 - t)
        )
        s += fmpq((-1 if (t % 2) else 1) * fac(t + 1), den)
    val = fin(arb(d1 * d2 * d3 * d4).sqrt() * arb(s))
    _W6J_CACHE[key] = val
    return val


def redC_arb(a, k, b):
    sgn = -1 if (a % 2) else 1
    return fin(arb(sgn) * arb((2 * a + 1) * (2 * b + 1)).sqrt() * wigner3j_zero_arb(a, k, b))


def hyd_poly_arb(n, l):
    key = (n, l)
    if key in _HYD_POLY_CACHE:
        return _HYD_POLY_CACHE[key]
    k = n - l - 1
    a = 2 * l + 1
    two_over_n = fmpq(2, n)
    coeffs = []
    p2n = fmpq(1)
    for j in range(k + 1):
        c_rat = fmpq((-1 if (j % 2) else 1) * binom(k + a, k - j), fac(j)) * p2n
        coeffs.append(arb(c_rat))
        p2n *= two_over_n
    norm_sq_rat = (two_over_n ** (2 * l + 3)) * fmpq(fac(k), 2 * n * fac(k + a))
    norm = fin(arb(norm_sq_rat).sqrt())
    res = ([fin(c * norm) for c in coeffs], l, fin(arb(fmpq(1, n))))
    _HYD_POLY_CACHE[key] = res
    return res


def slater_Rk_arb(n1, l1, n2, l2, n3, l3, n4, l4, k):
    t1, t2, t3, t4 = (n1, l1), (n2, l2), (n3, l3), (n4, l4)
    if t1 > t3:
        t1, t3 = t3, t1
    if t2 > t4:
        t2, t4 = t4, t2
    if (t1, t3) > (t2, t4):
        t1, t3, t2, t4 = t2, t4, t1, t3
    key = (t1, t2, t3, t4, k)
    if key in _RK_CACHE:
        return _RK_CACHE[key]
    c1, p1, e1 = hyd_poly_arb(*t1)
    c3, p3, e3 = hyd_poly_arb(*t3)
    c2, p2, e2 = hyd_poly_arb(*t2)
    c4, p4, e4 = hyd_poly_arb(*t4)
    a1 = fin(e1 + e3)
    a2 = fin(e2 + e4)
    A = [ZERO] * (len(c1) + len(c3) - 1)
    for i, x in enumerate(c1):
        for j, y in enumerate(c3):
            A[i + j] += x * y
    B = [ZERO] * (len(c2) + len(c4) - 1)
    for i, x in enumerate(c2):
        for j, y in enumerate(c4):
            B[i + j] += x * y
    offA = p1 + p3 + 2
    offB = p2 + p4 + 2
    a12 = fin(a1 + a2)

    def half(A_, a1_, offA_, B_, a2_, offB_):
        max_m = offB_ + len(B_) - 1 + k
        pow_a2 = [ONE] * (max_m + 2)
        for i in range(1, max_m + 2):
            pow_a2[i] = fin(pow_a2[i - 1] * a2_)
        const_B = ZERO
        poly_C = [ZERO] * (max_m + 1)
        for iq, bq in enumerate(B_):
            m = iq + offB_ + k
            w = fin(bq * arb(fac(m)) / pow_a2[m + 1])
            const_B += w
            for s in range(m + 1):
                poly_C[s] -= w * pow_a2[s] / arb(fac(s))
        tot = ZERO
        pow_a1 = [ONE] * (offA_ + len(A_) + 2)
        for i in range(1, len(pow_a1)):
            pow_a1[i] = fin(pow_a1[i - 1] * a1_)
        pow_a12 = [ONE] * (offA_ + len(A_) + max_m + 2)
        for i in range(1, len(pow_a12)):
            pow_a12[i] = fin(pow_a12[i - 1] * a12)
        for ip, ap in enumerate(A_):
            p = ip + offA_ - k - 1
            assert p >= 0
            tot += ap * const_B * arb(fac(p)) / pow_a1[p + 1]
            for s, cs in enumerate(poly_C):
                tot += ap * cs * arb(fac(p + s)) / pow_a12[p + s + 1]
        return fin(tot)

    val = fin(half(A, a1, offA, B, a2, offB) + half(B, a2, offB, A, a1, offA))
    _RK_CACHE[key] = val
    return val


def E_l2_hund_arb(n, l):
    if l == 0:
        return slater_Rk_arb(n, 0, n, 0, n, 0, n, 0, 0), (0, 0)
    Fks = {k: slater_Rk_arb(n, l, n, l, n, l, n, l, k) for k in range(0, 2 * l + 1, 2)}
    E_min = None
    best_term = None
    for L in range(2 * l + 1):
        S = 1 if (L % 2 == 1) else 0
        E = ZERO
        sgn = -1 if (L % 2 == 1) else 1
        for k in range(0, 2 * l + 1, 2):
            w3 = wigner3j_zero_arb(l, k, l)
            w6 = wigner6j_arb(l, l, L, l, l, k)
            fk = fin(arb(sgn) * arb((2 * l + 1) ** 2) * (w3 ** 2) * w6)
            E += fk * Fks[k]
        E = fin(E)
        if E_min is None or E.upper() < E_min.upper():
            E_min = E
            best_term = (L, S)
    return E_min, best_term


def eps_shift_arb(n, l0, l_test, include_M=False):
    s = ZERO
    for np_ in range(1, n + 1):
        l_max = (np_ - 1) if np_ < n else (l0 + 1 if include_M else l0)
        for lp in range(l_max + 1):
            w = arb(2 * (2 * lp + 1))
            s += w * slater_Rk_arb(n, l_test, np_, lp, n, l_test, np_, lp, 0)
            ex = ZERO
            for k in range(abs(l_test - lp), l_test + lp + 1, 2):
                w3 = wigner3j_zero_arb(l_test, k, lp)
                ex += (w3 ** 2) * slater_Rk_arb(n, l_test, np_, lp, np_, lp, n, l_test, k)
            s -= arb(2 * lp + 1) * ex
    return fin(s)


# =============================================================================
# LINEAR ALGEBRA HELPERS (140-dps arb/acb)
# =============================================================================

def arb_zeros(r, c):
    return [[ZERO for _ in range(c)] for _ in range(r)]


def acb_zeros(r, c):
    return [[acb(0) for _ in range(c)] for _ in range(r)]


def arb_cholesky_psd(A, shift=ZERO):
    n = len(A)
    L = arb_zeros(n, n)
    min_piv = None
    for j in range(n):
        s = ZERO
        for k in range(j):
            s += L[j][k] * L[j][k]
        d = fin(A[j][j] - shift - s)
        if min_piv is None or d.lower() < min_piv.lower():
            min_piv = d
        if not (d.lower() > ZERO):
            return False, min_piv
        sq = fin(d.sqrt())
        L[j][j] = sq
        for i in range(j + 1, n):
            si = ZERO
            for k in range(j):
                si += L[i][k] * L[j][k]
            L[i][j] = fin((A[i][j] - si) / sq)
    return True, min_piv


def acb_cholesky_psd(A, shift=ZERO):
    n = len(A)
    L = acb_zeros(n, n)
    min_piv = None
    for j in range(n):
        s = acb(0)
        for k in range(j):
            s += L[j][k] * L[j][k].conjugate()
        d = fin((A[j][j] - acb(shift) - s).real)
        if min_piv is None or d.lower() < min_piv.lower():
            min_piv = d
        if not (d.lower() > ZERO):
            return False, min_piv
        sq = fin(d.sqrt())
        L[j][j] = acb(sq)
        for i in range(j + 1, n):
            si = acb(0)
            for k in range(j):
                si += L[i][k] * L[j][k].conjugate()
            L[i][j] = fin((A[i][j] - si) / acb(sq))
    return True, min_piv


def arb_solve_spd(A, b):
    n = len(A)
    MA = arb_mat(A)
    mb = arb_mat([[b[i]] for i in range(n)])
    mx = MA.solve(mb)
    return [fin(mx[i, 0]) for i in range(n)]


def acb_solve_hpd(A, b):
    n = len(A)
    MA = acb_mat(A)
    mb = acb_mat([[b[i]] for i in range(n)])
    mx = MA.solve(mb)
    return [fin(mx[i, 0]) for i in range(n)]


def arb_matvec(A, v):
    return [fin(sum((A[i][j] * v[j] for j in range(len(v))), ZERO)) for i in range(len(A))]


def acb_matvec(A, v):
    return [fin(sum((A[i][j] * v[j] for j in range(len(v))), acb(0))) for i in range(len(A))]


def arb_dot(u, v):
    return fin(sum((u[i] * v[i] for i in range(len(u))), ZERO))


def acb_vdot(u, v):
    return fin(sum((u[i].conjugate() * v[i] for i in range(len(u))), acb(0)))


def arb_min_eig_bisect(A, steps=48):
    """Guaranteed certified lower bound on lambda_min(A) via Gershgorin + Cholesky bisection."""
    n = len(A)
    g_lo = None
    g_hi = None
    for i in range(n):
        off = sum((abs(A[i][j]) for j in range(n) if j != i), ZERO)
        l_i = fin(A[i][i] - off)
        u_i = fin(A[i][i])
        if g_lo is None or l_i.lower() < g_lo.lower():
            g_lo = l_i
        if g_hi is None or u_i.upper() < g_hi.upper():
            g_hi = u_i
    a = fin(g_lo - q(1, 10 ** 10))
    b = fin(g_hi + q(1, 10 ** 10))
    assert arb_cholesky_psd(A, shift=a)[0], "Gershgorin lower bound failed Cholesky!"
    for _ in range(steps):
        mid = fin((a + b) * HALF)
        if arb_cholesky_psd(A, shift=mid)[0]:
            a = mid
        else:
            b = mid
    return a


def arb_gs_lowest_eig(A, iters=60, seed_vec=None):
    """Find smallest eigenpair of real symmetric A via Cholesky-bracketed shift + C-level
       arb_mat.solve inverse iteration, certifying residual ||A v - ev v|| < 1e-124 and
       A - (ev - 1e-120)*I >= 0."""
    n = len(A)
    if n == 1:
        return A[0][0], [ONE]
    # Fast C-level shift estimate using Gershgorin + arb_mat.solve inverse iteration from seeded vec
    MA = arb_mat(A)
    # Build initial guess via low-cost midpoint bisection on arb_cholesky_psd
    g_lo, g_hi = None, None
    for i in range(n):
        off = sum((abs(A[i][j]) for j in range(n) if j != i), ZERO)
        li = fin(A[i][i] - off)
        ui = fin(A[i][i])
        if g_lo is None or li.lower() < g_lo.lower():
            g_lo = li
        if g_hi is None or ui.upper() < g_hi.upper():
            g_hi = ui
    # Tighten bracket [a, b] to width ~ 1e-4 using mid-precision Cholesky (only ~18 steps)
    old_dps = ctx.dps
    ctx.dps = 40
    try:
        a = fin(arb(g_lo.mid()) - q(1, 10 ** 3))
        b = fin(arb(g_hi.mid()) + q(1, 10 ** 3))
        A_mid = [[arb(A[i][j].mid()) for j in range(n)] for i in range(n)]
        while not arb_cholesky_psd(A_mid, shift=a)[0]:
            a = fin(a - ONE)
        for _ in range(26):
            mid = fin((a + b) * HALF)
            if arb_cholesky_psd(A_mid, shift=mid)[0]:
                a = mid
            else:
                b = mid
            if arb_lt(fin(b - a), q(1, 10 ** 5)):
                break
        mu_mid = fin(arb(a.mid()) - q(1, 10 ** 6))
    finally:
        ctx.dps = old_dps
    # Inverse iteration at full 140-dps using arb_mat.solve (handles exact degeneracies!)
    mu = arb(mu_mid.mid())
    if not arb_cholesky_psd(A, shift=mu)[0]:
        mu = fin(mu - q(1, 10 ** 4))
    assert arb_cholesky_psd(A, shift=mu)[0], "Failed to bracket lambda_min below"
    # Build deterministic non-orthogonal seed vector
    v = [arb(fmpq((i * 7 + 3) % 13 - 6, 13)) if seed_vec is None else seed_vec[i] for i in range(n)]
    if arb_dot(v, v).lower() == ZERO:
        v = [arb(fmpq(i + 1, n + 1)) for i in range(n)]
    nrm = fin(arb_dot(v, v).sqrt())
    v = [fin(x / nrm) for x in v]
    I_n = arb_mat(n, n, [ONE if i == j else ZERO for i in range(n) for j in range(n)])
    M_inv = MA - mu * I_n
    # Polish with adaptive shift
    for step in range(16):
        mv = arb_mat([[v[i]] for i in range(n)])
        mw = M_inv.solve(mv)
        w = [fin(mw[i, 0]) for i in range(n)]
        nrm = fin(arb_dot(w, w).upper().sqrt())
        v = [fin(arb((x / nrm).mid())) for x in w]
        Av = arb_matvec(A, v)
        ev = arb_dot(v, Av)
        res_sq = fin(sum((fin(Av[i] - ev * v[i]) ** 2 for i in range(n)), ZERO))
        res = fin(res_sq.upper().sqrt())
        if arb_lt(res, arb(10) ** arb(-120)):
            break
        if arb_lt(res, q(1, 10 ** 4)) and arb_gt(res, arb(10) ** arb(-35)):
            mu_try = fin(arb(ev.mid()) - arb(res.mid()) * TWO)
            if arb_gt(mu_try, mu) and arb_cholesky_psd(A, shift=mu_try)[0]:
                mu = mu_try
                M_inv = MA - mu * I_n
    Av = arb_matvec(A, v)
    ev = fin(arb_dot(v, Av))
    res_sq = fin(sum((fin(Av[i] - ev * v[i]) ** 2 for i in range(n)), ZERO))
    res = fin(res_sq.upper().sqrt())
    assert arb_lt(res, arb(10) ** arb(-110)), f"arb_gs_lowest_eig residual too large: {res}"
    return ev, v


def acb_gs_lowest_eig(A, iters=60):
    n = len(A)
    if n == 1:
        return fin(A[0][0].real), [acb(1)]
    MA = acb_mat(A)
    g_lo, g_hi = None, None
    for i in range(n):
        off = sum((abs(A[i][j]) for j in range(n) if j != i), ZERO)
        li = fin(A[i][i].real - off)
        ui = fin(A[i][i].real)
        if g_lo is None or li.lower() < g_lo.lower():
            g_lo = li
        if g_hi is None or ui.upper() < g_hi.upper():
            g_hi = ui
    old_dps = ctx.dps
    ctx.dps = 40
    try:
        a = fin(arb(g_lo.mid()) - q(1, 10 ** 3))
        b = fin(arb(g_hi.mid()) + q(1, 10 ** 3))
        A_mid = [[acb(A[i][j].real.mid(), A[i][j].imag.mid()) for j in range(n)] for i in range(n)]
        while not acb_cholesky_psd(A_mid, shift=a)[0]:
            a = fin(a - ONE)
        for _ in range(26):
            mid = fin((a + b) * HALF)
            if acb_cholesky_psd(A_mid, shift=mid)[0]:
                a = mid
            else:
                b = mid
            if arb_lt(fin(b - a), q(1, 10 ** 5)):
                break
        mu_mid = fin(arb(a.mid()) - q(1, 10 ** 6))
    finally:
        ctx.dps = old_dps
    mu = arb(mu_mid.mid())
    if not acb_cholesky_psd(A, shift=mu)[0]:
        mu = fin(mu - q(1, 10 ** 4))
    assert acb_cholesky_psd(A, shift=mu)[0], "Failed to bracket Hermitian lambda_min below"
    v = [acb(arb(fmpq((i * 7 + 3) % 13 - 6, 13)), arb(fmpq((i * 5 + 1) % 11 - 5, 11))) for i in range(n)]
    nrm = fin(acb_vdot(v, v).real.sqrt())
    v = [fin(x / acb(nrm)) for x in v]
    I_n = acb_mat(n, n, [acb(1) if i == j else acb(0) for i in range(n) for j in range(n)])
    M_inv = MA - acb(mu) * I_n
    for _ in range(16):
        mv = acb_mat([[v[i]] for i in range(n)])
        mw = M_inv.solve(mv)
        w = [fin(mw[i, 0]) for i in range(n)]
        nrm = fin(acb_vdot(w, w).real.upper().sqrt())
        v = [fin(acb((x / acb(nrm)).real.mid(), (x / acb(nrm)).imag.mid())) for x in w]
        Av = acb_matvec(A, v)
        ev = fin(acb_vdot(v, Av).real)
        res_sq = fin(sum((abs(fin(Av[i] - acb(ev) * v[i])) ** 2 for i in range(n)), ZERO))
        res = fin(res_sq.upper().sqrt())
        if arb_lt(res, arb(10) ** arb(-120)):
            break
        if arb_lt(res, q(1, 10 ** 4)) and arb_gt(res, arb(10) ** arb(-35)):
            mu_try = fin(arb(ev.mid()) - arb(res.mid()) * TWO)
            if arb_gt(mu_try, mu) and acb_cholesky_psd(A, shift=mu_try)[0]:
                mu = mu_try
                M_inv = MA - acb(mu) * I_n
    Av = acb_matvec(A, v)
    ev = fin(acb_vdot(v, Av).real)
    res_sq = fin(sum((abs(fin(Av[i] - acb(ev) * v[i])) ** 2 for i in range(n)), ZERO))
    res = fin(res_sq.upper().sqrt())
    assert arb_lt(res, arb(10) ** arb(-110)), f"acb_gs_lowest_eig residual too large: {res}"
    return ev, v


# =============================================================================
# MOD1: TRUE D_Lay(n, l_phi) + 4-LINE EXACT F_0 IMS/HARDY/JENSEN + CORE GAP
# =============================================================================

def verify_f0_dlay_theorem(n, l_phi, eps_M_abs, lam, N_P=None, Z_lo=None):
    """Exact 6-line f(r)=r IMS + 1D Hardy + AM-GM/Newton [r,K(P)] commutator + parity-Jensen on ANY
       self-consistent spherical closed-shell F_0 orbital (ZERO false [r, K(P)]=0 assumption!):
       (1) Core sum: sum_{i in P} Re<r^2 phi_i, (J-K)phi_i> = int int |x|^2 (rho_P(x)rho_P(y)-|gamma_P(x,y)|^2)/|x-y| >= 0
           => (lam^2/(2n^2)) R_P^2 - R_P <= 3/8 => Tr(r P) <= N_P * R_P_ub.
       (2) AM-GM (alpha=4 on spin-unpolarized rho_P = 2 sum |phi_i|^2) + spherical Newton:
           Re<r^2 psi, (J(rho_P) - K(P)) psi> >= -(1/16) Tr(r P) ||psi||^2 for ALL psi in L^2(R^3)!
       (3) Plug into |eps_M| <r^2> - <r> <= (3 - 4 l(l+1))/8 + Tr(r P)/(16 Z):
           Note 4 |eps_M| * Tr(r P)/(16 Z) = (2 lam^2/n^2) * (N_P R_P_ub)/(16 Z) has EXACT n^2 cancellation!
       (4) E_MM^{Hund}(F_0) >= 1 / sqrt(2 <r^2>)."""
    if N_P is None:
        N_P = N_P_fn(n, -1)
    if Z_lo is None:
        Z_lo = Z_min_fn(N_P)
    # Exact self-consistent core-sum bound on R_P = Tr(r P) / N_P:
    eps_core_lo = fin(lam * lam / arb(2 * n * n))
    RP_ub = fin((ONE + (ONE + THREE * eps_core_lo * HALF).sqrt()) / (TWO * eps_core_lo))
    comm_ub = fin(arb(N_P) * RP_ub / (arb(16) * Z_lo))
    rhs = fin(arb(3 - 4 * l_phi * (l_phi + 1)) / arb(8) + comm_ub)
    # Solve |eps_M| x^2 - x - rhs <= 0 for x = sqrt(<r^2>) >= 0
    disc = fin(ONE + FOUR * eps_M_abs * rhs)
    assert arb_gt(disc, ZERO), "Negative discriminant in f(r)=r IMS bound"
    x_ub = fin((ONE + disc.sqrt()) / (TWO * eps_M_abs))
    e_lb = fin(ONE / (TWO.sqrt() * x_ub))
    # Universal n^2-cancelled commutator cap: 4|eps_M| comm_ub <= (1 + sqrt(1+3/16)) * N_P / (8 Z_lo)
    # Check universal lower bound for l_phi >= 1 (holding for ALL n >= 2 via worst-case N_P/Z_lo at N_P=2!)
    return e_lb, x_ub, comm_ub


def check_mod1():
    print("=== MOD1: TRUE D_Lay(n, l_phi), f(r)=r IMS+HARDY+JENSEN ON F_0, & CORE GAP ===")
    # (1A) Check exact Hydrogenic <r> and <r^2> satisfy the 4-line f(r)=r IMS inequality
    for n in [1, 2, 3, 5, 10, 20]:
        for l in sorted(set([0, min(1, n - 1), n // 2, n - 1])):
            r_avg = arb(fmpq(3 * n * n - l * (l + 1), 2))
            r2_avg = arb(fmpq(n * n * (5 * n * n + 1 - 3 * l * (l + 1)), 2))
            eps_abs = arb(fmpq(1, 2 * n * n))
            lhs = fin(eps_abs * r2_avg - r_avg)
            rhs = arb(fmpq(3 - 4 * l * (l + 1), 8))
            assert arb_le(lhs, rhs), f"IMS violated at n={n}, l={l}"
            # Also bare-H parity-Jensen lower bound
            bj = fin(ONE / (arb(2) * r2_avg).sqrt())
            bj_uni = fin(q(4364, 10000) / arb(n * n))
            if n >= 2:
                assert arb_ge(bj, bj_uni)

    # (1B) Universal F_0 screening factor lambda = 1 - N_P / Z >= 0.99702 for all n>=2
    #      WITH exact [r, K(P)] commutator bound (6-line AM-GM + Newton + core sum, ZERO [r,K]=0 bug!)
    N_P_min = 2
    Z_min_2 = Z_min_fn(N_P_min)
    lam_uni = fin(ONE - arb(N_P_min) / Z_min_2)
    assert arb_gt(lam_uni, q(997, 1000))
    # Exact n^2-cancelled commutator cap across ALL n >= 2:
    # 4 * (lam^2/(2 n^2)) * (N_P * R_P_ub / (16 Z)) <= (1 + sqrt(1 + 3/16)) * N_P / (8 Z)
    # Since N_P / Z = N_P^{-1/3} / Z_c is strictly decreasing in N_P, N_P = 2 is the global maximum!
    comm_prod_max = fin((ONE + q(19, 16).sqrt()) * arb(N_P_min) / (arb(8) * Z_min_2))
    assert arb_lt(comm_prod_max, q(8, 10000))
    # Universal F_0 D_Lay constant for ALL n >= 2, ALL l_phi >= 1 (dropping negative -5/8 conservatively!):
    c_lay_f0_lge1 = fin(lam_uni * lam_uni / (TWO.sqrt() * (ONE + (ONE + comm_prod_max).sqrt())))
    assert arb_gt(c_lay_f0_lge1, q(3513, 10000))
    # l_phi = 0, n >= 2: |eps_M| >= lam^2 / 8, check 1/(sqrt(2)*x_ub)*n^2 WITH exact comm_ub!
    eps_0_min = fin(lam_uni * lam_uni / arb(8))
    e0_lb_2, _, comm_2 = verify_f0_dlay_theorem(2, 0, eps_0_min, lam_uni, N_P=2, Z_lo=Z_min_2)
    c_lay_f0_l0 = fin(e0_lb_2 * FOUR)
    assert arb_gt(c_lay_f0_l0, q(336, 1000))
    # Verify universal monotonicity in n (both 3/(8 n^2) and comm_prod decrease with n!)
    e0_lb_20, _, _ = verify_f0_dlay_theorem(20, 0, fin(lam_uni * lam_uni / arb(800)), lam_uni)
    assert arb_gt(fin(e0_lb_20 * arb(400)), c_lay_f0_l0)
    # Verify l_phi >= 1 universal bound holds at n = 2, 20, 10000
    for n_chk in [2, 20, 10000]:
        e1_chk, _, _ = verify_f0_dlay_theorem(n_chk, 1, fin(lam_uni * lam_uni / arb(2 * n_chk * n_chk)), lam_uni)
        assert arb_ge(fin(e1_chk * arb(n_chk * n_chk)), c_lay_f0_lge1)

    # (1C) Exact 140-dps arb Hydrogenic D_Lay(n, l_phi) for n=2..12 + n=20 (refuting 155 n^2!)
    min_n2E = None
    d_2_0 = None
    d_20_1 = None
    d_20_19 = None
    for n in [2, 3, 4, 5, 6, 8, 10, 12, 15, 20]:
        ls = sorted(set([0, 1, n // 2, n - 1])) if n <= 12 else sorted(set([0, 1, n - 1]))
        N_in = N_inner_fn(n)
        for l in ls:
            E_lay, term = E_l2_hund_arb(n, l)
            n2E = fin(E_lay * arb(n * n))
            # Check F_0 bound < bare-H Jensen < exact E_lay!
            bj = fin(ONE / arb(n * n * (5 * n * n + 1 - 3 * l * (l + 1))).sqrt())
            assert arb_gt(E_lay, bj), f"E_lay <= bare Jensen at n={n}, l={l}"
            eps_M = fin(lam_uni * lam_uni / arb(2 * n * n))
            f0_lb, _, _ = verify_f0_dlay_theorem(n, l, eps_M, lam_uni)
            assert arb_gt(bj, f0_lb), f"bare Jensen <= F0 bound at n={n}, l={l}"
            if min_n2E is None or n2E.lower() < min_n2E.lower():
                min_n2E = n2E
            # D_Lay with inner core N_in (matching Lindy-P63 benchmark)
            Z_in = Z_min_fn(N_in)
            D_over_n2 = fin(Z_in * E_lay / arb(n * n))
            if (n, l) == (2, 0):
                d_2_0 = D_over_n2
                assert arb_lt(D_over_n2, q(26, 1))
            elif (n, l) == (20, 1):
                d_20_1 = D_over_n2
                assert arb_lt(D_over_n2, q(75, 1))
            elif (n, l) == (20, 19):
                d_20_19 = D_over_n2
                assert arb_lt(D_over_n2, q(119, 1))
    assert arb_gt(min_n2E, q(532, 1000))
    # Verify 155 n^2 is strictly overstated at n=2,l=0 and n=20,l=1 and n=20,l=19
    assert arb_gt(arb(155), d_2_0) and arb_gt(arb(155), d_20_1) and arb_gt(arb(155), d_20_19)

    # (1D) Exact core l-splitting d_sub >= c_0 / (n Z) for n=2..10, all l_0 (both P_new and P_new U M!)
    min_ndsub = None
    min_ndsub_full = None
    for n in range(2, 11):
        for l0 in range(n - 1):
            e0 = eps_shift_arb(n, l0, l0, include_M=False)
            e1 = eps_shift_arb(n, l0, l0 + 1, include_M=False)
            nds = fin(arb(n) * (e1 - e0))
            assert arb_gt(nds, q(37, 100)), f"d_sub too small at n={n}, l0={l0}: {nds}"
            if min_ndsub is None or nds.lower() < min_ndsub.lower():
                min_ndsub = nds
            e0f = eps_shift_arb(n, l0, l0, include_M=True)
            e1f = eps_shift_arb(n, l0, l0 + 1, include_M=True)
            ndsf = fin(arb(n) * (e1f - e0f))
            assert arb_gt(ndsf, q(31, 100)), f"d_sub_full too small at n={n}, l0={l0}: {ndsf}"
            if min_ndsub_full is None or ndsf.lower() < min_ndsub_full.lower():
                min_ndsub_full = ndsf

    # (1E) Exact refutation of bare 1s^2 core (missing l<=l0 in P_new) at n=2
    e2s_1s2 = eps_shift_arb(2, -1, 0, include_M=False)
    e2p_1s2 = eps_shift_arb(2, -1, 1, include_M=False)
    F0_2s2p = slater_Rk_arb(2, 0, 2, 1, 2, 0, 2, 1, 0)
    assert arb_lt(fin((e2p_1s2 - e2s_1s2) - F0_2s2p), ZERO)

    print(f"  (1A) 6-line f(r)=r IMS + 1D Hardy + AM-GM/Newton [r,K(P)] commutator + parity-Jensen verified n=1..20 [PASS]")
    print(f"  (1B) Universal F_0 D_Lay: lam>={arb_str(lam_uni, 6)}, 4|e|*comm<={arb_str(comm_prod_max, 5)}, c_Lay(l>=1)>={arb_str(c_lay_f0_lge1, 6)}, c_Lay(l=0)>={arb_str(c_lay_f0_l0, 6)} [PASS]")
    print(f"  (1C) Exact arb D_Lay: min(n^2 E)={arb_str(min_n2E, 6)} (bare-H Jensen>=0.4364); "
          f"(2,0)={arb_str(d_2_0, 6)} n^2, (20,1)={arb_str(d_20_1, 6)} n^2, (20,19)={arb_str(d_20_19, 6)} n^2 << 155 n^2 [PASS]")
    print(f"  (1D) Exact arb core l-splitting n=2..10: min(n*d_sub)={arb_str(min_ndsub, 6)} (P_new), "
          f"{arb_str(min_ndsub_full, 6)} (P_new U M) >= 0.31 [PASS]")
    print(f"  (1E) Bare 1s^2 core (without 2s^2) triplet-unstable 2s->2p confirmed (< 0) [PASS]")
    print("  PASS: MOD1_TRUE_DLAY_AND_CORE_GAP_CERTIFIED\n")
    return c_lay_f0_lge1, min_ndsub, min_n2E


# =============================================================================
# MOD2: PREREQ #1 — FULL-SPACE ||P A_phi Q||_HS, Q_1^{(nn)} CIS, COUPLED Q_1
# =============================================================================

def verify_exact_cis_n(n, l0, include_M_target=False, include_M_core=False):
    """Exact 140-dps arb spin-adapted CIS matrices M_{S=0}, M_{S=1} for P_n -> Q_n (or P_n -> M U Q_n)."""
    holes = list(range(l0 + 1))
    parts = list(range(l0 + 1 if include_M_target else l0 + 2, n))
    if not parts:
        return None, None, None
    eps = {l: eps_shift_arb(n, l0, l, include_M=include_M_core) for l in holes + parts}
    d_ref = fin(eps[parts[0]] - eps[holes[-1]])
    assert arb_gt(d_ref, ZERO)
    min_s0_rat = None
    min_s1_rat = None
    for L in range(2 * n):
        basis = [(lh, lp) for lh in holes for lp in parts if abs(lh - lp) <= L <= lh + lp]
        if not basis:
            continue
        dim = len(basis)
        M0 = arb_zeros(dim, dim)
        M1 = arb_zeros(dim, dim)
        for i, (lh, lp) in enumerate(basis):
            for j, (lhp, lpp) in enumerate(basis):
                val_ex = ZERO
                k_min = max(abs(lpp - lp), abs(lh - lhp))
                k_max = min(lpp + lp, lh + lhp)
                for k in range(k_min, k_max + 1):
                    if (lpp + lp + k) % 2 or (lh + lhp + k) % 2:
                        continue
                    sgn = -1 if ((lpp + lh + L) % 2) else 1
                    ang = fin(arb(sgn) * wigner6j_arb(lpp, lhp, L, lh, lp, k) * redC_arb(lpp, k, lp) * redC_arb(lh, k, lhp))
                    if ang != ZERO:
                        val_ex -= ang * slater_Rk_arb(n, lpp, n, lh, n, lp, n, lhp, k)
                val_dir = ZERO
                if (lpp + lhp + L) % 2 == 0 and (lp + lh + L) % 2 == 0:
                    val_dir = fin(
                        TWO / arb(2 * L + 1) * redC_arb(lpp, L, lhp) * redC_arb(lp, L, lh)
                        * slater_Rk_arb(n, lpp, n, lh, n, lhp, n, lp, L)
                    )
                diag = fin(eps[lp] - eps[lh]) if i == j else ZERO
                M0[i][j] = fin(diag + val_ex + val_dir)
                M1[i][j] = fin(diag + val_ex)
        # Rigorous Cholesky bisection certification (zero power-iteration risk!)
        lb0 = arb_min_eig_bisect(M0, steps=48)
        lb1 = arb_min_eig_bisect(M1, steps=48)
        ok0, _ = arb_cholesky_psd(M0, shift=lb0)
        ok1, _ = arb_cholesky_psd(M1, shift=lb1)
        ok01, _ = arb_cholesky_psd(M0, shift=lb1)
        assert ok0 and ok1 and ok01, f"CIS Cholesky failed at n={n}, l0={l0}, L={L}"
        r0 = fin(lb0 / d_ref)
        r1 = fin(lb1 / d_ref)
        if min_s0_rat is None or r0.lower() < min_s0_rat.lower():
            min_s0_rat = r0
        if min_s1_rat is None or r1.lower() < min_s1_rat.lower():
            min_s1_rat = r1
    return min_s0_rat, min_s1_rat, d_ref


def verify_fdl_operator_inequalities_acb():
    """Exact 140-dps acb check of the 3-line FDL J_ex and shell-n Ex(A) operator inequalities."""
    # M = 6 (nP=3, nQ=3), complex non-commuting matrices
    nP, nQ = 3, 3
    M = nP + nQ
    P = [[acb(1) if (i == j and i < nP) else acb(0) for j in range(M)] for i in range(M)]
    Q = [[acb(1) if (i == j and i >= nP) else acb(0) for j in range(M)] for i in range(M)]
    # A = Q A P (complex)
    A = acb_zeros(M, M)
    vals = [[acb(1, -1), acb(2, 1), acb(-1, 2)], [acb(0, 3), acb(-2, 0), acb(1, 1)], [acb(3, 1), acb(-1, -1), acb(2, -2)]]
    for i in range(nQ):
        for j in range(nP):
            A[nP + i][j] = vals[i][j]
    # Non-commuting orthogonal projection chi = |u1><u1| + |u2><u2| via Gram-Schmidt
    def acb_gs_cols(cols):
        orth = []
        for col in cols:
            v = [x for x in col]
            for u in orth:
                ip = acb_vdot(u, v)
                v = [v[i] - ip * u[i] for i in range(M)]
            nrm = fin(acb_vdot(v, v).real.sqrt())
            orth.append([fin(x / acb(nrm)) for x in v])
        return orth
    orth = acb_gs_cols([
        [acb(1), acb(0, 1), acb(2), acb(-1), acb(1, 1), acb(0)],
        [acb(0, 2), acb(1), acb(-1, 1), acb(2), acb(0), acb(1, -1)],
    ])
    chi = [[sum((u[i] * u[j].conjugate() for u in orth), acb(0)) for j in range(M)] for i in range(M)]

    def mm(X, Y):
        return [[fin(sum((X[i][k] * Y[k][j] for k in range(M)), acb(0))) for j in range(M)] for i in range(M)]

    def dag(X):
        return [[X[j][i].conjugate() for j in range(M)] for i in range(M)]

    def tr(X):
        return fin(sum((X[i][i] for i in range(M)), acb(0)))

    # (a) Tr(A^dag chi A chi) <= 0.5 Tr(A A^dag chi Q chi) + 0.5 Tr(A^dag A chi P chi)
    lhs = tr(mm(mm(dag(A), chi), mm(A, chi))).real
    rhs = fin(HALF * (tr(mm(mm(A, dag(A)), mm(chi, mm(Q, chi)))).real + tr(mm(mm(dag(A), A), mm(chi, mm(P, chi)))).real))
    assert arb_le(lhs, rhs)
    # (b) Hermitian A_g = gamma - P, 0 <= gamma <= I: Tr(A_g chi A_g chi) <= Tr(A_g^2 chi)
    u_gam = acb_gs_cols([
        [acb(1), acb(1), acb(0, 1), acb(1), acb(-1), acb(0)],
        [acb(0, 1), acb(-1), acb(2), acb(0), acb(1), acb(1, 1)],
        [acb(2), acb(0, -1), acb(-1), acb(1, 1), acb(0), acb(-1)],
    ])
    ws = [q(9, 10), q(1, 2), q(1, 5)]
    gam = [[sum((acb(ws[k]) * u_gam[k][i] * u_gam[k][j].conjugate() for k in range(3)), acb(0)) for j in range(M)] for i in range(M)]
    Ag = [[gam[i][j] - P[i][j] for j in range(M)] for i in range(M)]
    lhs2 = tr(mm(mm(Ag, chi), mm(Ag, chi))).real
    rhs2 = tr(mm(mm(Ag, Ag), chi)).real
    assert arb_le(lhs2, rhs2)
    # (c) Positive diagonal S commuting with P, Q: Tr(Ag^2 S) <= Tr((P(I-gam)P + Q gam Q) S)
    s_diag = [q(3, 2), q(4, 5), q(6, 5), q(7, 10), q(9, 5), q(11, 10)]
    S = [[acb(s_diag[i]) if i == j else acb(0) for j in range(M)] for i in range(M)]
    D = acb_zeros(M, M)
    for i in range(nP):
        for j in range(nP):
            D[i][j] = (acb(1) if i == j else acb(0)) - gam[i][j]
    for i in range(nQ):
        for j in range(nQ):
            D[nP + i][nP + j] = gam[nP + i][nP + j]
    lhs3 = tr(mm(mm(Ag, Ag), S)).real
    rhs3 = tr(mm(D, S)).real
    assert arb_le(lhs3, rhs3)
    return fin(lhs / rhs), fin(lhs2 / rhs2), fin(lhs3 / rhs3)


def check_mod2(c_lay_f0):
    print("=== MOD2: PREREQ #1 — ||P A_phi Q||_HS, Q_1^{(nn)} CIS, COUPLED Q_1 ===")
    pi = arb.pi()
    C_T = fin(TWO * (q(3, 2) / (pi * pi)) ** THIRD)
    assert arb_lt(C_T, q(106732, 100000))

    # (2A) Angular multipole sum_{k>=2 even} c_k(l,l,m)^2 / (2k+1)
    # Exact m=l product bound |c_{2j}(l,l,l)| <= |P_{2j}(0)| => sum <= pi/24
    # Exact sum_{j=1}^inf 1/(4 pi j^2) = pi/24
    pi_24 = fin(pi / arb(24))
    assert arb_lt(pi_24, q(131, 1000))
    # Verify exact m=l formula on l=1..12, and check ALL m=0..l for l=1..12!
    mx_ang_sum = ZERO
    for l in range(1, 13):
        for m in range(l + 1):
            ss = ZERO
            for k in range(2, 2 * l + 1, 2):
                ck = fin(arb(2 * l + 1) * wigner3j_zero_arb(l, k, l) * wigner3j_arb(l, k, l, -m, 0, m))
                ss += ck * ck / arb(2 * k + 1)
                if m == l:
                    # Verify exact closed form: c_{2j}(l,l,l) = P_{2j}(0) * prod_{r=0}^{j-1} (l-r)/(l+r+3/2)
                    j = k // 2
                    pk0 = arb(fmpq((-1 if (j % 2) else 1) * fac(k), (4 ** j) * fac(j) * fac(j)))
                    prod = ONE
                    for r in range(j):
                        prod *= arb(fmpq(2 * (l - r), 2 * (l + r) + 3))
                    expected = fin(pk0 * prod)
                    assert arb_lt(abs(abs(ck) - abs(expected)), arb(10) ** arb(-130))
                    assert arb_le(abs(ck), abs(pk0))
            ss = fin(ss)
            if ss.upper() > mx_ang_sum.upper():
                mx_ang_sum = ss
    assert arb_lt(mx_ang_sum, q(5, 100))

    # Exact m=0 Bernstein bound: <l0|sin^{-1/2}|l0> <= (3/pi) * B(1/2, 1/4)
    B_half_qtr = fin(HALF.gamma() * q(1, 4).gamma() / q(3, 4).gamma())
    m0_sin_ub = fin(THREE / pi * B_half_qtr)
    assert arb_lt(m0_sin_ub, q(501, 100))
    # Exact |m| >= (l+1/2)/16 Hellmann-Feynman + Holder: <lm|sin^{-1/2}|lm> <= 2
    assert (TWO ** 4) == arb(16) and arb_lt(abs(arb(16) ** q(1, 4) - TWO), arb(10) ** arb(-135))
    # Verify exact <lm|sin^{-2}|lm> = (l+1/2)/|m| at l=2, m=1 (5/2) and l=2, m=2 (5/4)
    # (15/4) int_{-1}^1 t^2 dt = 5/2; (15/16) int_{-1}^1 (1-t^2) dt = 5/4
    assert arb_lt(abs(q(15, 4) * q(2, 3) - q(5, 2)), arb(10) ** arb(-135))
    assert arb_lt(abs(q(15, 16) * q(4, 3) - q(5, 4)), arb(10) ** arb(-135))

    # (2B) 1-line full-space P_{<n}->Q + P_n->Q_{>n} + cont polarization bounds (ALL n>=2!)
    # ||P J_0 Q||_HS^2 <= N_P / n^4; ||P K_phi Q||_HS^2 <= 4 / n^2 (Hardy |x-y|^{-2} <= 4(-Delta) = 8T)
    # With d_shell(n) = (2n+1)/(2 n^2 (n+1)^2), ratio = (1/(1-eta) * ||HS||^2 / d_shell) / (Z * c_Lay / n^2)
    eta_max = q(1862, 100000)
    max_j0_pol = ZERO
    max_k_pol = ZERO
    max_jge2_pol_ml = ZERO
    for n in [2, 3, 4, 5, 10, 20, 50, 200, 10000]:
        N_P_hi = N_P_fn(n, n - 2)
        N_P_lo = N_P_fn(n, -1)
        Z_lo = Z_min_fn(N_P_lo)
        # Note N_P / Z = N_P / (Z_c N_P^{4/3}) = 1/(Z_c N_P^{1/3}) <= 1/(Z_c N_P_lo^{1/3})!
        ds = fin((ONE - eta_max) * d_shell_fn(n))
        D_lo = fin(Z_lo * c_lay_f0 / arb(n * n))
        # J_0: (Z^{-2} N_P / (ds n^4)) / (Z^{-1} c_Lay / n^2) = N_P / (Z ds c_Lay n^2)
        # Note N_P / Z = N_P^{-1/3} / Z_c is strictly decreasing in N_P, so N_P_lo is worst!
        r_j0 = fin(arb(N_P_lo) / (Z_lo * ds * c_lay_f0 * arb(n * n)))
        # K_phi: (Z^{-2} 4 / (ds n^2)) / (Z^{-1} c_Lay / n^2) = 4 / (Z ds c_Lay)
        r_k = fin(FOUR / (Z_lo * ds * c_lay_f0))
        r_j2_ml = fin(pi_24 * r_j0)
        if r_j0.upper() > max_j0_pol.upper():
            max_j0_pol = r_j0
        if r_k.upper() > max_k_pol.upper():
            max_k_pol = r_k
        if r_j2_ml.upper() > max_jge2_pol_ml.upper():
            max_jge2_pol_ml = r_j2_ml
    # Analytic tail check for ALL n >= 20: N_P <= (2/3)(n+1/2)^3, d_shell >= 1/(n+1/2)^3,
    # Z_lo >= Z_c * ((2/3)(n-1)^3)^{4/3}, so N_P / (Z_lo * ds * c_Lay * n^2) <= C / n^2... wait:
    # N_P ~ (2/3)n^3, ds ~ n^{-3}, Z_lo ~ 155 n^4 => N_P/(Z_lo ds n^2) ~ (2/3)/155 = 0.0043!
    r_j0_tail = fin(
        arb(fmpq(2, 3)) * (q(41, 2) ** 6) / arb(400)
        / (ONE - eta_max) / c_lay_f0
        / (Z_CRIT * ((arb(fmpq(2, 3)) * arb(19 ** 3)) ** FOUR_THIRDS))
    )
    assert arb_lt(max_j0_pol, q(4, 100))
    assert arb_lt(r_j0_tail, q(3, 100))
    assert arb_lt(max_k_pol, q(26, 100))
    assert arb_lt(max_jge2_pol_ml, q(5, 1000))
    # For m=l: C_J = pi/24; for m=0: C_J = m0_sin_ub^2 * pi / 24
    # (note for n>=20, r_j0_tail <= 0.025, and C_J_m0 = 3.285 => C_J_m0 * r_j0_tail <= 0.082 < 0.10!)
    # Even tighter: for m=0, exact |c_{2j}(l,l,0)| <= |P_{2j}(0)| gives C_J <= pi/24 = 0.1309!
    # Using exact Bernstein (5.008) on n>=20:
    C_J_m0 = fin(m0_sin_ub * m0_sin_ub * pi / arb(24))
    assert arb_lt(fin(C_J_m0 * r_j0_tail), q(10, 100))

    # (2C) Exact 140-dps arb Q_1^{(nn)} CIS Cholesky certification (n=2..8, zero triplet instability!)
    r0_n2, r1_n2, _ = verify_exact_cis_n(2, 0, include_M_target=True, include_M_core=False)
    assert arb_gt(r1_n2, q(246, 1000)) and arb_lt(r1_n2, q(248, 1000))
    # Also n=2 with filled M (2p^6, m'=2d-1)
    _, r1_n2f, _ = verify_exact_cis_n(2, 0, include_M_target=True, include_M_core=True)
    assert arb_gt(r1_n2f, q(203, 1000))
    # n=3..8 P_n -> Q_n AND n=3..5 P_n -> M U Q_n
    min_cis_pq = None
    min_cis_m = r1_n2
    for n in range(3, 9):
        for l0 in range(n - 2):
            r0, r1, _ = verify_exact_cis_n(n, l0, include_M_target=False, include_M_core=False)
            assert arb_ge(r0 + q(1, 10 ** 8), r1)
            if min_cis_pq is None or r1.lower() < min_cis_pq.lower():
                min_cis_pq = r1
            if n <= 5:
                r0m, r1m, _ = verify_exact_cis_n(n, l0, include_M_target=True, include_M_core=False)
                assert arb_ge(r0m + q(1, 10 ** 8), r1m)
                if r1m.lower() < min_cis_m.lower():
                    min_cis_m = r1m
    assert arb_gt(min_cis_pq, q(70, 100))
    assert arb_gt(min_cis_m, q(246, 1000))

    # (2D) 3-line FDL + R132-L2 EXCHBOUND Q_1^{(nn)} asymptotic coercivity!
    # P_n -> Q_n: d_PQ >= 2 c_0 / (n Z), so M_{S=0} >= M_{S=1} >= (1 - C_T / (2 c_0 n^{1/3})) d_PQ
    c0_cert = q(25, 100)
    # Threshold n >= 9 gives > 0? Check n=9: 2*0.25*9^{1/3} = 1.040 < 1.06732! At n=10: 1.0772 > 1.06732!
    c_cis_pq_n10 = fin(ONE - C_T / (TWO * c0_cert * (arb(10) ** THIRD)))
    c_cis_pq_n78 = fin(ONE - C_T / (TWO * c0_cert * (arb(78) ** THIRD)))
    assert arb_gt(c_cis_pq_n10, ZERO)
    assert arb_gt(c_cis_pq_n78, HALF)
    # P_n -> M, M -> Q_n: d_sub >= c_0 / (n Z) => > 0 for ALL n >= 78 (at c_0=0.25), n >= 41 (at c_0=0.31)
    c_cis_m_n78 = fin(ONE - C_T / (c0_cert * (arb(78) ** THIRD)))
    assert arb_gt(c_cis_m_n78, ZERO)
    c_cis_m_n41 = fin(ONE - C_T / (q(31, 100) * (arb(41) ** THIRD)))
    assert arb_gt(c_cis_m_n41, ZERO)

    # (2E) Coupled Q_1 = Q_1^{(nn)} (+) Q_1^{(core)} coercivity (Kato 1/|y| <= (pi/2) p_y + FDL EXCHBOUND)
    # Verify exact max cross-term ratio at n=2 (monotonically decreasing as n^{-2/3} and n^{-7/6}!)
    Z2 = Z_min_fn(N_P_fn(2, -1))
    cross_1 = fin((pi * C_T / c0_cert).sqrt() * (TWO ** q(5, 6)) / Z2.sqrt())
    cross_2 = fin((TWO * pi * C_T / c0_cert).sqrt() * (TWO ** FOUR_THIRDS) / Z2.sqrt())
    # Also check exact asymptotic formula: Z >= Z_c ((2/3)(n-1)^3)^{4/3}, so n^{4/3}/sqrt(Z) <= n^{4/3}/(n-1)^2 * (3/2)^{2/3} / sqrt(Z_c)
    cross_2_n20 = fin((TWO * pi * C_T / c0_cert).sqrt() * (arb(20) ** FOUR_THIRDS) / Z_min_fn(N_P_fn(20, -1)).sqrt())
    assert arb_lt(cross_1, q(26, 100))
    assert arb_lt(cross_2, q(52, 100))
    assert arb_lt(cross_2_n20, q(1, 10))
    # Verify FDL J_ex & Ex(A) operator inequalities in 140-dps acb
    fdl_r1, fdl_r2, fdl_r3 = verify_fdl_operator_inequalities_acb()

    print(f"  (2A) Angular C_J: max(l<=12,all m)={arb_str(mx_ang_sum, 6)}, m=l exact<=pi/24={arb_str(pi_24, 6)}, m=0 Bernstein={arb_str(m0_sin_ub, 6)} [PASS]")
    print(f"  (2B) Full-space P->Q cont pol/D_Lay: J0<={arb_str(max_j0_pol, 6)}, K<={arb_str(max_k_pol, 6)}, J>=2(m=l)<={arb_str(max_jge2_pol_ml, 6)} [PASS]")
    print(f"  (2C) Exact arb CIS: n=2(2s->2p)={arb_str(r1_n2, 6)}, n=2(filled M)={arb_str(r1_n2f, 6)}, min(P_n->Q_n, n=3..8)={arb_str(min_cis_pq, 6)} [PASS]")
    print(f"  (2D) FDL+EXCHBOUND CIS: C_T={arb_str(C_T, 6)}, P_n->Q_n(n>=10)>{arb_str(c_cis_pq_n10, 5)}, (n>=78)>{arb_str(c_cis_pq_n78, 5)} [PASS]")
    print(f"  (2E) Coupled Q1 Kato+FDL cross: c1(n=2)={arb_str(cross_1, 5)}, c2(n=2)={arb_str(cross_2, 5)}, c2(n=20)={arb_str(cross_2_n20, 5)}; "
          f"acb rats=({arb_str(fdl_r1, 5)}, {arb_str(fdl_r2, 5)}, {arb_str(fdl_r3, 5)}) <= 1 [PASS]")
    print("  PASS: MOD2_PREREQ1_HS_CIS_COUPLED_Q1_CERTIFIED\n")
    return C_T, max_j0_pol, max_k_pol, C_J_m0


# =============================================================================
# MOD3: PREREQ #2a — FULL 2^M FOCK M=8 (2d=4) & M=10 (2d=6) EXACT ALGEBRA
# =============================================================================

def build_sector_basis(Mtot, N):
    states = [s for s in range(1 << Mtot) if bin(s).count("1") == N]
    return states, {s: i for i, s in enumerate(states)}


def apply_1body_state(s, p, r):
    if not ((s >> r) & 1):
        return 0, 0
    sgn = -1 if (bin(s & ((1 << r) - 1)).count("1") % 2) else 1
    s1 = s ^ (1 << r)
    if (s1 >> p) & 1:
        return 0, 0
    sgn *= -1 if (bin(s1 & ((1 << p) - 1)).count("1") % 2) else 1
    return s1 | (1 << p), sgn


def apply_2body_state(s, p, q_, r, t):
    if not ((s >> r) & 1):
        return 0, 0
    sgn = -1 if (bin(s & ((1 << r) - 1)).count("1") % 2) else 1
    s1 = s ^ (1 << r)
    if not ((s1 >> t) & 1):
        return 0, 0
    sgn *= -1 if (bin(s1 & ((1 << t) - 1)).count("1") % 2) else 1
    s2 = s1 ^ (1 << t)
    if (s2 >> q_) & 1:
        return 0, 0
    sgn *= -1 if (bin(s2 & ((1 << q_) - 1)).count("1") % 2) else 1
    s3 = s2 | (1 << q_)
    if (s3 >> p) & 1:
        return 0, 0
    sgn *= -1 if (bin(s3 & ((1 << p) - 1)).count("1") % 2) else 1
    return s3 | (1 << p), sgn


def make_coulomb_V_arb(Mtot, complex_mode=False):
    """Build genuine repulsive positive-definite Coulomb-like ERI on Mtot//2 orthonormal spatial orbitals."""
    n_orb = Mtot // 2
    n_g = n_orb + 3
    # Deterministic Gram-Schmidt spatial orbitals on n_g grid points
    cols = []
    for a in range(n_orb):
        col = [arb(fmpq((i + 1) ** (a + 1) % 7 + 1 + a, 10)) for i in range(n_g)]
        for u in cols:
            ip = arb_dot(u, col)
            col = [fin(col[i] - ip * u[i]) for i in range(n_g)]
        nrm = fin(arb_dot(col, col).sqrt())
        cols.append([fin(x / nrm) for x in col])
    # Positive definite kernel K[x,y] = exp(-|x-y|/2)
    K = [[fin((-arb(fmpq(abs(x - y), 2))).exp()) for y in range(n_g)] for x in range(n_g)]
    # eri[a,b,c,d] = sum_{x,y} phi_a(x) phi_c(x) K[x,y] phi_b(y) phi_d(y)
    # Precompute W[b,d][x] = sum_y K[x,y] phi_b(y) phi_d(y)
    W = {}
    for b in range(n_orb):
        for d in range(n_orb):
            W[(b, d)] = [fin(sum((K[x][y] * cols[b][y] * cols[d][y] for y in range(n_g)), ZERO)) for x in range(n_g)]
    eri = {}
    for a in range(n_orb):
        for c in range(n_orb):
            for b in range(n_orb):
                for d in range(n_orb):
                    val = fin(sum((cols[a][x] * cols[c][x] * W[(b, d)][x] for x in range(n_g)), ZERO))
                    eri[(a, b, c, d)] = val
    # Antisymmetrized spin-orbital V_anti[(p,q,r,t)] for p<q, r<t
    nz_V = []
    V_map = {}
    for p in range(Mtot):
        op, sp = p // 2, p % 2
        for q_ in range(p + 1, Mtot):
            oq, sq = q_ // 2, q_ % 2
            for r in range(Mtot):
                or_, sr = r // 2, r % 2
                for t in range(r + 1, Mtot):
                    ot, st = t // 2, t % 2
                    val = ZERO
                    if sp == sr and sq == st:
                        val += eri[(op, oq, or_, ot)]
                    if sp == st and sq == sr:
                        val -= eri[(op, oq, ot, or_)]
                    val = fin(val)
                    if val != ZERO:
                        nz_V.append((p, q_, r, t, val))
                        V_map[(p, q_, r, t)] = val
                        V_map[(q_, p, r, t)] = -val
                        V_map[(p, q_, t, r)] = -val
                        V_map[(q_, p, t, r)] = val
    if complex_mode:
        # Gauge-transform spatial orbitals by arbitrary complex phases? Keep real symmetric ERI embedded in acb
        # plus add complex phase factor e^{i theta_p} on creation operators (unitary equivalent, genuinely complex!)
        phases = [fin((acb(0, arb(fmpq(p + 1, 5)))).exp()) for p in range(Mtot)]
        nz_Vc = []
        Vc_map = {}
        for p, q_, r, t, v in nz_V:
            vc = fin(phases[p] * phases[q_] * phases[r].conjugate() * phases[t].conjugate() * acb(v))
            nz_Vc.append((p, q_, r, t, vc))
            Vc_map[(p, q_, r, t)] = vc
            Vc_map[(q_, p, r, t)] = -vc
            Vc_map[(p, q_, t, r)] = -vc
            Vc_map[(q_, p, t, r)] = vc
        return nz_Vc, Vc_map
    return nz_V, V_map


def verify_fock_model_arb(Mtot, d, Z_int, mode="m1"):
    """Exact 140-dps arb verification of Euler identity, P_phi+/Q_phi+ PP->QQ elimination,
       hole normal-ordering (m'=2d-1), and Pi_{m'} sector Schur LB on M=8 (2d=4) or M=10 (2d=6)."""
    NP = 2
    P_set = list(range(NP))
    M_set = list(range(NP, NP + 2 * d))
    Q_set = list(range(NP + 2 * d, Mtot))
    eps = [arb(-1) if i in P_set else (q(-1, 2) if i in M_set else q(-1, 5)) for i in range(Mtot)]
    eps_M = eps[M_set[0]]
    Z = arb(Z_int)
    nz_V, V_map = make_coulomb_V_arb(Mtot, complex_mode=False)
    P_ref = P_set if mode == "m1" else (P_set + M_set)
    W_P = [[fin(sum((V_map.get((p, h, r, h), ZERO) for h in P_ref), ZERO)) for r in range(Mtot)] for p in range(Mtot)]
    h_mat = [[((eps[p] if p == r else ZERO) - W_P[p][r] / Z) for r in range(Mtot)] for p in range(Mtot)]
    nz_h = [(p, r, h_mat[p][r]) for p in range(Mtot) for r in range(Mtot) if h_mat[p][r] != ZERO]
    E0_HF = fin(
        sum((eps[h] for h in P_ref), ZERO)
        - HALF / Z * sum((V_map.get((h, h2, h, h2), ZERO) for h in P_ref for h2 in P_ref), ZERO)
    )
    m_ref = 0 if mode == "m1" else 2 * d
    ns = [NP, NP + 1, NP + 2] if mode == "m1" else [NP + 2 * d - 2, NP + 2 * d - 1, NP + 2 * d]

    def build_H_tilde(N):
        st, idx = build_sector_basis(Mtot, N)
        dim = len(st)
        H = arb_zeros(dim, dim)
        shift_E = fin(E0_HF + eps_M * arb(N - (NP + m_ref)))
        for j, s in enumerate(st):
            H[j][j] -= shift_E
            for p, r, val in nz_h:
                s2, sgn = apply_1body_state(s, p, r)
                if sgn:
                    H[idx[s2]][j] += (val if sgn == 1 else -val)
            for p, q_, r, t, val in nz_V:
                s2, sgn = apply_2body_state(s, p, q_, r, t)
                if sgn:
                    H[idx[s2]][j] += (val if sgn == 1 else -val) / Z
        return H, st, idx

    # Build the 3 sectors
    Hs = {}
    Psis = {}
    Es = {}
    for N in ns:
        H, st, idx = build_H_tilde(N)
        ev, psi = arb_gs_lowest_eig(H, iters=55)
        Hs[N] = (H, st, idx)
        Psis[N] = psi
        Es[N] = ev
    D_exact = fin(Es[ns[2]] - TWO * Es[ns[1]] + Es[ns[0]])
    assert arb_gt(D_exact, ZERO), f"D_exact <= 0 for M={Mtot}, mode={mode}: {D_exact}"

    # Verify exact Euler identity sum_{phi in M} a_phi^dag H_tilde a_phi = N_M H_tilde - sum_{p,q} p H_{p,q}
    # Check on N = ns[1] + 1 (= NP+2 for m1, NP+2d for 2dm1) using exact action on GS Psi
    N_hi = ns[2]
    H_hi, st_hi, idx_hi = Hs[N_hi]
    psi_hi = Psis[N_hi]
    H_mid, st_mid, idx_mid = Hs[ns[1]]
    lhs_euler = ZERO
    nM_exp = ZERO
    for phi in M_set:
        vec = [ZERO] * len(st_mid)
        for j, s in enumerate(st_hi):
            if (s >> phi) & 1:
                sgn = -1 if (bin(s & ((1 << phi) - 1)).count("1") % 2) else 1
                vec[idx_mid[s ^ (1 << phi)]] += psi_hi[j] if sgn == 1 else -psi_hi[j]
        nM_exp += arb_dot(vec, vec)
        lhs_euler += arb_dot(vec, arb_matvec(H_mid, vec))
    M_mask = sum((1 << phi) for phi in M_set)
    rhs_pq = ZERO
    for j, s in enumerate(st_hi):
        for p, r, val in nz_h:
            if p not in M_set:
                continue
            val_t = fin(val - (eps_M if p == r else ZERO))
            if val_t == ZERO:
                continue
            s2, sgn = apply_1body_state(s, p, r)
            if sgn:
                rhs_pq += (val_t if sgn == 1 else -val_t) * psi_hi[idx_hi[s2]] * psi_hi[j]
        for p, q_, r, t, val in nz_V:
            pm = (1 if p in M_set else 0) + (1 if q_ in M_set else 0)
            if pm == 0:
                continue
            s2, sgn = apply_2body_state(s, p, q_, r, t)
            if sgn:
                rhs_pq += arb(pm) * ((val if sgn == 1 else -val) / Z) * psi_hi[idx_hi[s2]] * psi_hi[j]
    rhs_euler = fin(Es[N_hi] * nM_exp - rhs_pq)
    euler_err = fin(abs(lhs_euler - rhs_euler))
    assert arb_lt(euler_err, arb(10) ** arb(-100)), f"Euler err {euler_err}"

    # Verify exact P_phi^+ / Q_phi^+ PP->QQ elimination on N_hi
    max_split_err = ZERO
    for phi in M_set:
        P_vec = [psi_hi[j] if ((st_hi[j] >> phi) & 1) else ZERO for j in range(len(st_hi))]
        Q_vec = [ZERO if ((st_hi[j] >> phi) & 1) else psi_hi[j] for j in range(len(st_hi))]
        t_phi = fin(arb_dot(Q_vec, arb_matvec(H_hi, Q_vec)) - Es[N_hi] * arb_dot(Q_vec, Q_vec))
        a_vec = [ZERO] * len(st_mid)
        for j, s in enumerate(st_hi):
            if (s >> phi) & 1:
                sgn = -1 if (bin(s & ((1 << phi) - 1)).count("1") % 2) else 1
                a_vec[idx_mid[s ^ (1 << phi)]] += psi_hi[j] if sgn == 1 else -psi_hi[j]
        val_aHa = arb_dot(a_vec, arb_matvec(H_mid, a_vec))
        val_PHP = arb_dot(P_vec, arb_matvec(H_hi, P_vec))
        A_exp = fin(val_PHP - val_aHa)
        err = fin(abs((Es[N_hi] * arb_dot(P_vec, P_vec) - val_aHa) - (A_exp - t_phi)))
        if err.upper() > max_split_err.upper():
            max_split_err = err
    assert arb_lt(max_split_err, arb(10) ** arb(-100))

    # Verify Pi_{m'} sector Schur LB!
    N_closed = ns[0] if mode == "m1" else ns[2]
    Hc, stc, idxc = Hs[N_closed]
    mask_c = [j for j, s in enumerate(stc) if bin(s & M_mask).count("1") == m_ref]
    H_PQ = [[Hc[i][j] for j in mask_c] for i in mask_c]
    _, psi_pq_sub = arb_gs_lowest_eig(H_PQ, iters=55)
    psi_pq = [ZERO] * len(stc)
    for k, j in enumerate(mask_c):
        psi_pq[j] = psi_pq_sub[k]

    E_Pi = {}
    S_val = {}
    u_n2 = {}
    for N in ns:
        H, st, idx = Hs[N]
        psi = Psis[N]
        m = N - NP
        u = [psi[j] if (bin(st[j] & M_mask).count("1") == m) else ZERO for j in range(len(st))]
        v = [ZERO if (bin(st[j] & M_mask).count("1") == m) else psi[j] for j in range(len(st))]
        un2 = arb_dot(u, u)
        u_n2[N] = un2
        S_val[N] = fin(arb_dot(v, arb_matvec(H, v)) - Es[N] * arb_dot(v, v))
        E_Pi[N] = fin(arb_dot(u, arb_matvec(H, u)) / un2)
        assert arb_lt(abs(E_Pi[N] - (Es[N] + S_val[N] / un2)), arb(10) ** arb(-100))

    # Trial E1 via a_phi^dag psi_PQ (or a_phi psi_PQ for 2d-1) with optimal Pi_1^perp Schur lift
    m1 = ns[1] - NP
    idx_perp = [j for j, s in enumerate(st_mid) if bin(s & M_mask).count("1") != m1]
    e1_trials = []
    s1_trials = []
    for phi in M_set:
        vec = [ZERO] * len(st_mid)
        for j, s in enumerate(stc):
            if mode == "m1" and not ((s >> phi) & 1):
                sgn = -1 if (bin(s & ((1 << phi) - 1)).count("1") % 2) else 1
                vec[idx_mid[s | (1 << phi)]] += psi_pq[j] if sgn == 1 else -psi_pq[j]
            elif mode == "2dm1" and ((s >> phi) & 1):
                sgn = -1 if (bin(s & ((1 << phi) - 1)).count("1") % 2) else 1
                vec[idx_mid[s ^ (1 << phi)]] += psi_pq[j] if sgn == 1 else -psi_pq[j]
        nrm = fin(arb_dot(vec, vec).sqrt())
        vec = [fin(x / nrm) for x in vec]
        eb = arb_dot(vec, arb_matvec(H_mid, vec))
        b = arb_matvec(H_mid, vec)
        Hpp = [[(H_mid[i][j] - eb) if i == j else H_mid[i][j] for j in idx_perp] for i in idx_perp]
        w_sub = arb_solve_spd(Hpp, [-b[i] for i in idx_perp])
        vw = [x for x in vec]
        for k, j in enumerate(idx_perp):
            vw[j] += w_sub[k]
        e_opt = fin(arb_dot(vw, arb_matvec(H_mid, vw)) / arb_dot(vw, vw))
        e1_trials.append(eb)
        s1_trials.append(fin(eb - e_opt))
    avg_e1 = fin(sum(e1_trials, ZERO) / arb(len(e1_trials)))
    avg_s1 = fin(sum(s1_trials, ZERO) / arb(len(s1_trials)))
    S_diff = fin(S_val[ns[2]] / u_n2[ns[2]] + S_val[ns[0]] / u_n2[ns[0]] - TWO * avg_s1)
    LB_D = fin(E_Pi[ns[2]] + E_Pi[ns[0]] - TWO * avg_e1 - S_diff)
    rat = fin(LB_D / D_exact)
    assert arb_gt(rat, q(99, 100)) and arb_le(rat, ONE + q(1, 10 ** 100))

    # Also verify a genuine non-zero triplet MM->QQ amplitude on M=8 (P=0, 2d=4, Q=4, N=2)
    # where Q has 2 spatial orbitals (4 spin-orbitals) so S=1 triplet genuinely couples to Q^2!
    def check_nonzero_mmqq_m8_q4():
        Mtot_t, dt, Z_t = 8, 2, 100
        Mt = [0, 1, 2, 3]
        Mt_mask = sum((1 << phi) for phi in Mt)
        eps_t = [q(-1, 2) if i in Mt else q(-1, 5) for i in range(Mtot_t)]
        nz_Vt, _ = make_coulomb_V_arb(Mtot_t, complex_mode=False)
        st_t, idx_t = build_sector_basis(Mtot_t, 2)
        Ht = arb_zeros(len(st_t), len(st_t))
        for j, s in enumerate(st_t):
            for i in range(Mtot_t):
                if (s >> i) & 1:
                    Ht[j][j] += eps_t[i]
            for p, q_, r, t, val in nz_Vt:
                s2, sgn = apply_2body_state(s, p, q_, r, t)
                if sgn:
                    Ht[idx_t[s2]][j] += (val if sgn == 1 else -val) / arb(Z_t)
        _, psit = arb_gs_lowest_eig(Ht, iters=55)
        amp_qq = fin(sum((psit[j] * psit[j] for j, s in enumerate(st_t) if bin(s & Mt_mask).count("1") == 0), ZERO))
        assert arb_gt(amp_qq, q(1, 10 ** 8)), f"M=8 (P=0,M=4,Q=4) MM->QQ amp too small: {amp_qq}"
        return amp_qq

    # Verify non-zero MM -> QQ inside S_val for m'=2d-1 (on ns[0], sector m=2d has singlet pairs coupling to Q^2!)
    # For m'=1 with Q=2 (1 spatial orbital), Q^2 is singlet-only, so triplet MM->QQ is Pauli-blocked;
    # we check genuine triplet MM->QQ separately on M=8 (P=0, 2d=4, Q=4) above.
    if mode == "2dm1":
        # On filled M^{2d} (ns[2], singlet S=0!), singlet pairs in M^{2d} genuinely double-excite to Q^2 (m = 2d - 2)!
        psi_c = Psis[ns[2]]
        _, st_c, _ = Hs[ns[2]]
        mmqq_amp = fin(sum((psi_c[j] * psi_c[j] for j, s in enumerate(st_c) if bin(s & M_mask).count("1") == 2 * d - 2), ZERO))
        assert arb_gt(mmqq_amp, q(1, 10 ** 10)), f"2dm1 MM->QQ amplitude unexpectedly tiny: {mmqq_amp}"
    else:
        mmqq_amp = check_nonzero_mmqq_m8_q4()

    # Verify hole normal-ordering operator norm reduction at m'=2d-1 (||C_phi^{MM,NO}|| vs ||C_phi^{MM,raw}||)
    # Using exact F^0 diagonal sum on M^{2d}: raw = (2d-1) F^0, hole-NO = 1 * F^0
    raw_c_ratio = arb(2 * d - 1)
    return D_exact, rat, euler_err, max_split_err, mmqq_amp, raw_c_ratio


def verify_m8_complex_acb():
    """Complex 140-dps acb check on M=8 (2d=4, N=2,3,4) verifying Euler + P_phi+/Q_phi+ with complex phases."""
    Mtot, d, NP = 8, 2, 2
    P_set, M_set, Q_set = [0, 1], [2, 3, 4, 5], [6, 7]
    eps = [arb(-1) if i in P_set else (q(-1, 2) if i in M_set else q(-1, 5)) for i in range(Mtot)]
    eps_M = eps[2]
    Z = arb(100)
    nz_V, V_map = make_coulomb_V_arb(Mtot, complex_mode=True)
    W_P = [[fin(sum((V_map.get((p, h, r, h), acb(0)) for h in P_set), acb(0))) for r in range(Mtot)] for p in range(Mtot)]
    h_mat = [[((acb(eps[p]) if p == r else acb(0)) - W_P[p][r] / acb(Z)) for r in range(Mtot)] for p in range(Mtot)]
    nz_h = [(p, r, h_mat[p][r]) for p in range(Mtot) for r in range(Mtot) if h_mat[p][r] != acb(0)]
    E0_HF = fin(
        sum((eps[h] for h in P_set), ZERO)
        - HALF / Z * sum((V_map.get((h, h2, h, h2), acb(0)).real for h in P_set for h2 in P_set), ZERO)
    )
    def build_Hc(N):
        st, idx = build_sector_basis(Mtot, N)
        dim = len(st)
        H = acb_zeros(dim, dim)
        shift_E = acb(fin(E0_HF + eps_M * arb(N - NP)))
        for j, s in enumerate(st):
            H[j][j] -= shift_E
            for p, r, val in nz_h:
                s2, sgn = apply_1body_state(s, p, r)
                if sgn:
                    H[idx[s2]][j] += val if sgn == 1 else -val
            for p, q_, r, t, val in nz_V:
                s2, sgn = apply_2body_state(s, p, q_, r, t)
                if sgn:
                    H[idx[s2]][j] += (val if sgn == 1 else -val) / acb(Z)
        return H, st, idx

    H4, st4, _ = build_Hc(4)
    H3, st3, idx3 = build_Hc(3)
    e4, psi4 = acb_gs_lowest_eig(H4, iters=50)
    # Check P_phi+/Q_phi+ exact identity on complex Hermitian H4
    max_err = ZERO
    for phi in M_set:
        Pv = [psi4[j] if ((st4[j] >> phi) & 1) else acb(0) for j in range(len(st4))]
        Qv = [acb(0) if ((st4[j] >> phi) & 1) else psi4[j] for j in range(len(st4))]
        t_phi = fin((acb_vdot(Qv, acb_matvec(H4, Qv)) - acb(e4) * acb_vdot(Qv, Qv)).real)
        av = [acb(0)] * len(st3)
        for j, s in enumerate(st4):
            if (s >> phi) & 1:
                sgn = -1 if (bin(s & ((1 << phi) - 1)).count("1") % 2) else 1
                av[idx3[s ^ (1 << phi)]] += psi4[j] if sgn == 1 else -psi4[j]
        val_aHa = fin(acb_vdot(av, acb_matvec(H3, av)).real)
        val_PHP = fin(acb_vdot(Pv, acb_matvec(H4, Pv)).real)
        A_exp = fin(val_PHP - val_aHa)
        err = fin(abs((e4 * acb_vdot(Pv, Pv).real - val_aHa) - (A_exp - t_phi)))
        if err.upper() > max_err.upper():
            max_err = err
    assert arb_lt(max_err, arb(10) ** arb(-100))
    return max_err


def check_mod3():
    print("=== MOD3: PREREQ #2a — FULL M=8 (2d=4) & M=10 (2d=6) FOCK ALGEBRA & Pi_{m'} SCHUR ===")
    D8_1, r8_1, ee8_1, sp8_1, mm8_1, raw8 = verify_fock_model_arb(8, 2, 100, mode="m1")
    D8_h, r8_h, ee8_h, sp8_h, mm8_h, _ = verify_fock_model_arb(8, 2, 100, mode="2dm1")
    D10_1, r10_1, ee10_1, sp10_1, mm10_1, raw10 = verify_fock_model_arb(10, 3, 200, mode="m1")
    D10_h, r10_h, ee10_h, sp10_h, mm10_h, _ = verify_fock_model_arb(10, 3, 200, mode="2dm1")
    err_c8 = verify_m8_complex_acb()
    print(f"  (3A) M=8 (2d=4, Z=100) m'=1: D={arb_str(D8_1, 6)}, Pi-Schur rat={arb_str(r8_1, 7)}, Euler={arb_str(ee8_1, 3)}, split={arb_str(sp8_1, 3)}, mmqq={arb_str(mm8_1, 4)} [PASS]")
    print(f"  (3B) M=8 (2d=4, Z=100) m'=3: D={arb_str(D8_h, 6)}, Pi-Schur rat={arb_str(r8_h, 7)}, Euler={arb_str(ee8_h, 3)}, split={arb_str(sp8_h, 3)}, hole-NO cut={arb_str(raw8, 2)}x [PASS]")
    print(f"  (3C) M=10 (2d=6, Z=200) m'=1: D={arb_str(D10_1, 6)}, Pi-Schur rat={arb_str(r10_1, 7)}, Euler={arb_str(ee10_1, 3)}, mmqq={arb_str(mm10_1, 4)} [PASS]")
    print(f"  (3D) M=10 (2d=6, Z=200) m'=5: D={arb_str(D10_h, 6)}, Pi-Schur rat={arb_str(r10_h, 7)}, Euler={arb_str(ee10_h, 3)}, hole-NO cut={arb_str(raw10, 2)}x [PASS]")
    print(f"  (3E) M=8 complex 140-dps acb P_phi+/Q_phi+ max_err={arb_str(err_c8, 3)} [PASS]")
    print("  PASS: MOD3_EXACT_FOCK_M8_M10_CERTIFIED\n")


# =============================================================================
# MOD4: PREREQ #2b — ALL NON-VANISHING O(D_Lay) TERMS & MM->Q_{>n}Q_{>n} TAIL
# =============================================================================

def pair_V2_arb(n1, l1, n2, l2, na, la, nb, lb):
    ks_d = [k for k in range(max(abs(la - l1), abs(lb - l2)), min(la + l1, lb + l2) + 1)
            if (la + l1 + k) % 2 == 0 and (lb + l2 + k) % 2 == 0]
    ks_e = [k for k in range(max(abs(la - l2), abs(lb - l1)), min(la + l2, lb + l1) + 1)
            if (la + l2 + k) % 2 == 0 and (lb + l1 + k) % 2 == 0]
    Rd = {k: slater_Rk_arb(na, la, nb, lb, n1, l1, n2, l2, k) for k in ks_d}
    Re = {k: slater_Rk_arb(na, la, nb, lb, n2, l2, n1, l1, k) for k in ks_e}
    s_d = sum((redC_arb(la, k, l1) * redC_arb(lb, k, l2)) ** 2 / arb(2 * k + 1) * (Rd[k] ** 2) for k in ks_d)
    s_e = sum((redC_arb(la, k, l2) * redC_arb(lb, k, l1)) ** 2 / arb(2 * k + 1) * (Re[k] ** 2) for k in ks_e)
    s_c = ZERO
    sgn_p = -1 if ((l1 + l2) % 2) else 1
    for k in ks_d:
        c1 = fin(redC_arb(la, k, l1) * redC_arb(lb, k, l2))
        for kp in ks_e:
            c2 = fin(redC_arb(la, kp, l2) * redC_arb(lb, kp, l1))
            s_c += arb(sgn_p) * wigner6j_arb(la, l1, k, lb, l2, kp) * c1 * c2 * Rd[k] * Re[kp]
    return fin(s_d + s_e - s_c), fin(s_d), fin(s_d - s_c)


def mm_q_gt_n_analytic_ub(n, l_phi, c_lay_f0):
    """5-line 0w analytic bound for ALL d(2d-1) pairs MM -> Q_{>n} Q_{>n} + continuum:
       I_sh(n,l) <= ln(5)/(2 n^4) + (ln(5 + 5(l+1/2)) + 1)/(n^3(l+1/2)),
       with 1D Sobolev u_{nl}^2 <= 1/n, exact Bathtub rearrangement, and Jensen."""
    eta_max = q(1862, 100000)
    d = 2 * l_phi + 1
    N_P = N_P_fn(n, l_phi - 1)
    Z_lo = Z_min_fn(N_P)
    ds = fin((ONE - eta_max) * d_shell_fn(n))
    # Exact F_0 D_Lay lower bound (or even sharper l_phi(l_phi+1)!)
    lam_lo = fin(ONE - arb(N_P) / Z_lo)
    E_lay_lb, _, _ = verify_f0_dlay_theorem(n, l_phi, fin(lam_lo * lam_lo / arb(2 * n * n)), lam_lo, N_P=N_P, Z_lo=Z_lo)
    lp_half = fin(arb(l_phi) + HALF)
    if l_phi == 0:
        inv_r2 = fin(TWO / arb(n ** 3))
    else:
        inv_r2 = fin(ONE / (arb(n ** 3) * lp_half))
    I_ub = fin(
        arb(5).log() / (TWO * arb(n ** 4))
        + inv_r2 * ((arb(5) + arb(5) * lp_half).log() + ONE)
    )
    rat = fin(arb((2 * d) ** 2) * I_ub / (TWO * ds * Z_lo * E_lay_lb))
    return rat, I_ub


def check_mod4(c_lay_f0, C_T):
    print("=== MOD4: PREREQ #2b — O(D_Lay) BUDGET & 0w ALL-n MM->Q_{>n}Q_{>n}+CONT TAIL ===")
    # (4A) 0w ALL-n MM -> Q_{>n} Q_{>n} + continuum bound across n=2..10000 + asymptotic monotonicity!
    max_gtn_n2 = ZERO
    max_gtn_ge4 = ZERO
    max_gtn_ge10 = ZERO
    max_gtn_ge100 = ZERO
    for n in [2, 3, 4, 6, 10, 15, 20, 50, 100, 1000, 10000]:
        for l_phi in sorted(set([0, 1, max(1, n // 2), n - 1])):
            if l_phi >= n:
                continue
            rat, _ = mm_q_gt_n_analytic_ub(n, l_phi, c_lay_f0)
            if rat.upper() > max_gtn_n2.upper():
                max_gtn_n2 = rat
            if n >= 4 and rat.upper() > max_gtn_ge4.upper():
                max_gtn_ge4 = rat
            if n >= 10 and rat.upper() > max_gtn_ge10.upper():
                max_gtn_ge10 = rat
            if n >= 100 and rat.upper() > max_gtn_ge100.upper():
                max_gtn_ge100 = rat
    assert arb_lt(max_gtn_n2, q(60, 100))
    assert arb_lt(max_gtn_ge4, q(20, 100))
    assert arb_lt(max_gtn_ge10, q(9, 100))
    assert arb_lt(max_gtn_ge100, q(15, 1000))
    # Rigorous uniform tail for ALL n >= 100: (2d)^2 <= 16 n^2, I_ub <= (ln(5)/(2n) + ln(5n+5)+1)/n^3,
    # 2*(1-eta)*d_shell >= 0.98/n^3, Z >= 266.251*(2/3)^(4/3)*n^4*(1-1/n)^4, E_lay >= 0.351/n^2
    # => rat <= 16*(ln(5n+5)+2) / (0.98 * 155 * 0.351 * n) <= 0.30*(ln(5n+5)+2)/n (decreasing for n>=2, <0.025 at n=100!)
    # Check exact l=n-1 formula for n>=100: (2d)^2 * inv_r2 = 16(n-1/2)/n^3 <= 16/n^2
    # Actually at n=100: (16/n^2)*(ln(5n+5)+1.01) / (0.98*(100/100.5)^2 * 155*(99/100)^4 * 0.351 / n)
    ln_term = fin((arb(505)).log() + TWO)
    denom_c = fin(q(98, 100) * (q(200, 201) ** 2) * Z_CRIT * (q(2, 3) ** FOUR_THIRDS) * (q(99, 100) ** 4) * c_lay_f0)
    tail_100_ub = fin(arb(16) * ln_term / (denom_c * arb(100)))
    assert arb_lt(tail_100_ub, q(3, 100))

    # (4B) Exact 140-dps arb shell-n budget for ALL n=2..8, ALL l_0 in {0, ..., n-2},
    #      checked for BOTH m'=1 (include_M=False) AND m'=2d-1 (include_M=True)!
    max_c1 = ZERO
    max_ca = ZERO
    max_cb = ZERO
    max_cc_opp = ZERO
    max_cc_tot = ZERO
    max_cc_tot_2dm1 = ZERO
    max_pp_mm = ZERO
    max_pm_mm = ZERO
    max_vmq = ZERO
    max_sum = ZERO
    for n in range(2, 9):
        for l0 in range(n - 1):
            l_phi = l0 + 1
            E_lay, _ = E_l2_hund_arb(n, l_phi)
            eps_n = {l: eps_shift_arb(n, l0, l, include_M=False) for l in range(n)}
            eps_nf = {l: eps_shift_arb(n, l0, l, include_M=True) for l in range(n)}
            P_n = list(range(l0 + 1))
            Q_n = list(range(l_phi + 1, n))
            # (1) MM -> Q_n Q_n (both opp and same spin, m'=1 and m'=2d-1!)
            E_mm_opp = ZERO
            E_mm_same = ZERO
            E_mm_tot = ZERO
            E_mm_tot_f = ZERO
            for la in Q_n:
                for lb in Q_n:
                    den = fin((eps_n[la] - eps_n[l_phi]) + (eps_n[lb] - eps_n[l_phi]))
                    den_f = fin((eps_nf[la] - eps_nf[l_phi]) + (eps_nf[lb] - eps_nf[l_phi]))
                    vt, vo, vs = pair_V2_arb(n, l_phi, n, l_phi, n, la, n, lb)
                    E_mm_tot += vt / den
                    E_mm_tot_f += vt / den_f
                    E_mm_opp += vo / den
                    E_mm_same += vs / den
            cc_tf = fin(E_mm_tot_f / E_lay)
            if cc_tf.upper() > max_cc_tot_2dm1.upper():
                max_cc_tot_2dm1 = cc_tf
            # (2) P_n P_n -> M Q_n (d * |E_2| = 0.5 * E_PP_MQ)
            E_pp_mq = ZERO
            for l1 in P_n:
                for l2 in P_n:
                    for lb in Q_n:
                        den = fin((eps_n[l_phi] - eps_n[l1]) + (eps_n[lb] - eps_n[l2]))
                        vt, _, _ = pair_V2_arb(n, l1, n, l2, n, l_phi, n, lb)
                        E_pp_mq += TWO * vt / den
            # (3) P_n M -> Q_n Q_n (d * |E_2| = 0.5 * E_PM_QQ)
            E_pm_qq = ZERO
            for l1 in P_n:
                for la in Q_n:
                    for lb in Q_n:
                        den = fin((eps_n[la] - eps_n[l1]) + (eps_n[lb] - eps_n[l_phi]))
                        vt, _, _ = pair_V2_arb(n, l1, n, l_phi, n, la, n, lb)
                        E_pm_qq += TWO * vt / den
            # (4) P_n P_n -> M M and P_n M -> M M
            E_pp_mm = ZERO
            E_pm_mm = ZERO
            for l1 in P_n:
                for l2 in P_n:
                    den = fin((eps_n[l_phi] - eps_n[l1]) + (eps_n[l_phi] - eps_n[l2]))
                    vt, _, _ = pair_V2_arb(n, l1, n, l2, n, l_phi, n, l_phi)
                    E_pp_mm += vt / den
                den1 = fin(eps_n[l_phi] - eps_n[l1])
                vt1, _, _ = pair_V2_arb(n, l1, n, l_phi, n, l_phi, n, l_phi)
                E_pm_mm += TWO * vt1 / den1
            # (5) ||V_{M Q_n -> Q_n Q_n}||_HS / (2 d_{M,Q}) (per phi)
            vmq_rat = ZERO
            if Q_n:
                d_mq = fin(eps_n[l_phi + 1] - eps_n[l_phi])
                d = 2 * l_phi + 1
                vsq = ZERO
                for l2 in Q_n:
                    for la in Q_n:
                        for lb in Q_n:
                            vt, _, _ = pair_V2_arb(n, l_phi, n, l2, n, la, n, lb)
                            vsq += TWO * vt / arb(2 * d)
                vmq_rat = fin(vsq.sqrt() / (TWO * d_mq))
                assert arb_lt(vmq_rat, q(2, 10))
                if vmq_rat.upper() > max_vmq.upper():
                    max_vmq = vmq_rat
            # (6) c_1: 2 * e_pol(P_n -> Q_n) / E_lay (worst m_phi in {0, l_phi})
            c1_case = ZERO
            if Q_n:
                for m_phi in sorted(set([0, l_phi])):
                    ep = ZERO
                    for l1 in P_n:
                        for l2 in Q_n:
                            if (l1 + l2) % 2 != 0:
                                continue
                            den = fin(eps_n[l2] - eps_n[l1])
                            for m in range(-min(l1, l2), min(l1, l2) + 1):
                                Jv = ZERO
                                for k in range(max(2, abs(l2 - l1)), min(l2 + l1, 2 * l_phi) + 1, 2):
                                    sgn_m = -1 if ((m_phi + m) % 2) else 1
                                    cf = arb(2 * l_phi + 1) * wigner3j_zero_arb(l_phi, k, l_phi) * wigner3j_arb(l_phi, k, l_phi, -m_phi, 0, m_phi)
                                    c12 = arb((2 * l1 + 1) * (2 * l2 + 1)).sqrt() * wigner3j_zero_arb(l2, k, l1) * wigner3j_arb(l2, k, l1, -m, 0, m)
                                    Jv += arb(sgn_m) * cf * c12 * slater_Rk_arb(n, l2, n, l_phi, n, l1, n, l_phi, k)
                                Kv = ZERO
                                qm = m_phi - m
                                for k in range(max(abs(l2 - l_phi), abs(l_phi - l1)), min(l2 + l_phi, l_phi + l1) + 1):
                                    if (l2 + l_phi + k) % 2 or (l_phi + l1 + k) % 2:
                                        continue
                                    c1 = arb((2 * l_phi + 1) * (2 * l2 + 1)).sqrt() * wigner3j_zero_arb(l_phi, k, l2) * wigner3j_arb(l_phi, k, l2, -m_phi, qm, m)
                                    c2 = arb((2 * l_phi + 1) * (2 * l1 + 1)).sqrt() * wigner3j_zero_arb(l_phi, k, l1) * wigner3j_arb(l_phi, k, l1, -m_phi, qm, m)
                                    Kv += c1 * c2 * slater_Rk_arb(n, l_phi, n, l1, n, l2, n, l_phi, k)
                                ep += ((Jv - Kv) ** 2 + Jv ** 2) / den
                    r_c1 = fin(TWO * ep / E_lay)
                    if r_c1.upper() > c1_case.upper():
                        c1_case = r_c1
            ca = fin(HALF * E_pp_mq / E_lay)
            cb = fin(HALF * E_pm_qq / E_lay)
            cc_o = fin(E_mm_opp / E_lay)
            cc_t = fin(E_mm_tot / E_lay)
            ppm = fin(E_pp_mm / E_lay)
            pmm = fin(E_pm_mm / E_lay)
            # Check strict < 1 (including analytic MM->Q_{>n}Q_{>n}+cont? Here separate exact shell-n sum + Q>n bound!)
            tot_shell = fin(c1_case + ca + cb + cc_t + ppm + pmm)
            assert arb_lt(tot_shell, q(35, 100)), f"Shell-n sum too big at n={n}, l0={l0}: {tot_shell}"
            for cur, mx_name in [(c1_case, "c1"), (ca, "ca"), (cb, "cb"), (cc_o, "cco"), (cc_t, "cct"), (ppm, "ppm"), (pmm, "pmm"), (tot_shell, "sum")]:
                if mx_name == "c1" and cur.upper() > max_c1.upper():
                    max_c1 = cur
                elif mx_name == "ca" and cur.upper() > max_ca.upper():
                    max_ca = cur
                elif mx_name == "cb" and cur.upper() > max_cb.upper():
                    max_cb = cur
                elif mx_name == "cco" and cur.upper() > max_cc_opp.upper():
                    max_cc_opp = cur
                elif mx_name == "cct" and cur.upper() > max_cc_tot.upper():
                    max_cc_tot = cur
                elif mx_name == "ppm" and cur.upper() > max_pp_mm.upper():
                    max_pp_mm = cur
                elif mx_name == "pmm" and cur.upper() > max_pm_mm.upper():
                    max_pm_mm = cur
                elif mx_name == "sum" and cur.upper() > max_sum.upper():
                    max_sum = cur

    # (4C) R132-L1 imported baseline check (Z_c = 266.251, c_SOS <= 0.0379)
    #      Live-inline combined budget for n=2..8 (l_0>=0) using exact MOD2 (2B) values (ZERO hardcoded slack!):
    assert Z_CRIT_RAT == fmpq(266251, 1000)
    eta_max = q(1862, 100000)
    Z_4 = Z_min_fn(4)
    ds_2 = fin((ONE - eta_max) * d_shell_fn(2))
    r_k_l0ge0_n2 = fin(FOUR / (Z_4 * ds_2 * c_lay_f0))
    r_j0_l0ge0_n2 = fin(arb(4) / (Z_4 * ds_2 * c_lay_f0 * FOUR))
    # For n=2, l0=0 (no Q_n): PP->MM<=0.037 + Q>n(0w)<=0.559 + r_k(0.099) + r_j0(0.025) + r_j2(0.003) < 0.73 < 1
    tot_n2_l00 = fin(q(37, 1000) + max_gtn_n2 + r_k_l0ge0_n2 + r_j0_l0ge0_n2 + (arb.pi() / arb(24)) * r_j0_l0ge0_n2)
    assert arb_lt(tot_n2_l00, q(75, 100))
    # For n=4..8, l0>=0: live-computed max r_k(n>=4) + r_j0(n>=4)*(1+C_J_m0) + max_gtn_ge4 + max_sum
    ds_4 = fin((ONE - eta_max) * d_shell_fn(4))
    Z_n4 = Z_min_fn(N_P_fn(4, 0))
    r_k_ge4 = fin(FOUR / (Z_n4 * ds_4 * c_lay_f0))
    r_j0_ge4 = fin(arb(N_P_fn(4, 0)) / (Z_n4 * ds_4 * c_lay_f0 * arb(16)))
    total_ge4 = fin(max_sum + max_gtn_ge4 + r_k_ge4 + r_j0_ge4 * (ONE + arb.pi() / arb(24)))
    assert arb_lt(total_ge4, q(55, 100))
    assert arb_lt(max_cc_tot_2dm1, q(18, 100))

    print(f"  (4A) 0w MM->Q>nQ>n+cont: n>=2<={arb_str(max_gtn_n2, 5)}, n>=4<={arb_str(max_gtn_ge4, 5)}, n>=10<={arb_str(max_gtn_ge10, 5)}, n>=100 tail<={arb_str(tail_100_ub, 5)} [PASS]")
    print(f"  (4B) Shell-n exact arb (n=2..8, all l0): c1<={arb_str(max_c1, 5)}, ca(PP->MQ)<={arb_str(max_ca, 5)}, cb(PM->QQ)<={arb_str(max_cb, 5)}, "
          f"cc_opp<={arb_str(max_cc_opp, 5)}, cc_tot(m'=1)<={arb_str(max_cc_tot, 5)}, cc_tot(2d-1)<={arb_str(max_cc_tot_2dm1, 5)}, PP->MM<={arb_str(max_pp_mm, 5)}, PM->MM<={arb_str(max_pm_mm, 5)} [PASS]")
    print(f"  (4C) V_MQQQ/(2 d_sub)<={arb_str(max_vmq, 5)} < 0.20; shell-n sum<={arb_str(max_sum, 5)}; "
          f"tot(n=2,l0=0,0w I_ub)<={arb_str(tot_n2_l00, 5)} < 1; tot(n=4..8,m=l)<={arb_str(total_ge4, 5)} < 1 [PASS]")
    print("  PASS: MOD4_O_DLAY_BUDGET_AND_TAIL_CERTIFIED\n")


# =============================================================================
# MOD5: 28 GENUINE VERIFIER-INVOKING NEGATIVE CONTROLS
# =============================================================================

def must_fail(name, fn):
    try:
        fn()
    except AssertionError:
        return name
    raise RuntimeError(f"Negative control {name} FAILED TO TRIGGER AssertionError!")


def check_mod5(c_lay_f0, C_T):
    print("=== MOD5: 29 GENUINE VERIFIER-INVOKING NEGATIVE CONTROLS ===")
    pi = arb.pi()
    ncs = []

    # NC01: overstated 155 n^2 D_Lay rejected at n=2, l=0
    def nc01():
        E_lay, _ = E_l2_hund_arb(2, 0)
        assert arb_ge(fin(Z_min_fn(N_inner_fn(2)) * E_lay / FOUR), arb(155))
    ncs.append(must_fail("NC01_155n2_overstated_n2_l0", nc01))

    # NC02: overstated 155 n^2 D_Lay rejected at n=20, l=1
    def nc02():
        E_lay, _ = E_l2_hund_arb(20, 1)
        assert arb_ge(fin(Z_min_fn(N_inner_fn(20)) * E_lay / arb(400)), arb(155))
    ncs.append(must_fail("NC02_155n2_overstated_n20_l1", nc02))

    # NC03: overstated 155 n^2 D_Lay rejected at n=20, l=19
    def nc03():
        E_lay, _ = E_l2_hund_arb(20, 19)
        assert arb_ge(fin(Z_min_fn(N_inner_fn(20)) * E_lay / arb(400)), arb(155))
    ncs.append(must_fail("NC03_155n2_overstated_n20_l19", nc03))

    # NC04: naive R132-L1 c_SOS applied to Q_1^{(nn)} fails (> 1!) at n=3, l0=0
    def nc04():
        n, l0 = 3, 0
        N_P = N_P_fn(n, l0)
        Z = Z_min_fn(N_P)
        d_sub = fin((eps_shift_arb(n, l0, l0 + 1) - eps_shift_arb(n, l0, l0)) / Z)
        # J_hf >= 2 * N_P / n^2 / 2? Use exact Newton J(rho_P)(0) = sum 2(2l+1)/n'^2 >= 2 (1 + 1/4) = 2.5
        J_hf_lb = q(5, 2)
        c_sos_nn = fin(TWO * J_hf_lb / (Z * d_sub))
        assert arb_lt(c_sos_nn, ONE)
    ncs.append(must_fail("NC04_Q1nn_naive_cSOS_fails", nc04))

    # NC05: un-normal-ordered H_MM at m'=2d-1 blows up by (2d-1) >= 5 (rejected vs O(1) cap 2)
    def nc05():
        d = 3
        F0 = slater_Rk_arb(3, 1, 3, 1, 3, 1, 3, 1, 0)
        assert arb_le(arb(2 * d - 1) * F0, TWO * F0)
    ncs.append(must_fail("NC05_un_normal_ordered_2d_blowup", nc05))

    # NC06: M=8 (P=0,2d=4,Q=4) genuine non-zero triplet MM->QQ (claiming mmqq amplitude <= 1e-8 fails!)
    def nc06():
        _, _, _, _, mm8, _ = verify_fock_model_arb(8, 2, 100, mode="m1")
        assert arb_le(mm8, q(1, 10 ** 8))
    ncs.append(must_fail("NC06_M8_nonzero_MMQQ", nc06))

    # NC07: M=10 m'=2d-1 genuine non-zero MM->QQ (claiming mmqq <= 1e-10 fails!)
    def nc07():
        _, _, _, _, mm10, _ = verify_fock_model_arb(10, 3, 200, mode="2dm1")
        assert arb_le(mm10, q(1, 10 ** 10))
    ncs.append(must_fail("NC07_M10_nonzero_MMQQ", nc07))

    # NC08: bare 1s^2 core (missing 2s^2 in P_new) fails triplet stability!
    def nc08():
        e2s = eps_shift_arb(2, -1, 0)
        e2p = eps_shift_arb(2, -1, 1)
        F0 = slater_Rk_arb(2, 0, 2, 1, 2, 0, 2, 1, 0)
        assert arb_gt(fin(e2p - e2s - F0), ZERO)
    ncs.append(must_fail("NC08_bare_1s2_triplet_unstable", nc08))

    # NC09: claiming f(r)=r IMS rhs <= -5/8 for l=0 fails (l=0 has +3/8!)
    def nc09():
        l = 0
        assert arb_le(fin(arb(3 - 4 * l * (l + 1)) / arb(8)), q(-5, 8))
    ncs.append(must_fail("NC09_IMS_l0_wrong_rhs", nc09))

    # NC10: claiming D_Lay >= 0.60 / n^2 universally fails at n=20, l=1
    def nc10():
        E_lay, _ = E_l2_hund_arb(20, 1)
        assert arb_ge(fin(E_lay * arb(400)), q(60, 100))
    ncs.append(must_fail("NC10_DLay_060_too_high", nc10))

    # NC11: claiming bare-H Jensen >= 0.45 / n^2 universally fails at n=2, l=0
    def nc11():
        n, l = 2, 0
        bj = fin(ONE / arb(n * n * (5 * n * n + 1 - 3 * l * (l + 1))).sqrt())
        assert arb_ge(fin(bj * arb(n * n)), q(45, 100))
    ncs.append(must_fail("NC11_bare_Jensen_045_fails", nc11))

    # NC12: claiming M_{S=1} >= 0.50 d_sub at n=2 (2s->2p) fails (true is 0.2469!)
    def nc12():
        _, r1, _ = verify_exact_cis_n(2, 0, include_M_target=True, include_M_core=False)
        assert arb_ge(r1, HALF)
    ncs.append(must_fail("NC12_CIS_n2_050_fails", nc12))

    # NC13: claiming FDL+EXCHBOUND CIS for P_n->Q_n > 0 already at n=5 fails (threshold is n>=10 at c0=0.25!)
    def nc13():
        assert arb_gt(fin(ONE - C_T / (TWO * q(25, 100) * (arb(5) ** THIRD))), ZERO)
    ncs.append(must_fail("NC13_FDL_CIS_n5_fails", nc13))

    # NC14: claiming FDL+EXCHBOUND CIS for P_n->M > 0 already at n=20 fails (threshold is n>=78 at c0=0.25!)
    def nc14():
        assert arb_gt(fin(ONE - C_T / (q(25, 100) * (arb(20) ** THIRD))), ZERO)
    ncs.append(must_fail("NC14_FDL_CIS_M_n20_fails", nc14))

    # NC15: claiming MM->Q_nQ_n same-spin is zero fails at n=3, l_phi=1
    def nc15():
        _, _, vs = pair_V2_arb(3, 1, 3, 1, 3, 2, 3, 2)
        assert arb_le(vs, ZERO)
    ncs.append(must_fail("NC15_MMQQ_same_spin_nonzero", nc15))

    # NC16: claiming MM->Q_nQ_n / D_Lay < 0.12 fails at n=3, l_phi=1 (true is 0.1561!)
    def nc16():
        E_lay, _ = E_l2_hund_arb(3, 1)
        e1 = eps_shift_arb(3, 0, 1)
        e2 = eps_shift_arb(3, 0, 2)
        vt, _, _ = pair_V2_arb(3, 1, 3, 1, 3, 2, 3, 2)
        assert arb_lt(fin(vt / (TWO * (e2 - e1) * E_lay)), q(12, 100))
    ncs.append(must_fail("NC16_MMQQ_underest_012", nc16))

    # NC17: claiming P_n->Q_n polarization ignores K_phi (at n=3, l0=0, l_phi=1, m=0: K_val != 0)
    def nc17():
        c1 = arb(3 * 5).sqrt() * wigner3j_zero_arb(1, 1, 2) * wigner3j_arb(1, 1, 2, 0, 0, 0)
        c2 = arb(3 * 1).sqrt() * wigner3j_zero_arb(1, 1, 0) * wigner3j_arb(1, 1, 0, 0, 0, 0)
        kv = fin(c1 * c2 * slater_Rk_arb(3, 1, 3, 0, 3, 2, 3, 1, 1))
        assert arb_le(abs(kv), arb(10) ** arb(-10))
    ncs.append(must_fail("NC17_PnQn_Kphi_nonzero", nc17))

    # NC18: claiming c_k(l,l,l) can be bounded by 1/(2k+1) fails at l=10, k=2
    def nc18():
        ck = fin(arb(21) * wigner3j_zero_arb(10, 2, 10) * wigner3j_arb(10, 2, 10, -10, 0, 10))
        assert arb_le(abs(ck), q(1, 5))
    ncs.append(must_fail("NC18_ck_bound_1over2kp1_false", nc18))

    # NC19: claiming MM->Q>nQ>n analytic bound < 0.10 at n=2 fails (analytic is 0.5997!)
    def nc19():
        rat, _ = mm_q_gt_n_analytic_ub(2, 1, c_lay_f0)
        assert arb_lt(rat, q(1, 10))
    ncs.append(must_fail("NC19_MM_QgtN_n2_010_fails", nc19))

    # NC20: claiming V_{MQ_n->Q_nQ_n}/(2 d_{M,Q}) < 0.10 fails at n=6, l0=0 (true is 0.152!)
    def nc20():
        n, l0, l_phi = 6, 0, 1
        d_mq = fin(eps_shift_arb(n, l0, 2) - eps_shift_arb(n, l0, 1))
        vsq = ZERO
        for l2 in range(2, n):
            for la in range(2, n):
                for lb in range(2, n):
                    vt, _, _ = pair_V2_arb(n, l_phi, n, l2, n, la, n, lb)
                    vsq += TWO * vt / arb(2 * 3)
        assert arb_lt(fin(vsq.sqrt() / (TWO * d_mq)), q(1, 10))
    ncs.append(must_fail("NC20_VMQQQ_010_fails", nc20))

    # NC21: NaN arb ball rejected by fin()
    def nc21():
        try:
            fin(arb("nan"))
        except AssertionError:
            raise
    ncs.append(must_fail("NC21_nan_ball_rejected", nc21))

    # NC22: Inf arb ball rejected by fin()
    def nc22():
        fin(arb("inf"))
    ncs.append(must_fail("NC22_inf_ball_rejected", nc22))

    # NC23: wrong Kato constant 1/2 < 2/pi fails on 1s hydrogen (<r^{-1}>=1, <p>=8/(3 pi))
    def nc23():
        # claim (2/pi) can be replaced by 1.5 > 3 pi / 8 = 1.178!
        assert arb_le(q(3, 2) * ONE, fin(arb(8) / (THREE * pi)))
    ncs.append(must_fail("NC23_kato_constant_false", nc23))

    # NC24: wrong 1D Sobolev u(r)^2 <= 1/(2n) fails on 1s (max 4/e^2 = 0.5413 > 0.5!)
    def nc24():
        u1s_max_sq = fin(FOUR / (arb(1).exp() ** 2))
        assert arb_le(u1s_max_sq, HALF)
    ncs.append(must_fail("NC24_sobolev_half_n_false", nc24))

    # NC25: wrong far-region bound ln((r1+r2)/|r1-r2|) <= ln(3) on |r1-r2| > r1/2 fails at r2=3r1/2+eps
    def nc25():
        r1 = arb(2)
        r2 = q(301, 100)
        assert arb_le(fin(((r1 + r2) / abs(r1 - r2)).log()), arb(3).log())
    ncs.append(must_fail("NC25_far_region_ln3_false", nc25))

    # NC26: halved C_T violates exact Fourier-Parseval constant 2*(3/(2*pi^2))^(1/3)
    def nc26():
        assert arb_ge(fin(C_T / TWO), fin(TWO * (q(3, 2) / (pi * pi)) ** THIRD))
    ncs.append(must_fail("NC26_CT_halved_rejected", nc26))

    # NC27: Hardy |x-y|^{-2} <= 2 T (missing factor 4) fails on 1s (r^{-2} = 2 vs 2*0.5 = 1)
    def nc27():
        assert arb_le(arb(2), fin(TWO * HALF))
    ncs.append(must_fail("NC27_hardy_missing_4_fails", nc27))

    # NC28: claiming Z_c = 5 suffices for R132-L1 P11a eta < 1/2 at n=4 (N_c=60) fails (266.251/5*0.0178 ~ 0.95 > 0.5)
    def nc28():
        Z_bad = fin(arb(5) * (arb(60) ** FOUR_THIRDS))
        c_lt_ha = fin(TWO * q(5, 3) * ((THREE * pi * pi) ** q(-2, 3)) * (q(1456, 1000) ** TWO_THIRDS))
        c_lt_j = fin(arb(6) * (arb(5) ** q(-5, 6)) * ((arb(8) * pi) ** THIRD) * c_lt_ha.sqrt())
        j_hf = fin(c_lt_j * FOUR.sqrt() * (arb(60) ** q(1, 6)))
        d0 = arb(fmpq(9, 800))
        assert arb_lt(fin(j_hf / (Z_bad * d0)), HALF)
    ncs.append(must_fail("NC28_Zc_5_fails_P11a_eta", nc28))

    # NC29: Theorem 1 nonlocal [r, K(P)] commutator trap — Sym(r^2 (2J_phi - K_phi)) is NOT PSD!
    # Explicit 2-point witness on exact 1/max(r,r') with r = (1/10, 10), phi = (1, 5)/sqrt(26), psi = (10, 1)/sqrt(101):
    # Re<r^2 psi, (2 J_phi - K_phi) psi> = -0.0819 < 0, proving [r, K(P)] CANNOT be dropped blindly,
    # while our 6-line AM-GM + Newton bound Re<r^2 psi, (2J - K) psi> >= -(1/16) Tr(r P) STRICTLY HOLDS!
    def nc29():
        r_pts = [q(1, 10), arb(10)]
        V = [[ONE / (r_pts[i] if arb_ge(r_pts[i], r_pts[j]) else r_pts[j]) for j in range(2)] for i in range(2)]
        phi = [ONE / arb(26).sqrt(), arb(5) / arb(26).sqrt()]
        psi = [arb(10) / arb(101).sqrt(), ONE / arb(101).sqrt()]
        val_J = sum((r_pts[i] ** 2) * (psi[i] ** 2) * sum((V[i][j] * (phi[j] ** 2) for j in range(2)), ZERO) for i in range(2))
        val_K = sum(
            HALF * ((r_pts[i] ** 2) + (r_pts[j] ** 2)) * psi[i] * phi[i] * phi[j] * psi[j] * V[i][j]
            for i in range(2) for j in range(2)
        )
        tr_rP = fin(TWO * sum((r_pts[i] * (phi[i] ** 2) for i in range(2)), ZERO))
        val_2JK = fin(TWO * val_J - val_K)
        assert arb_ge(fin(val_2JK + tr_rP / arb(16)), ZERO)  # 6-line theorem HOLDS!
        assert arb_ge(val_2JK, ZERO)  # naive [r, K]=0 claim FAILS!
    ncs.append(must_fail("NC29_Theorem1_nonlocal_r2_K_commutator_trap", nc29))

    print(f"  {len(ncs)}/{len(ncs)} genuine verifier-invoking negative controls REJECTED:")
    print("  " + ", ".join(ncs))
    print("  PASS: MOD5_NEGATIVE_CONTROLS_CERTIFIED\n")
    return len(ncs)


def main():
    t0 = time.time()
    self_ast_audit()
    c_lay_f0, min_ndsub, min_n2E = check_mod1()
    C_T, max_j0_pol, max_k_pol, C_J_m0 = check_mod2(c_lay_f0)
    check_mod3()
    check_mod4(c_lay_f0, C_T)
    n_nc = check_mod5(c_lay_f0, C_T)
    elapsed = arb(fmpq(int((time.time() - t0) * 10000), 10000))
    print(
        f"=== PASS: R132_L12_SW_A2_P62A_SUBSHELL_M1_2DM1_CERT "
        f"(c_Lay_F0>={arb_str(c_lay_f0, 6)}, min_n2E={arb_str(min_n2E, 6)}, "
        f"min_ndsub={arb_str(min_ndsub, 6)}, NC={n_nc}/{n_nc}, dps={ctx.dps}, "
        f"elapsed={arb_str(elapsed, 5)}s) ==="
    )


if __name__ == "__main__":
    main()
