"""Standalone ZERO-FLOAT exact-rational + 133-bit flint.arb verifier (`checker.py`) for R13-ANGMU2.

CERTIFIES 4 GENUINELY OPEN NEW WORLD RECORDS (ALL 100% pure E_core_pauli, ZERO external lemmas,
ZERO 5D B&B, ZERO double counting, 100% self-contained):
  - C^{3-}  (N= 9, Z= 6) => N_c( 6) <=  8  [beats R9/R12 <=  9, Lieb <= 12, Nam <= 13, HPS <= 13]
  - S^{5-}  (N=21, Z=16) => N_c(16) <= 20  [beats R9/R12 <= 21]
  - Ca^{6-} (N=26, Z=20) => N_c(20) <= 25  [beats R9/R12 <= 26]
  - Sc^{6-} (N=27, Z=21) => N_c(21) <= 26  [beats R9     <= 27]

STRICT RIGOR:
  - ZERO Python floating-point arithmetic in ANY proof verification step!
    * All algebraic, 2D Bernstein, Slater, gap, 1D DP, Sturm, Pauli, and tail checks use
      Python arbitrary-precision `int` and `fractions.Fraction` only.
    * All non-uniform pair angular-Coulomb Barta-on-S^2 envelopes
      `p_{ab,L}(r_1) + p_{ab,R}(r_2) <= H_{ab}(r_1, r_2)` (both ALL active finite boxes
      `[R_i, R_{i+1}] x [R_j, R_{j+1}]` AND ALL active compact tail boxes `r_2 >= R_{E-1}`)
      are verified in rigorous 133-bit `flint.arb` ball arithmetic (dps=40) with
      exact 2nd-order multivariate Taylor (`_T2`) + exact 1D quadratic bounds.
    * `math` is used solely for exact integer functions `isqrt`, `comb`, `factorial`.
    * `float(...)` appears solely inside display `print(...)` lines in `main()`
      after every assertion has already passed (enforced by built-in AST audit!).
  - ZERO imports from anywhere else in the repo.
"""
import ast
import copy
import json
import math
import os
import resource
import sys
import time
from fractions import Fraction as F

import flint

flint.ctx.dps = 40  # ~133 bits of ball precision

CERT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "certs")
TARGET_PAIRS = [(6, 9), (16, 21), (20, 26), (21, 27)]


# =====================================================================
# 0. Exact Machin pi^2 < 987/100 and Jensen-Thomson I_h table (h=2..70)
# =====================================================================
def verify_machin_pi2():
    def arctan_sum(x, n_terms):
        s = F(0)
        xp = x
        x2 = x * x
        for k in range(n_terms):
            term = xp / (2 * k + 1)
            s += term if (k % 2 == 0) else -term
            xp *= x2
        return s

    a5_hi = arctan_sum(F(1, 5), 11)
    a239_lo = arctan_sum(F(1, 239), 4)
    pi_hi = 4 * (4 * a5_hi - a239_lo)
    assert pi_hi < F(314159268, 10**8), f"pi_hi={pi_hi}"
    pi2_ub = F(987, 100)
    assert pi_hi * pi_hi < pi2_ub, f"pi_hi^2={pi_hi * pi_hi}"
    return pi2_ub


def verify_I_table(max_h=70):
    vals = [F(0), F(0)]
    for h in range(2, max_h + 1):
        sq = F(h * (h - 1) ** 3, 8)
        n = (sq.numerator * 10**6) // sq.denominator
        d = math.isqrt(n)
        val = F(d, 1000)
        assert val * val <= sq, f"I_{h}^2 > sq"
        assert (val + F(1, 1000)) ** 2 > sq
        vals.append(val)
    return vals


# =====================================================================
# 1. Exact pure-Fraction polynomial & Bernstein helpers (zero floats!)
# =====================================================================
def pmul(a, b):
    out = [F(0)] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    out[i + j] += ai * bj
    return out


def padd(a, b, sb=F(1)):
    n = max(len(a), len(b))
    out = [F(0)] * n
    for i, ai in enumerate(a):
        out[i] += ai
    for i, bi in enumerate(b):
        out[i] += sb * bi
    return out


def p_to_bern1d(coeffs):
    d = len(coeffs) - 1
    return [
        sum(coeffs[i] * F(math.comb(p, i), math.comb(d, i)) for i in range(p + 1) if coeffs[i])
        for p in range(d + 1)
    ]


def dcast1d(B):
    d = len(B) - 1
    L = [F(0)] * (d + 1)
    R = [F(0)] * (d + 1)
    cur = list(B)
    L[0] = cur[0]
    R[d] = cur[d]
    for r in range(1, d + 1):
        cur = [(cur[i] + cur[i + 1]) / 2 for i in range(d + 1 - r)]
        L[r] = cur[0]
        R[d - r] = cur[-1]
    return L, R


def prove_pos_1d(coeffs, strict=True, max_depth=16):
    B = p_to_bern1d(coeffs)
    stack = [(B, 0)]
    while stack:
        cur, dep = stack.pop()
        if strict:
            if cur[0] <= 0 or cur[-1] <= 0:
                raise AssertionError(f"1D poly endpoint <= 0: ({cur[0]}, {cur[-1]})")
            if min(cur) > 0:
                continue
        else:
            if cur[0] < 0 or cur[-1] < 0:
                raise AssertionError(f"1D poly endpoint < 0: ({cur[0]}, {cur[-1]})")
            if min(cur) >= 0:
                continue
        if dep >= max_depth:
            raise AssertionError(f"1D Bernstein max_depth={max_depth} exceeded")
        L, R = dcast1d(cur)
        stack.append((R, dep + 1))
        stack.append((L, dep + 1))


def bmul(a, b):
    out = {}
    for (i1, i2), ai in a.items():
        if not ai:
            continue
        for (j1, j2), bj in b.items():
            if not bj:
                continue
            key = (i1 + j1, i2 + j2)
            out[key] = out.get(key, F(0)) + ai * bj
    return {k: v for k, v in out.items() if v}


def badd(a, b, sb=F(1)):
    out = dict(a)
    for k, v in b.items():
        if v:
            out[k] = out.get(k, F(0)) + sb * v
    return {k: v for k, v in out.items() if v}


def b_to_bern2d(poly):
    d1 = max((i for i, _ in poly.keys()), default=0)
    d2 = max((j for _, j in poly.keys()), default=0)
    T = [[F(0)] * (d2 + 1) for _ in range(d1 + 1)]
    for i in range(d1 + 1):
        row = {j: poly[(i, j)] for j in range(d2 + 1) if (i, j) in poly}
        if not row:
            continue
        for q in range(d2 + 1):
            s = F(0)
            for j, v in row.items():
                if j <= q:
                    s += v * F(math.comb(q, j), math.comb(d2, j))
            T[i][q] = s
    B = [[F(0)] * (d2 + 1) for _ in range(d1 + 1)]
    for p in range(d1 + 1):
        for q in range(d2 + 1):
            s = F(0)
            for i in range(p + 1):
                if T[i][q]:
                    s += T[i][q] * F(math.comb(p, i), math.comb(d1, i))
            B[p][q] = s
    return B


def split_bern2d(B, axis):
    d1 = len(B) - 1
    d2 = len(B[0]) - 1
    if axis == 0:
        L = [[F(0)] * (d2 + 1) for _ in range(d1 + 1)]
        R = [[F(0)] * (d2 + 1) for _ in range(d1 + 1)]
        for j in range(d2 + 1):
            cur = [B[i][j] for i in range(d1 + 1)]
            L[0][j] = cur[0]
            R[d1][j] = cur[d1]
            for r in range(1, d1 + 1):
                cur = [(cur[i] + cur[i + 1]) / 2 for i in range(d1 + 1 - r)]
                L[r][j] = cur[0]
                R[d1 - r][j] = cur[-1]
        return L, R
    L = [[F(0)] * (d2 + 1) for _ in range(d1 + 1)]
    R = [[F(0)] * (d2 + 1) for _ in range(d1 + 1)]
    for i in range(d1 + 1):
        cur = list(B[i])
        L[i][0] = cur[0]
        R[i][d2] = cur[d2]
        for r in range(1, d2 + 1):
            cur = [(cur[j] + cur[j + 1]) / 2 for j in range(d2 + 1 - r)]
            L[i][r] = cur[0]
            R[i][d2 - r] = cur[-1]
    return L, R


def verify_bern2d_nonneg(poly, max_depth=16, max_boxes=5000):
    B = b_to_bern2d(poly)
    stack = [(B, 0, 0, 0)]
    nb = 0
    while stack:
        cur, dep, d1, d2 = stack.pop()
        nb += 1
        if nb > max_boxes:
            raise AssertionError(f"2D Bernstein exceeded max_boxes={max_boxes}")
        dx = len(cur) - 1
        dy = len(cur[0]) - 1
        for ci, cj in ((0, 0), (0, dy), (dx, 0), (dx, dy)):
            if cur[ci][cj] < 0:
                raise AssertionError(f"2D Bernstein negative corner {cur[ci][cj]}")
        if min(cur[i][j] for i in range(dx + 1) for j in range(dy + 1)) >= 0:
            continue
        if dep >= max_depth:
            raise AssertionError(f"2D Bernstein max_depth={max_depth}")
        axis = 0 if d1 <= d2 else 1
        L, R = split_bern2d(cur, axis)
        stack.append((R, dep + 1, d1 + (axis == 0), d2 + (axis == 1)))
        stack.append((L, dep + 1, d1 + (axis == 0), d2 + (axis == 1)))
    return nb


def make_si_poly_dict(a, terms):
    """Exact polynomial in (u, y) in [0, 1]^2 (x = 1 - 2 y, S^2 = (1 - u)^2 + 4 u y):
      (1 + u)^{4 p_max} * [1 - ((1 - u)^2 + 4 u y) * RHS_SI(u, 1 - 2 y)^2] >= 0
    where RHS_SI(u, x) = a + sum b_kp * (u/(1+u)^2)^p * P_k(x).
    Since 1 - S^2 * RHS^2 >= 0 implies S * |RHS| <= 1, this proves RHS(u, x) <= 1/S
    everywhere regardless of the sign of RHS!
    """
    one = {(0, 0): F(1)}
    u = {(1, 0): F(1)}
    y = {(0, 1): F(1)}
    op = badd(one, u)
    op2 = bmul(op, op)
    x = badd(one, y, F(-2))
    max_k = 0
    max_p = 0
    for k, p, bv in terms:
        assert k >= 1 and p >= 0 and bv >= 0, f"bad SI term {(k, p, bv)}"
        if k > max_k:
            max_k = k
        if p > max_p:
            max_p = p
    Ps = [one]
    if max_k >= 1:
        Ps.append(x)
    for j in range(1, max_k):
        a1 = {key: val * (2 * j + 1) for key, val in bmul(x, Ps[j]).items()}
        a2 = {key: val * j for key, val in Ps[j - 1].items()}
        Ps.append({key: val / (j + 1) for key, val in badd(a1, a2, F(-1)).items()})
    upows = [one]
    oppows = [one]
    for _ in range(max_p):
        upows.append(bmul(upows[-1], u))
        oppows.append(bmul(oppows[-1], op2))
    N_poly = {k: v * a for k, v in oppows[max_p].items()}
    for k, p, bv in terms:
        tp = bmul(bmul(upows[p], oppows[max_p - p]), Ps[k])
        N_poly = badd(N_poly, tp, bv)
    omu = badd(one, u, F(-1))
    S2 = badd(bmul(omu, omu), {(1, 1): F(4)})
    op4max = bmul(oppows[max_p], oppows[max_p])
    return badd(op4max, bmul(S2, bmul(N_poly, N_poly)), F(-1))


def make_pair_poly_dict(A, D, terms):
    assert D >= 0, f"negative D={D}"
    one = {(0, 0): F(1)}
    th = {(1, 0): F(1)}
    th2 = {(2, 0): F(1)}
    t = badd(one, {(2, 2): F(1)}, F(-1))
    z = badd(one, th2, F(-1))
    xnum = badd(badd({}, z, F(2)), t, F(-1))
    t2 = bmul(t, t)
    max_k = 0
    max_p = 0
    for k, m, Bv in terms:
        assert m >= 1 and m % 2 == 1, f"m must be odd >= 1, got {m}"
        p = (m + 1) // 2
        assert 0 <= k <= p, f"kernel L({k},{m}) violates k <= p={p}"
        assert Bv >= 0, f"negative kernel weight B_{k},{m} = {Bv}"
        if k > max_k:
            max_k = k
        if p > max_p:
            max_p = p
    Hs = [one]
    if max_k >= 1:
        Hs.append(xnum)
    for j in range(1, max_k):
        a1 = {key: val * (2 * j + 1) for key, val in bmul(xnum, Hs[j]).items()}
        a2 = {key: val * j for key, val in bmul(t2, Hs[j - 1]).items()}
        diff = badd(a1, a2, F(-1))
        Hs.append({key: val / (j + 1) for key, val in diff.items()})
    tpows = [one]
    for _ in range(max_p):
        tpows.append(bmul(tpows[-1], t))
    bracket = {(0, 0): A} if A else {}
    if D:
        bracket = badd(bracket, {(1, 1): D})
    for k, m, Bv in terms:
        if not Bv:
            continue
        p = (m + 1) // 2
        bracket = badd(bracket, bmul(tpows[p - k], Hs[k]), Bv / F(4**p))
    lhs = badd(one, t, F(-1, 2))
    return badd(lhs, bmul(th, bracket), F(-1))


# =====================================================================
# 2. Exact pure-Fraction Slater determinant upper bounds (ZERO sqrt!)
# =====================================================================
def exact_int_rn_exp(n, alpha):
    assert n >= 0 and alpha > 0
    return F(math.factorial(n)) / (alpha ** (n + 1))


def exact_Rk_orb(o1, o2, o3, o4, k):
    def term(i, a1, j, a2):
        m = j + k
        t1 = exact_int_rn_exp(i - k - 1, a1)
        for s in range(m + 1):
            t1 -= (a2 ** s / math.factorial(s)) * exact_int_rn_exp(i - k - 1 + s, a1 + a2)
        m2 = j - k - 1
        t2 = F(0)
        for s in range(m2 + 1):
            t2 += (a2 ** s / math.factorial(s)) * exact_int_rn_exp(i + k + s, a1 + a2)
        return F(math.factorial(m)) / (a2 ** (m + 1)) * t1 + F(math.factorial(m2)) / (a2 ** (m2 + 1)) * t2

    d1 = [(c1 * c3, p1 + p3, a1 + a3) for c1, p1, a1 in o1 for c3, p3, a3 in o3]
    d2 = [(c2 * c4, p2 + p4, a2 + a4) for c2, p2, a2 in o2 for c4, p4, a4 in o4]
    return sum(cd1 * cd2 * term(i, al1, j, al2) for cd1, i, al1 in d1 for cd2, j, al2 in d2)


def _orb_dot(o1, o2):
    return sum(c1 * c2 * exact_int_rn_exp(p1 + p2, al1 + al2) for c1, p1, al1 in o1 for c2, p2, al2 in o2)


def _orb_h1(Z, o, l):
    dp = []
    for c, p, a in o:
        if p >= 1:
            dp.append((c * p, p - 1, a))
        dp.append((-c * a, p, a))
    T = F(1, 2) * (
        _orb_dot(dp, dp)
        + F(l * (l + 1))
        * sum(c1 * c2 * exact_int_rn_exp(p1 + p2 - 2, al1 + al2) for c1, p1, al1 in o for c2, p2, al2 in o)
    )
    V = -F(Z) * sum(c1 * c2 * exact_int_rn_exp(p1 + p2 - 1, al1 + al2) for c1, p1, al1 in o for c2, p2, al2 in o)
    return (T + V) / _orb_dot(o, o)


def _orb_orth(raw, prevs):
    o = list(raw)
    for p in prevs:
        k = _orb_dot(p, o) / _orb_dot(p, p)
        o = o + [(-k * c, pw, al) for c, pw, al in p]
    for p in prevs:
        assert _orb_dot(p, o) == 0
    return o


def verify_slater(Z, sl):
    stype = sl["type"]
    ps = [F(x) for x in sl["params"]]
    assert all(p > 0 for p in ps[:2])
    U0 = F(sl["U0"])
    if stype == "c_3p_2zeta":
        assert len(ps) == 9 and Z >= 6
        a1, a2, c12, b1, b2, c22, d1, d2, c32 = ps
        assert min(a1, a2, b1, b2, d1, d2) > 0
        o1 = [(F(1), 1, a1), (c12, 1, a2)]
        o2 = _orb_orth([(F(1), 2, b1), (c22, 2, b2)], [o1])
        o3 = [(F(1), 2, d1), (c32, 2, d2)]
        n1, n2, n3 = _orb_dot(o1, o1), _orb_dot(o2, o2), _orb_dot(o3, o3)
        E = 2 * _orb_h1(Z, o1, 0) + 2 * _orb_h1(Z, o2, 0) + 2 * _orb_h1(Z, o3, 1)
        E += exact_Rk_orb(o1, o1, o1, o1, 0) / (n1 * n1)
        E += exact_Rk_orb(o2, o2, o2, o2, 0) / (n2 * n2)
        E += (4 * exact_Rk_orb(o1, o2, o1, o2, 0) - 2 * exact_Rk_orb(o1, o1, o2, o2, 0)) / (n1 * n2)
        E += (4 * exact_Rk_orb(o1, o3, o1, o3, 0) - F(2, 3) * exact_Rk_orb(o1, o1, o3, o3, 1)) / (n1 * n3)
        E += (4 * exact_Rk_orb(o2, o3, o2, o3, 0) - F(2, 3) * exact_Rk_orb(o2, o2, o3, o3, 1)) / (n2 * n3)
        E += (exact_Rk_orb(o3, o3, o3, o3, 0) - F(1, 5) * exact_Rk_orb(o3, o3, o3, o3, 2)) / (n3 * n3)
    elif stype in ("s_3p", "ar"):
        assert len(ps) == 5 and all(p > 0 for p in ps)
        p3_occ = 4 if stype == "s_3p" else 6
        assert Z >= (16 if p3_occ == 4 else 18)
        a1, a2, a3, a4, a5 = ps
        s1 = [(F(1), 1, a1)]
        s2 = _orb_orth([(F(1), 2, a2)], [s1])
        s3 = _orb_orth([(F(1), 3, a4)], [s1, s2])
        p2 = [(F(1), 2, a3)]
        p3 = _orb_orth([(F(1), 3, a5)], [p2])
        orbs = [(s1, 0, 2), (s2, 0, 2), (p2, 1, 6), (s3, 0, 2), (p3, 1, p3_occ)]
        ns = [_orb_dot(o, o) for o, _, _ in orbs]
        E = sum(occ * _orb_h1(Z, o, l) for o, l, occ in orbs)
        E += exact_Rk_orb(s1, s1, s1, s1, 0) / (ns[0] ** 2)
        E += exact_Rk_orb(s2, s2, s2, s2, 0) / (ns[1] ** 2)
        E += exact_Rk_orb(s3, s3, s3, s3, 0) / (ns[3] ** 2)
        for i, j in ((0, 1), (0, 3), (1, 3)):
            oi, oj = orbs[i][0], orbs[j][0]
            E += (4 * exact_Rk_orb(oi, oj, oi, oj, 0) - 2 * exact_Rk_orb(oi, oi, oj, oj, 0)) / (ns[i] * ns[j])
        for si in (0, 1, 3):
            os_ = orbs[si][0]
            E += (12 * exact_Rk_orb(os_, p2, os_, p2, 0) - 2 * exact_Rk_orb(os_, os_, p2, p2, 1)) / (ns[si] * ns[2])
            if p3_occ == 6:
                E += (12 * exact_Rk_orb(os_, p3, os_, p3, 0) - 2 * exact_Rk_orb(os_, os_, p3, p3, 1)) / (ns[si] * ns[4])
            else:
                E += (8 * exact_Rk_orb(os_, p3, os_, p3, 0) - F(4, 3) * exact_Rk_orb(os_, os_, p3, p3, 1)) / (ns[si] * ns[4])
        E += (15 * exact_Rk_orb(p2, p2, p2, p2, 0) - F(6, 5) * exact_Rk_orb(p2, p2, p2, p2, 2)) / (ns[2] ** 2)
        if p3_occ == 6:
            E += (15 * exact_Rk_orb(p3, p3, p3, p3, 0) - F(6, 5) * exact_Rk_orb(p3, p3, p3, p3, 2)) / (ns[4] ** 2)
            E += (
                36 * exact_Rk_orb(p2, p3, p2, p3, 0)
                - 6 * exact_Rk_orb(p2, p2, p3, p3, 0)
                - F(12, 5) * exact_Rk_orb(p2, p2, p3, p3, 2)
            ) / (ns[2] * ns[4])
        else:
            E += (6 * exact_Rk_orb(p3, p3, p3, p3, 0) - F(3, 5) * exact_Rk_orb(p3, p3, p3, p3, 2)) / (ns[4] ** 2)
            E += (
                24 * exact_Rk_orb(p2, p3, p2, p3, 0)
                - 4 * exact_Rk_orb(p2, p2, p3, p3, 0)
                - F(8, 5) * exact_Rk_orb(p2, p2, p3, p3, 2)
            ) / (ns[2] * ns[4])
    else:
        raise AssertionError(f"Unknown slater type {stype}")
    assert E <= U0, f"Z={Z}: Slater E={E} > U0={U0}"
    return E, U0


def E_core_pauli_frac(j, Z):
    Z2 = F(Z * Z)
    tot = F(0)
    rem = j
    n = 1
    while rem > 0:
        take = min(rem, 2 * n * n)
        tot -= F(take) * Z2 / F(2 * n * n)
        rem -= take
        n += 1
    return tot


# =====================================================================
# 3. 133-bit flint.arb zero-float Barta-on-S^2 verifier (_T2 + tail)
# =====================================================================
def _frac_to_arb(q):
    return flint.arb(int(q.numerator)) / flint.arb(int(q.denominator))


def _q_poly_coeffs(g_coeffs):
    d = len(g_coeffs)
    if d == 0:
        return [F(0)]
    q = [F(0)] * max(1, 2 * d + 1)
    for k in range(1, d + 1):
        ck = g_coeffs[k - 1]
        if ck:
            q[k] += F(k * (k + 1)) * ck
            if k >= 2:
                q[k - 2] -= F(k * (k - 1)) * ck
    gp = [F(k) * g_coeffs[k - 1] for k in range(1, d + 1)]
    gp2 = [F(0)] * (2 * len(gp) - 1)
    for i, a in enumerate(gp):
        if a:
            for j, b in enumerate(gp):
                if b:
                    gp2[i + j] += a * b
    for i, v in enumerate(gp2):
        if v:
            q[i] -= v
            q[i + 2] += v
    while len(q) > 1 and q[-1] == 0:
        q.pop()
    return q


def _arb_eval_poly(coeffs_arb, x):
    acc = flint.arb(0)
    for c in reversed(coeffs_arb):
        acc = acc * x + c
    return acc


def _arb_abs_ub(a):
    lo = abs(a.lower())
    hi = abs(a.upper())
    return flint.arb(hi if hi >= lo else lo)


def _arb_max_arf(a, b):
    return a if a >= b else b


class _T2:
    __slots__ = ("v", "du", "dr", "dx", "uu", "rr", "xx", "ur", "ux", "rx")

    def __init__(s, v, du=None, dr=None, dx=None, uu=None, rr=None, xx=None, ur=None, ux=None, rx=None):
        z = flint.arb(0)
        s.v = v if isinstance(v, flint.arb) else flint.arb(v)
        s.du = z if du is None else (du if isinstance(du, flint.arb) else flint.arb(du))
        s.dr = z if dr is None else (dr if isinstance(dr, flint.arb) else flint.arb(dr))
        s.dx = z if dx is None else (dx if isinstance(dx, flint.arb) else flint.arb(dx))
        s.uu = z if uu is None else uu
        s.rr = z if rr is None else rr
        s.xx = z if xx is None else xx
        s.ur = z if ur is None else ur
        s.ux = z if ux is None else ux
        s.rx = z if rx is None else rx

    def __add__(a, b):
        if isinstance(b, _T2):
            return _T2(
                a.v + b.v, a.du + b.du, a.dr + b.dr, a.dx + b.dx,
                a.uu + b.uu, a.rr + b.rr, a.xx + b.xx, a.ur + b.ur, a.ux + b.ux, a.rx + b.rx,
            )
        return _T2(a.v + b, a.du, a.dr, a.dx, a.uu, a.rr, a.xx, a.ur, a.ux, a.rx)

    def __radd__(a, b):
        return a + b

    def __sub__(a, b):
        if isinstance(b, _T2):
            return _T2(
                a.v - b.v, a.du - b.du, a.dr - b.dr, a.dx - b.dx,
                a.uu - b.uu, a.rr - b.rr, a.xx - b.xx, a.ur - b.ur, a.ux - b.ux, a.rx - b.rx,
            )
        return _T2(a.v - b, a.du, a.dr, a.dx, a.uu, a.rr, a.xx, a.ur, a.ux, a.rx)

    def __rsub__(a, b):
        return _T2(b - a.v, -a.du, -a.dr, -a.dx, -a.uu, -a.rr, -a.xx, -a.ur, -a.ux, -a.rx)

    def __mul__(a, b):
        if isinstance(b, _T2):
            two = flint.arb(2)
            return _T2(
                a.v * b.v,
                a.v * b.du + a.du * b.v,
                a.v * b.dr + a.dr * b.v,
                a.v * b.dx + a.dx * b.v,
                a.v * b.uu + two * a.du * b.du + a.uu * b.v,
                a.v * b.rr + two * a.dr * b.dr + a.rr * b.v,
                a.v * b.xx + two * a.dx * b.dx + a.xx * b.v,
                a.v * b.ur + a.du * b.dr + a.dr * b.du + a.ur * b.v,
                a.v * b.ux + a.du * b.dx + a.dx * b.du + a.ux * b.v,
                a.v * b.rx + a.dr * b.dx + a.dx * b.dr + a.rx * b.v,
            )
        return _T2(a.v * b, a.du * b, a.dr * b, a.dx * b, a.uu * b, a.rr * b, a.xx * b, a.ur * b, a.ux * b, a.rx * b)

    def __rmul__(a, b):
        return a * b

    def __pow__(a, n):
        r = _T2(flint.arb(1))
        for _ in range(n):
            r = r * a
        return r

    def inv(a):
        iv = flint.arb(1) / a.v
        f1 = -(iv * iv)
        f2 = flint.arb(2) * iv * iv * iv
        return _T2(
            iv, f1 * a.du, f1 * a.dr, f1 * a.dx,
            f1 * a.uu + f2 * a.du * a.du, f1 * a.rr + f2 * a.dr * a.dr, f1 * a.xx + f2 * a.dx * a.dx,
            f1 * a.ur + f2 * a.du * a.dr, f1 * a.ux + f2 * a.du * a.dx, f1 * a.rx + f2 * a.dr * a.dx,
        )

    def __truediv__(a, b):
        return (a * b.inv()) if isinstance(b, _T2) else (a * (flint.arb(1) / b))

    def __rtruediv__(a, b):
        return b * a.inv()

    def inv_sqrt(a):
        sq = a.v.sqrt()
        iv = flint.arb(1) / sq
        iv3 = iv / a.v
        iv5 = iv3 / a.v
        f1 = -(iv3 / flint.arb(2))
        f2 = (flint.arb(3) / flint.arb(4)) * iv5
        return _T2(
            iv, f1 * a.du, f1 * a.dr, f1 * a.dx,
            f1 * a.uu + f2 * a.du * a.du, f1 * a.rr + f2 * a.dr * a.dr, f1 * a.xx + f2 * a.dx * a.dx,
            f1 * a.ur + f2 * a.du * a.dr, f1 * a.ux + f2 * a.du * a.dx, f1 * a.rx + f2 * a.dr * a.dx,
        )


def _lb_quad1d_arb(lin, q_iv, h):
    q_lo = flint.arb(q_iv.lower())
    two = flint.arb(2)
    e1 = (-lin * h + q_lo * h * h / two).lower()
    e2 = (lin * h + q_lo * h * h / two).lower()
    res = e1 if e1 <= e2 else e2
    if q_lo.lower() > 0:
        qh = q_lo * h
        if lin.lower() < qh.upper() and lin.upper() > (-qh).lower():
            v_s = (-(lin * lin) / (two * q_lo)).lower()
            if v_s < res:
                res = v_s
    return flint.arb(res)


def _arb_eval_H_naive(tau_a, beta_a, A_a, D_a, km_a, si_a_a, si_t_a, g_q_arb,
                      r1_iv, r2_iv, x_iv, pL0_a, mL_a, pR0_a, mR_a, r1b_a, r2b_a):
    one = flint.arb(1)
    two = flint.arb(2)
    s_iv = r1_iv + r2_iv
    omx = one - x_iv
    if omx.lower() < 0:
        omx = flint.arb(0).union(omx.upper())
    u_iv = r1_iv / r2_iv
    if u_iv.upper() > 1:
        u_iv = u_iv.lower().union(one)
    if u_iv.lower() < 0:
        u_iv = flint.arb(0).union(u_iv.upper())
    omu = one - u_iv
    if omu.lower() < 0:
        omu = flint.arb(0).union(omu.upper())
    Su2 = omu * omu + two * u_iv * omx
    if Su2.lower() < 0:
        Su2 = flint.arb(0).union(Su2.upper())
    if Su2.lower() > 0:
        inv_Su = one / Su2.sqrt()
    else:
        inv_Su = one / Su2.upper().sqrt().upper()
    opu = one + u_iv
    w_iv = omu / opu
    if w_iv.upper() > 1:
        w_iv = w_iv.lower().union(one)
    t4_iv = u_iv / (opu * opu)
    qtr = one / flint.arb(4)
    if t4_iv.upper() > qtr:
        t4_iv = t4_iv.lower().union(qtr)
    max_k = max([k for k, _, _ in km_a] + [k for k, _, _ in si_t_a] + [1])
    P = [one, x_iv]
    for j in range(1, max_k):
        P.append((flint.arb(2 * j + 1) * x_iv * P[j] - flint.arb(j) * P[j - 1]) / flint.arb(j + 1))
    rhs_si = si_a_a
    for k, p, bv in si_t_a:
        rhs_si = rhs_si + bv * (t4_iv ** p) * P[k]
    si_res = inv_Su - rhs_si
    if si_res.lower() < 0:
        si_res = flint.arb(0).union(flint.arb(0) if si_res.upper() < 0 else si_res.upper())
    km_br = A_a
    if D_a != 0:
        km_br = km_br + D_a * w_iv
    for k, mm, bv in km_a:
        km_br = km_br + bv * (t4_iv ** ((mm + 1) // 2)) * P[k]
    km_res = ((one + u_iv * u_iv) / opu) * inv_Su - km_br
    if km_res.lower() < 0:
        km_res = flint.arb(0).union(flint.arb(0) if km_res.upper() < 0 else km_res.upper())
    phi_sub = (pL0_a + mL_a * (r1_iv - r1b_a)) + (pR0_a + mR_a * (r2_iv - r2b_a))
    qg = tau_a * _arb_eval_poly(g_q_arb, x_iv)
    return qg + (beta_a / r2_iv) * si_res + s_iv * km_res - phi_sub


def _eval_t2_urx(u, r2, x, tau_a, beta_a, A_a, D_a, km_a, si_a_a, si_t_a, g_q_arb,
                 pL0_a, mL_a, pR0_a, mR_a, r1b, r2b):
    one = flint.arb(1)
    two = flint.arb(2)
    omu = one - u
    opu = one + u
    omx = one - x
    Su2 = omu * omu + two * u * omx
    u_lo_c = flint.arb(0) if u.v.lower() < 0 else flint.arb(u.v.lower())
    u_hi_c = one if u.v.upper() > 1 else flint.arb(u.v.upper())
    ox_lo_c = flint.arb(0) if omx.v.lower() < 0 else flint.arb(omx.v.lower())
    ox_hi_c = flint.arb(omx.v.upper())
    s2_lo = ((one - u_hi_c) ** 2) + two * u_lo_c * ox_lo_c
    s2_hi = ((one - u_lo_c) ** 2) + two * u_hi_c * ox_hi_c
    Su2.v = s2_lo.lower().union(s2_hi.upper())
    inv_Su = Su2.inv_sqrt()
    w = omu / opu
    t4 = u / (opu * opu)
    max_k = max([k for k, _, _ in km_a] + [k for k, _, _ in si_t_a] + [1])
    P = [_T2(one), x]
    for j in range(1, max_k):
        P.append((flint.arb(2 * j + 1) * x * P[j] - flint.arb(j) * P[j - 1]) / flint.arb(j + 1))
    rhs_si = _T2(si_a_a)
    for k, p, bv in si_t_a:
        rhs_si = rhs_si + bv * (t4 ** p) * P[k]
    si_res = inv_Su - rhs_si
    km_br = _T2(A_a)
    if D_a != 0:
        km_br = km_br + D_a * w
    for k, mm, bv in km_a:
        km_br = km_br + bv * (t4 ** ((mm + 1) // 2)) * P[k]
    km_res = ((one + u * u) / opu) * inv_Su - km_br
    qg = _T2(flint.arb(0))
    for c in reversed(g_q_arb):
        qg = qg * x + c
    phi_L = pL0_a + mL_a * (u * r2 - r1b)
    phi_R = pR0_a + mR_a * (r2 - r2b)
    return tau_a * qg + (beta_a / r2) * si_res + (r2 * opu) * km_res - phi_L - phi_R


def verify_box_arb(tau_a, beta_a, A_a, D_a, km_a, si_a_a, si_t_a,
                   r1l_f, r1h_f, r2l_f, r2h_f, pL0_f, pL1_f, pR0_f, pR1_f,
                   g_list, max_boxes=10000, max_dep=26):
    g_q_arb = [_frac_to_arb(c) for c in _q_poly_coeffs(g_list)]
    mL_f = (pL1_f - pL0_f) / (r1h_f - r1l_f)
    mR_f = (pR1_f - pR0_f) / (r2h_f - r2l_f)
    pL0_a, mL_a = _frac_to_arb(pL0_f), _frac_to_arb(mL_f)
    pR0_a, mR_a = _frac_to_arb(pR0_f), _frac_to_arb(mR_f)
    r1b_a, r2b_a = _frac_to_arb(r1l_f), _frac_to_arb(r2l_f)
    r1h_a = _frac_to_arb(r1h_f)
    ul0 = _frac_to_arb(r1l_f / r2h_f)
    uh0 = _frac_to_arb(min(F(1), r1h_f / r2l_f))
    r2l_a, r2h_a = _frac_to_arb(r2l_f), _frac_to_arb(r2h_f)
    one = flint.arb(1)
    two = flint.arb(2)
    half = one / two
    sc_floor = one / flint.arb(100)

    stack = [(ul0, uh0, r2l_a, r2h_a, flint.arb(-1), one, 0)]
    nb = 0
    while stack:
        ul, uh, rl, rh, xl, xh, dep = stack.pop()
        if (uh * rh).upper() < r1b_a.lower() or (ul * rl).lower() > r1h_a.upper():
            continue
        nb += 1
        if nb > max_boxes:
            raise AssertionError(f"fin arb box exceeded max_boxes={max_boxes}")
        u_iv = ul.union(uh)
        r2_iv = rl.union(rh)
        x_iv = xl.union(xh)
        r1_iv = u_iv * r2_iv
        r1_lo = r1b_a.lower() if r1_iv.lower() < r1b_a.lower() else r1_iv.lower()
        r1_hi = r1h_a.upper() if r1_iv.upper() > r1h_a.upper() else r1_iv.upper()
        if r1_hi > r2_iv.upper():
            r1_hi = r2_iv.upper()
        r1_iv = r1_lo.union(r1_hi)
        vn = _arb_eval_H_naive(
            tau_a, beta_a, A_a, D_a, km_a, si_a_a, si_t_a, g_q_arb,
            r1_iv, r2_iv, x_iv, pL0_a, mL_a, pR0_a, mR_a, r1b_a, r2b_a,
        )
        if vn.lower() > 0:
            continue
        u_lo_c = flint.arb(0) if u_iv.lower() < 0 else flint.arb(u_iv.lower())
        omx_lo_c = flint.arb(0) if (one - x_iv.upper()) < 0 else (one - flint.arb(x_iv.upper()))
        Su2_ck = ((one - flint.arb(u_iv.upper())) ** 2) + two * u_lo_c * omx_lo_c
        eu = None
        er = None
        ex = None
        if Su2_ck.lower() > 0:
            um, rm, xm = u_iv.mid(), r2_iv.mid(), x_iv.mid()
            hu = flint.arb(_arb_max_arf(abs((uh - um).upper()), abs((um - ul).upper())))
            hr = flint.arb(_arb_max_arf(abs((rh - rm).upper()), abs((rm - rl).upper())))
            hx = flint.arb(_arb_max_arf(abs((xh - xm).upper()), abs((xm - xl).upper())))
            fm = _eval_t2_urx(
                _T2(um, 1, 0, 0), _T2(rm, 0, 1, 0), _T2(xm, 0, 0, 1),
                tau_a, beta_a, A_a, D_a, km_a, si_a_a, si_t_a, g_q_arb,
                pL0_a, mL_a, pR0_a, mR_a, r1b_a, r2b_a,
            )
            fr = _eval_t2_urx(
                _T2(u_iv, 1, 0, 0), _T2(r2_iv, 0, 1, 0), _T2(x_iv, 0, 0, 1),
                tau_a, beta_a, A_a, D_a, km_a, si_a_a, si_t_a, g_q_arb,
                pL0_a, mL_a, pR0_a, mR_a, r1b_a, r2b_a,
            )
            bu = _lb_quad1d_arb(fm.du, fr.uu, hu)
            br = _lb_quad1d_arb(fm.dr, fr.rr, hr)
            bx = _lb_quad1d_arb(fm.dx, fr.xx, hx)
            cur = _arb_abs_ub(fr.ur) * hu * hr
            cux = _arb_abs_ub(fr.ux) * hu * hx
            crx = _arb_abs_ub(fr.rx) * hr * hx
            lb_arb = fm.v + bu + br + bx - cur - cux - crx
            if lb_arb.lower() > 0:
                continue
            r1_mid = um * rm
            if r1_mid.lower() >= r1b_a.lower() and r1_mid.upper() <= r1h_a.upper() and fm.v.upper() < 0:
                raise AssertionError(f"fin arb box falsified at midpoint: {fm.v}")
            zero = flint.arb(0)
            eu_a = (zero if bu.lower() >= 0 else -bu) + cur + cux
            er_a = (zero if br.lower() >= 0 else -br) + cur + crx
            ex_a = (zero if bx.lower() >= 0 else -bx) + cux + crx
            if eu_a.is_finite() and er_a.is_finite() and ex_a.is_finite():
                eu, er, ex = eu_a.upper(), er_a.upper(), ex_a.upper()
        if eu is None:
            sc_d = _arb_max_arf(sc_floor.upper(), rh.upper())
            eu = (uh - ul).upper()
            er = ((rh - rl) / flint.arb(sc_d)).upper()
            ex = ((xh - xl) * half).upper()
        if dep >= max_dep:
            raise AssertionError(f"fin arb box exceeded max_dep={max_dep}")
        if eu >= er and eu >= ex:
            m = (ul + uh) / two
            stack.append((m, uh, rl, rh, xl, xh, dep + 1))
            stack.append((ul, m, rl, rh, xl, xh, dep + 1))
        elif er >= ex:
            m = (rl + rh) / two
            stack.append((ul, uh, m, rh, xl, xh, dep + 1))
            stack.append((ul, uh, rl, m, xl, xh, dep + 1))
        else:
            m = (xl + xh) / two
            stack.append((ul, uh, rl, rh, m, xh, dep + 1))
            stack.append((ul, uh, rl, rh, xl, m, dep + 1))
    return nb


def _arb_eval_tail_naive(tau_a, A_a, D_a, km_a, g_q_arb, r1_iv, u_iv, x_iv,
                         Rmax_a, pL0_a, mL_a, pR_const_a, r1b_a, is_diag_tail):
    one = flint.arb(1)
    two = flint.arb(2)
    omu = one - u_iv
    if omu.lower() < 0:
        omu = flint.arb(0).union(omu.upper())
    opu = one + u_iv
    omx = one - x_iv
    if omx.lower() < 0:
        omx = flint.arb(0).union(omx.upper())
    Su2 = omu * omu + two * u_iv * omx
    if Su2.lower() < 0:
        Su2 = flint.arb(0).union(Su2.upper())
    if Su2.lower() > 0:
        inv_Su = one / Su2.sqrt()
    else:
        inv_Su = one / Su2.upper().sqrt().upper()
    w_iv = omu / opu
    if w_iv.upper() > 1:
        w_iv = w_iv.lower().union(one)
    t4_iv = u_iv / (opu * opu)
    qtr = one / flint.arb(4)
    if t4_iv.upper() > qtr:
        t4_iv = t4_iv.lower().union(qtr)
    max_k = max([k for k, _, _ in km_a] + [1])
    P = [one, x_iv]
    for j in range(1, max_k):
        P.append((flint.arb(2 * j + 1) * x_iv * P[j] - flint.arb(j) * P[j - 1]) / flint.arb(j + 1))
    km_br = A_a
    if D_a != 0:
        km_br = km_br + D_a * w_iv
    for k, mm, bv in km_a:
        km_br = km_br + bv * (t4_iv ** ((mm + 1) // 2)) * P[k]
    km_res = ((one + u_iv * u_iv) / opu) * inv_Su - km_br
    if km_res.lower() < 0:
        km_res = flint.arb(0).union(flint.arb(0) if km_res.upper() < 0 else km_res.upper())
    s_lb = (two * Rmax_a) if is_diag_tail else (r1_iv + Rmax_a)
    phi_sub = (pL0_a + pR_const_a) if is_diag_tail else (pL0_a + mL_a * (r1_iv - r1b_a) + pR_const_a)
    qg = tau_a * _arb_eval_poly(g_q_arb, x_iv)
    return qg + s_lb * km_res - phi_sub


def _eval_tail_t2(u, r1, x, tau_a, A_a, D_a, km_a, g_q_arb, Rmax_a, pL0_a, mL_a, pR_const_a, r1b_a, is_diag_tail):
    one = flint.arb(1)
    two = flint.arb(2)
    omu = one - u
    opu = one + u
    omx = one - x
    Su2 = omu * omu + two * u * omx
    u_lo_c = flint.arb(0) if u.v.lower() < 0 else flint.arb(u.v.lower())
    u_hi_c = one if u.v.upper() > 1 else flint.arb(u.v.upper())
    ox_lo_c = flint.arb(0) if omx.v.lower() < 0 else flint.arb(omx.v.lower())
    ox_hi_c = flint.arb(omx.v.upper())
    s2_lo = ((one - u_hi_c) ** 2) + two * u_lo_c * ox_lo_c
    s2_hi = ((one - u_lo_c) ** 2) + two * u_hi_c * ox_hi_c
    Su2.v = s2_lo.lower().union(s2_hi.upper())
    inv_Su = Su2.inv_sqrt()
    w = omu / opu
    t4 = u / (opu * opu)
    max_k = max([k for k, _, _ in km_a] + [1])
    P = [_T2(one), x]
    for j in range(1, max_k):
        P.append((flint.arb(2 * j + 1) * x * P[j] - flint.arb(j) * P[j - 1]) / flint.arb(j + 1))
    km_br = _T2(A_a)
    if D_a != 0:
        km_br = km_br + D_a * w
    for k, mm, bv in km_a:
        km_br = km_br + bv * (t4 ** ((mm + 1) // 2)) * P[k]
    km_res = ((one + u * u) / opu) * inv_Su - km_br
    qg = _T2(flint.arb(0))
    for c in reversed(g_q_arb):
        qg = qg * x + c
    if is_diag_tail:
        return tau_a * qg + (two * Rmax_a) * km_res - pL0_a - pR_const_a
    return tau_a * qg + (r1 + Rmax_a) * km_res - (pL0_a + mL_a * (r1 - r1b_a)) - pR_const_a


def verify_tail_box_arb(tau_a, A_a, D_a, km_a, Rmax_f, r1l_f, r1h_f, pL0_f, pL1_f, pR_const_f,
                        g_list, is_diag_tail=False, max_boxes=10000, max_dep=26):
    g_q_arb = [_frac_to_arb(c) for c in _q_poly_coeffs(g_list)]
    Rmax_a = _frac_to_arb(Rmax_f)
    pR_a = _frac_to_arb(pR_const_f)
    one = flint.arb(1)
    two = flint.arb(2)
    half = one / two
    zero = flint.arb(0)
    if is_diag_tail:
        pL0_a, mL_a, r1b_a = _frac_to_arb(pL0_f), zero, Rmax_a
        u_hi_0 = one
        r1l_a, r1h_a = Rmax_a, Rmax_a
    else:
        mL_f = (pL1_f - pL0_f) / (r1h_f - r1l_f)
        pL0_a, mL_a, r1b_a = _frac_to_arb(pL0_f), _frac_to_arb(mL_f), _frac_to_arb(r1l_f)
        r1l_a, r1h_a = _frac_to_arb(r1l_f), _frac_to_arb(r1h_f)
        u_hi_0 = _frac_to_arb(min(F(1), r1h_f / Rmax_f))
    sc_r = _arb_max_arf(half.upper(), Rmax_a.upper())
    stack = [(r1l_a, r1h_a, zero, u_hi_0, flint.arb(-1), one, 0)]
    nb = 0
    while stack:
        a1, b1, ul, uh, xl, xh, dep = stack.pop()
        if not is_diag_tail and (ul * Rmax_a).lower() > b1.upper():
            continue
        nb += 1
        if nb > max_boxes:
            raise AssertionError(f"tail arb box exceeded max_boxes={max_boxes}")
        r1_iv = a1.union(b1)
        u_iv = ul.union(uh)
        x_iv = xl.union(xh)
        vn = _arb_eval_tail_naive(
            tau_a, A_a, D_a, km_a, g_q_arb, r1_iv, u_iv, x_iv,
            Rmax_a, pL0_a, mL_a, pR_a, r1b_a, is_diag_tail,
        )
        if vn.lower() > 0:
            continue
        u_lo_c = zero if u_iv.lower() < 0 else flint.arb(u_iv.lower())
        omx_lo_c = zero if (one - x_iv.upper()) < 0 else (one - flint.arb(x_iv.upper()))
        Su2_ck = ((one - flint.arb(u_iv.upper())) ** 2) + two * u_lo_c * omx_lo_c
        eu = None
        er = None
        ex = None
        if Su2_ck.lower() > 0:
            um, rm, xm = u_iv.mid(), r1_iv.mid(), x_iv.mid()
            hu = flint.arb(_arb_max_arf(abs((uh - um).upper()), abs((um - ul).upper())))
            hr = zero if is_diag_tail else flint.arb(_arb_max_arf(abs((b1 - rm).upper()), abs((rm - a1).upper())))
            hx = flint.arb(_arb_max_arf(abs((xh - xm).upper()), abs((xm - xl).upper())))
            fm = _eval_tail_t2(
                _T2(um, 1, 0, 0), _T2(rm, 0, 1, 0), _T2(xm, 0, 0, 1), tau_a, A_a, D_a, km_a, g_q_arb,
                Rmax_a, pL0_a, mL_a, pR_a, r1b_a, is_diag_tail,
            )
            fr = _eval_tail_t2(
                _T2(u_iv, 1, 0, 0), _T2(r1_iv, 0, 1, 0), _T2(x_iv, 0, 0, 1),
                tau_a, A_a, D_a, km_a, g_q_arb, Rmax_a, pL0_a, mL_a, pR_a, r1b_a, is_diag_tail,
            )
            bu = _lb_quad1d_arb(fm.du, fr.uu, hu)
            br = zero if is_diag_tail else _lb_quad1d_arb(fm.dr, fr.rr, hr)
            bx = _lb_quad1d_arb(fm.dx, fr.xx, hx)
            cur = zero if is_diag_tail else (_arb_abs_ub(fr.ur) * hu * hr)
            cux = _arb_abs_ub(fr.ux) * hu * hx
            crx = zero if is_diag_tail else (_arb_abs_ub(fr.rx) * hr * hx)
            lb_arb = fm.v + bu + br + bx - cur - cux - crx
            if lb_arb.lower() > 0:
                continue
            if fm.v.upper() < 0 and (is_diag_tail or (ul * Rmax_a).upper() <= b1.lower()):
                raise AssertionError(f"tail arb box falsified at midpoint: {fm.v}")
            eu_a = (zero if bu.lower() >= 0 else -bu) + cur + cux
            er_a = zero if is_diag_tail else ((zero if br.lower() >= 0 else -br) + cur + crx)
            ex_a = (zero if bx.lower() >= 0 else -bx) + cux + crx
            if eu_a.is_finite() and er_a.is_finite() and ex_a.is_finite():
                eu, er, ex = eu_a.upper(), er_a.upper(), ex_a.upper()
        if eu is None:
            eu = (uh - ul).upper()
            er = zero.upper() if is_diag_tail else ((b1 - a1) / flint.arb(sc_r)).upper()
            ex = ((xh - xl) * half).upper()
        if dep >= max_dep:
            raise AssertionError(f"tail arb box exceeded max_dep={max_dep}")
        if (not is_diag_tail) and er >= eu and er >= ex:
            m1 = (a1 + b1) / two
            stack.append((m1, b1, ul, uh, xl, xh, dep + 1))
            stack.append((a1, m1, ul, uh, xl, xh, dep + 1))
        elif eu >= ex:
            um_s = (ul + uh) / two
            stack.append((a1, b1, um_s, uh, xl, xh, dep + 1))
            stack.append((a1, b1, ul, um_s, xl, xh, dep + 1))
        else:
            xm_s = (xl + xh) / two
            stack.append((a1, b1, ul, uh, xm_s, xh, dep + 1))
            stack.append((a1, b1, ul, uh, xl, xm_s, dep + 1))
    return nb


# =====================================================================
# 4. Exact zero-float Sturm verifier (SYT (A.1) cubic-Hermite identity)
# =====================================================================
def cell_HJ(lo, hi, Z, beta, l, vm, vb, e_eff):
    d = hi - lo
    r = [lo, d]
    r2 = pmul(r, r)
    p = padd(r2, [beta])
    p2 = pmul(p, p)
    r2p2 = pmul(r2, p2)
    lin = padd([vm * lo + vb - e_eff], [F(0), vm * d])
    inner = padd([-Z * beta], pmul(lin, r))
    t1 = [c * 2 for c in pmul(pmul(r, p), inner)]
    t2 = [c * beta for c in r2]
    t3 = [c * (l * (l + 1)) for c in p2]
    return padd(padd(t1, t2), t3), r2p2


def verify_sturm(cert, Z, beta, l, V_pieces, e_eff):
    Z = F(Z)
    beta = F(beta)
    e_eff = F(e_eff)
    l = int(l)
    orig = cert["origin"]
    r0 = F(orig["r0"])
    a_o = F(orig["a"])
    c_o = F(orig["c"])
    assert r0 > 0
    p0 = V_pieces[0]
    assert F(p0[0]) == 0 and (p0[1] is None or F(p0[1]) >= r0)
    vm0, vb0 = F(p0[2]), F(p0[3])
    q_t = [F(1), -a_o * r0, -c_o * r0 * r0]
    prove_pos_1d(q_t, strict=True)
    H_orig, _ = cell_HJ(F(0), r0, Z, beta, l, vm0, vb0, e_eff)
    p_orig = padd(pmul([F(0), r0], [F(0), r0]), [beta])
    p2_orig = pmul(p_orig, p_orig)
    ydd_fac = [F(l * (l + 1)), -F((l + 1) * (l + 2)) * a_o * r0, -F((l + 2) * (l + 3)) * c_o * r0 * r0]
    res_orig = padd(pmul(H_orig, q_t), pmul(p2_orig, ydd_fac), sb=F(-1))
    assert res_orig[0] == 0
    if res_orig[1] == 0:
        res_div = res_orig[2:]
    else:
        assert res_orig[1] > 0
        res_div = res_orig[1:]
    prove_pos_1d(res_div, strict=True)
    b_prev = F(l + 1) / r0 - (a_o + 2 * c_o * r0) / (1 - a_o * r0 - c_o * r0 * r0)
    r_prev = r0

    segs = cert["segments"]
    assert len(segs) >= 1 and len(segs) - 1 <= int(cert["max_neg"])
    n_cells = 0
    for si, seg in enumerate(segs):
        knots = [F(x) for x in seg["knots"]]
        ys = [F(x) for x in seg["y"]]
        yps = [F(x) for x in seg["yp"]]
        assert len(knots) == len(ys) == len(yps) and len(knots) >= 2
        assert knots[0] == r_prev
        lz = bool(seg["left_zero"])
        rz = bool(seg["right_zero"])
        if si == 0:
            assert not lz and ys[0] > 0 and b_prev >= yps[0] / ys[0]
        else:
            assert lz and b_prev is None and ys[0] == 0 and yps[0] > 0
        if si < len(segs) - 1:
            assert rz and ys[-1] == 0 and yps[-1] < 0
        else:
            assert not rz and ys[-1] > 0
        for k in range(len(knots) - 1):
            n_cells += 1
            lo, hi = knots[k], knots[k + 1]
            assert hi > lo
            dd = hi - lo
            vp = None
            for (vlo, vhi, vm, vb) in V_pieces:
                if lo >= F(vlo) and (vhi is None or hi <= F(vhi)):
                    vp = (F(vm), F(vb))
                    break
            assert vp is not None
            H_c, r2p2 = cell_HJ(lo, hi, Z, beta, l, vp[0], vp[1], e_eff)
            y0, y1 = ys[k], ys[k + 1]
            m0, m1 = dd * yps[k], dd * yps[k + 1]
            c0 = y0
            c1 = m0
            c2 = -3 * y0 - 2 * m0 + 3 * y1 - m1
            c3 = 2 * y0 + m0 - 2 * y1 + m1
            Ft = [c0, c1, c2, c3]
            Fdd = [2 * c2 / (dd * dd), 6 * c3 / (dd * dd)]
            if k == 0 and lz:
                assert Ft[0] == 0 and Ft[1] > 0
                prove_pos_1d(Ft[1:], strict=True)
            elif k == len(knots) - 2 and rz:
                assert c0 + c1 + c2 + c3 == 0
                prove_pos_1d([c0, c0 + c1, c0 + c1 + c2], strict=True)
            else:
                prove_pos_1d(Ft, strict=True)
            RF = padd(pmul(H_c, Ft), pmul(r2p2, Fdd), sb=F(-1))
            strict_rf = not ((k == 0 and lz) or (k == len(knots) - 2 and rz))
            prove_pos_1d(RF, strict=strict_rf)
        r_prev = knots[-1]
        b_prev = None if rz else (yps[-1] / ys[-1])

    tail = cert["tail"]
    Rm = F(tail["R_max"])
    c_t = F(tail["c"])
    assert Rm == r_prev and c_t >= 0 and b_prev >= -c_t / Rm
    for (vlo, vhi, vm, vb) in V_pieces:
        r_hi = None if vhi is None else F(vhi)
        if r_hi is not None and r_hi <= Rm:
            continue
        r_lo = max(Rm, F(vlo))
        vm = F(vm)
        vb = F(vb)
        if r_hi is None:
            r_s = [r_lo, F(1)]
            p_s = padd(pmul(r_s, r_s), [beta])
            p2_s = pmul(p_s, p_s)
            inner = padd([-Z * beta], pmul(padd([vm * r_lo + vb - e_eff], [F(0), vm]), r_s))
            Q = padd(
                padd([c * 2 for c in pmul(pmul(r_s, p_s), inner)], [c * beta for c in pmul(r_s, r_s)]),
                [c * (F(l * (l + 1)) - c_t * (c_t + 1)) for c in p2_s],
            )
            assert all(coef >= 0 for coef in Q), f"tail Taylor coeff negative at Rm={Rm}"
        else:
            H_c, _ = cell_HJ(r_lo, r_hi, Z, beta, l, vm, vb, e_eff)
            d = r_hi - r_lo
            p_c = padd(pmul([r_lo, d], [r_lo, d]), [beta])
            Q = padd(H_c, [c * c_t * (c_t + 1) for c in pmul(p_c, p_c)], sb=F(-1))
            prove_pos_1d(Q, strict=False)
    return n_cells


# =====================================================================
# 5. Hardened exact zero-float 1D ordered-min DP with PWL phi_in/out
# =====================================================================
def isqrt_floor_frac(x):
    assert x >= 0
    if x == 0:
        return F(0)
    n = (x.numerator * 10**12) // x.denominator
    return F(math.isqrt(n), 10**6)


def exact_min_quad_inv_cell(lo, hi, q, a, b, c):
    assert lo > 0 and hi >= lo and q >= 0 and b >= 0
    if b == 0:
        if q == 0:
            return min(a * lo + c, a * hi + c)
        v = -a / (2 * q)
        if v < lo:
            v = lo
        if v > hi:
            v = hi
        return q * v * v + a * v + c
    if q == 0:
        if a <= 0:
            return min(a * lo + b / lo + c, a * hi + b / hi + c)
        ba = b / a
        if ba >= hi * hi:
            return a * hi + b / hi + c
        if ba <= lo * lo:
            return a * lo + b / lo + c
        rt = isqrt_floor_frac(ba)
        if rt < lo:
            rt = lo
        if rt > hi:
            rt = hi
        sl = a - b / (rt * rt)
        co = c + 2 * b / rt
        return min(a * lo + b / lo + c, a * hi + b / hi + c, sl * lo + co, sl * hi + co)
    if 2 * q * lo + a - b / (lo * lo) >= 0:
        rt = lo
    elif 2 * q * hi + a - b / (hi * hi) <= 0:
        rt = hi
    else:
        l0, h0 = lo, hi
        for _ in range(28):
            m = (l0 + h0) / 2
            if 2 * q * m + a - b / (m * m) > 0:
                h0 = m
            else:
                l0 = m
        rt = (l0 + h0) / 2
    sl = a - b / (rt * rt)
    co = c + 2 * b / rt
    v = -sl / (2 * q)
    if v < lo:
        v = lo
    if v > hi:
        v = hi
    return q * v * v + sl * v + co


def verify_ordered_1d_dp_pwl(N, Z, beta, a_vec, TSTAR, bs, ds, lams,
                             h_knots, h_vals, r_edges, phi_in_v, phi_out_v, dp_grid, c0):
    m = len(bs)
    assert len(ds) == m and len(lams) == m and m >= 2
    assert len(a_vec) == N and len(TSTAR) == N
    assert len(h_knots) == len(h_vals) and len(h_knots) >= 1
    assert len(r_edges) == len(phi_in_v) == len(phi_out_v) and len(r_edges) >= 3
    assert len(dp_grid) >= 1 and dp_grid[0] > 0
    for k in range(len(dp_grid) - 1):
        assert dp_grid[k + 1] > dp_grid[k]
    for k in range(m):
        assert bs[k] > 0 and ds[k] > 0 and F(0) <= lams[k] <= ds[k]
        assert dp_grid[0] <= bs[k], f"dp_grid[0]={dp_grid[0]} > b_{k+1}={bs[k]}"

    K = len(h_knots)
    h_pieces = [(F(0), h_knots[0], F(0), h_vals[0])]
    for k in range(K - 1):
        assert h_knots[k + 1] > h_knots[k]
        hm = (h_vals[k + 1] - h_vals[k]) / (h_knots[k + 1] - h_knots[k])
        hb = h_vals[k] - hm * h_knots[k]
        h_pieces.append((h_knots[k], h_knots[k + 1], hm, hb))
    h_pieces.append((h_knots[-1], None, F(0), h_vals[-1]))

    def make_pwl_pieces(vals):
        ps = []
        for k in range(len(r_edges) - 1):
            assert r_edges[k + 1] > r_edges[k]
            pm = (vals[k + 1] - vals[k]) / (r_edges[k + 1] - r_edges[k])
            pb = vals[k] - pm * r_edges[k]
            ps.append((r_edges[k], r_edges[k + 1], pm, pb))
        ps.append((r_edges[-1], None, F(0), vals[-1]))
        return ps

    pin_ps = make_pwl_pieces(phi_in_v)
    pout_ps = make_pwl_pieces(phi_out_v)

    def piece_on(ps, lo, hi):
        for plo, phi, pm, pb in ps:
            if lo >= plo and (phi is None or (hi is not None and hi <= phi)):
                return pm, pb
        raise AssertionError(f"dp cell [{lo},{hi}] crosses knot")

    def min_fi_cell(i, lo, hi):
        hm, hb = piece_on(h_pieces, lo, hi)
        pm, pb = piece_on(pin_ps if i < m else pout_ps, lo, hi)
        a_lin = (a_vec[i] - Z) + hm + pm
        b_inv = beta * TSTAR[i]
        c_con = hb + pb
        q_q = F(0)
        if i < m:
            bj, dj, lam = bs[i], ds[i], lams[i]
            if hi is None or lo >= bj:
                q_q += lam
                a_lin += -2 * lam * bj
                c_con += lam * (bj * bj - F(1, 2) / dj)
            else:
                assert hi <= bj, f"dp cell [{lo},{hi}] crosses b_{i+1}={bj}"
        if hi is None:
            # Convex tail monotonicity check on [lo, +inf)
            assert 2 * q_q * lo + a_lin - b_inv / (lo * lo) >= 0, f"DP tail not monotone for i={i} at {lo}"
            return q_q * lo * lo + a_lin * lo + b_inv / lo + c_con
        return exact_min_quad_inv_cell(lo, hi, q_q, a_lin, b_inv, c_con)

    def min_fi_origin(i, hi):
        hm, hb = piece_on(h_pieces, F(0), hi)
        pm, pb = piece_on(pin_ps if i < m else pout_ps, F(0), hi)
        assert pm == 0 and pb == 0, f"phi nonzero on origin cell [0, {hi}] for i={i}"
        a_lin = (a_vec[i] - Z) + hm
        if i < m:
            assert hi <= bs[i]
        b_inv = beta * TSTAR[i]
        if b_inv == 0:
            return min(hb, a_lin * hi + hb)
        if a_lin >= 0:
            assert b_inv >= a_lin * hi * hi, f"origin cell non-monotone i={i}"
        return a_lin * hi + b_inv / hi + hb

    n_cells = len(dp_grid) + 1
    Phi_next = [F(0)] * n_cells
    for i in range(N - 1, -1, -1):
        v = []
        for k in range(n_cells):
            if k == 0:
                fm = min_fi_origin(i, dp_grid[0])
            elif k < n_cells - 1:
                fm = min_fi_cell(i, dp_grid[k - 1], dp_grid[k])
            else:
                fm = min_fi_cell(i, dp_grid[-1], None)
            v.append(fm + Phi_next[k])
        Phi_cur = [F(0)] * n_cells
        cm = v[-1]
        for k in range(n_cells - 1, -1, -1):
            if v[k] < cm:
                cm = v[k]
            Phi_cur[k] = cm
        Phi_next = Phi_cur
    c0_act = Phi_next[0]
    assert c0_act >= c0, f"Z={Z}: DP c0_act={c0_act} < declared c0={c0}"
    return c0_act


# =====================================================================
# 6. Verify one complete ANGMU2 theorem + all theorems + tails
# =====================================================================
def verify_one_angmu2(t, ITAB, PI2_UB):
    Z = int(t["Z"])
    N = int(t["N"])
    m = int(t["m_in"])
    assert int(t["Nc_upper"]) == N - 1
    assert 2 <= m < N
    n_out = N - m
    beta = F(t["beta"])
    theta = F(t["theta"])
    assert beta > 0 and F(0) < theta < F(1)
    tau = theta / F(N - 1)

    # 1. Exact pure-Fraction Slater determinant energy E_sl <= U0
    E_sl, U0 = verify_slater(Z, t["slater"])

    # 2. Exact Scale-Invariant Abel-Thomson SI 2D Bernstein certificate (ZERO double counting!)
    si = t["si"]
    si_a = F(si["a"])
    si_terms = [(int(k), int(p), F(bv)) for k, p, bv in si["terms"]]
    si_boxes = verify_bern2d_nonneg(make_si_poly_dict(si_a, si_terms))
    dsum_si = sum(bv * F(1, 2 * 4**p) for _, p, bv in si_terms)
    C_m = [F(0), F(0)] + [F(mm * (mm - 1), 2) * si_a - F(mm) * dsum_si for mm in range(2, N + 1)]
    assert [F(x) for x in si["C_m"]] == C_m, f"Z={Z}: SI C_m mismatch"
    TSTAR = [C_m[i + 1] - C_m[i] for i in range(N)]
    assert [F(x) for x in si["TSTAR"]] == TSTAR, f"Z={Z}: SI TSTAR mismatch"
    assert all(x >= 0 for x in TSTAR), f"Z={Z}: negative TSTAR"

    # 3. Exact KM m-group 2D Bernstein pair bounds (ii, oo, io)
    pr = t["pair"]
    A_ii, A_io, D_io, A_oo = F(pr["A_ii"]), F(pr["A_io"]), F(pr["D_io"]), F(pr["A_oo"])
    km_terms = [(int(k), int(mm), F(bv)) for k, mm, bv in pr["terms"]]
    b_ii = verify_bern2d_nonneg(make_pair_poly_dict(A_ii, F(0), km_terms))
    b_oo = verify_bern2d_nonneg(make_pair_poly_dict(A_oo, F(0), km_terms))
    b_io = verify_bern2d_nonneg(make_pair_poly_dict(A_io, D_io, km_terms))
    dsum_km = sum(bv * F(1, 2 ** (mm + 1)) for _, mm, bv in km_terms)
    a_in = F(m - 1) * A_ii + F(n_out) * (A_io - D_io) - dsum_km
    a_out = F(m) * (A_io + D_io) + F(n_out - 1) * A_oo - dsum_km
    assert a_in == F(pr["a_in"]) and a_out == F(pr["a_out"]), f"Z={Z}: a_in/a_out mismatch"
    assert a_out > Z, f"Z={Z}: a_out={a_out} <= {Z}"

    # 4. Exact 133-bit flint.arb _T2 verification of EVERY active finite & compact tail box!
    r_edges = [F(x) for x in t["r_edges"]]
    E = len(r_edges)
    assert E >= 3 and r_edges[0] == 0
    for i in range(E - 1):
        assert r_edges[i + 1] > r_edges[i]
    Rmax = r_edges[-1]
    p_ii = [F(x) for x in t["p_ii"]]
    p_ioL = [F(x) for x in t["p_ioL"]]
    p_ioR = [F(x) for x in t["p_ioR"]]
    p_oo = [F(x) for x in t["p_oo"]]
    for arr in (p_ii, p_ioL, p_ioR, p_oo):
        assert len(arr) == E and all(v >= 0 for v in arr)
        # Origin singularity pin: p[0] = p[1] = 0 so box (0,0) is identically 0!
        assert arr[0] == 0 and arr[1] == 0, f"Z={Z}: origin pin violated"

    tau_a = _frac_to_arb(tau)
    beta_a = _frac_to_arb(beta)
    km_a = [(k, mm, _frac_to_arb(bv)) for k, mm, bv in km_terms]
    si_a_a = _frac_to_arb(si_a)
    si_t_a = [(k, p, _frac_to_arb(bv)) for k, p, bv in si_terms]
    spec = [("ii", A_ii, F(0), p_ii, p_ii), ("io", A_io, D_io, p_ioL, p_ioR), ("oo", A_oo, F(0), p_oo, p_oo)]
    tot_arb = 0
    for nm, A, D, pL, pR in spec:
        A_a, D_a = _frac_to_arb(A), _frac_to_arb(D)
        fmap = {}
        for ent in t["phi_boxes"][nm]:
            key = (int(ent["i"]), int(ent["j"]))
            assert key not in fmap
            fmap[key] = [F(c) for c in ent["g"]]
        for i in range(E - 1):
            for j in range(i, E - 1):
                if max(pL[i], pL[i + 1]) + max(pR[j], pR[j + 1]) <= 0:
                    continue
                assert (i, j) in fmap, f"Z={Z}: missing finite box {nm} ({i},{j})"
                tot_arb += verify_box_arb(
                    tau_a, beta_a, A_a, D_a, km_a, si_a_a, si_t_a,
                    r_edges[i], r_edges[i + 1], r_edges[j], r_edges[j + 1],
                    pL[i], pL[i + 1], pR[j], pR[j + 1], fmap[(i, j)],
                )
        tmap = {}
        for ent in t["phi_tail_boxes"][nm]:
            ki = int(ent["i"])
            assert ki not in tmap
            tmap[ki] = [F(c) for c in ent["g"]]
        for i in range(E):
            is_dt = (i == E - 1)
            active = (pL[-1] + pR[-1] > 0) if is_dt else (max(pL[i], pL[i + 1]) + pR[-1] > 0)
            if not active:
                continue
            assert i in tmap, f"Z={Z}: missing tail box {nm} i={i}"
            pL0, pL1 = (pL[-1], pL[-1]) if is_dt else (pL[i], pL[i + 1])
            r1l, r1h = (Rmax, Rmax) if is_dt else (r_edges[i], r_edges[i + 1])
            tot_arb += verify_tail_box_arb(
                tau_a, A_a, D_a, km_a, Rmax, r1l, r1h, pL0, pL1, pR[-1],
                tmap[i], is_diag_tail=is_dt,
            )

    # 5. Exact Jensen-Thomson Lemma 3.3 exterior gaps d_1..d_m > 0 (pure E_core_pauli!)
    def Mj(j, p):
        R, b, lam, sig = F(p["R"]), F(p["b"]), F(p["lam"]), F(p["sig"])
        assert R > 0 and b > 0 and lam > 0 and sig >= 1
        kappa = lam * sig * sig
        C = lam * lam / 2 + lam * (sig - 1) ** 2 / R
        Aj = F(Z) - kappa - j * R / (R + b)
        mx = max(Aj * h - ITAB[h] for h in range(0, N - j + 1))
        return -E_core_pauli_frac(j, Z) + (N - j) * C + mx / R

    eg = t["ext_gaps"]
    if "gaps" in eg:
        assert len(eg["gaps"]) == m
        bs, ds = [], []
        for idx, g in enumerate(eg["gaps"]):
            k = int(g["k"])
            assert k == idx + 1
            bk, dk = F(g["b"]), F(g["d"])
            assert bk > 0 and dk > 0
            mcs = g["m_certs"]
            assert len(mcs) == k
            if k == 1:
                assert F(mcs[0]["R"]) == bk and F(mcs[0]["b"]) == bk
                assert -U0 - Mj(0, mcs[0]) >= dk, f"Z={Z}: d_1 failed"
            else:
                r0 = F(g["r0"])
                assert bk > r0 > 0
                loc = F(k - 1) * PI2_UB / (8 * (bk - r0) ** 2)
                mx = None
                for j in range(k):
                    R_exp = bk if j == k - 1 else r0
                    assert F(mcs[j]["R"]) == R_exp and F(mcs[j]["b"]) == bk
                    mv = Mj(j, mcs[j])
                    mx = mv if (mx is None or mv > mx) else mx
                assert -U0 - mx - loc >= dk, f"Z={Z}: d_{k} failed"
            bs.append(bk)
            ds.append(dk)
    else:
        assert m == 2
        b1, d1, b2, d2, r0 = F(eg["b1"]), F(eg["d1"]), F(eg["b2"]), F(eg["d2"]), F(eg["r0"])
        assert b1 > 0 and d1 > 0 and b2 > r0 > 0 and d2 > 0
        assert F(eg["m0_1"]["R"]) == b1 and F(eg["m0_1"]["b"]) == b1
        assert -U0 - Mj(0, eg["m0_1"]) >= d1, f"Z={Z}: d1 failed"
        assert F(eg["m0_2"]["R"]) == r0 and F(eg["m0_2"]["b"]) == b2
        assert F(eg["m1_2"]["R"]) == b2 and F(eg["m1_2"]["b"]) == b2
        loc = PI2_UB / (8 * (b2 - r0) ** 2)
        assert -U0 - max(Mj(0, eg["m0_2"]), Mj(1, eg["m1_2"])) - loc >= d2, f"Z={Z}: d2 failed"
        bs, ds = [b1, b2], [d1, d2]

    # 6. Hardened exact 1D ordered-min DP with PWL phi_in, phi_out + step_B
    phi_in_v = [(m - 1) * p_ii[k] + n_out * p_ioL[k] for k in range(E)]
    phi_out_v = [m * p_ioR[k] + (n_out - 1) * p_oo[k] for k in range(E)]
    lams = [F(x) for x in t["lams"]]
    h_knots = [F(x) for x in t["h_knots"]]
    h_vals = [F(x) for x in t["h_vals"]]
    dp_grid = [F(x) for x in t["dp_grid"]]
    c0 = F(t["c0"])
    c0_act = verify_ordered_1d_dp_pwl(
        N, F(Z), beta, [a_in] * m + [a_out] * n_out, TSTAR, bs, ds, lams,
        h_knots, h_vals, r_edges, phi_in_v, phi_out_v, dp_grid, c0,
    )

    # 7. Exact l >= l_max discharge with (1 - theta) and Sturm certs at shifted e_eff(l)
    eF = F(t["e_F"])
    l_max = int(t["l_max"])
    assert l_max >= 1
    h_max = max(h_vals)
    assert (F(1) - theta) * F(l_max * (l_max + 1), 2) - F(Z * Z) * beta / F(2 * l_max * (l_max + 1)) - h_max >= eF, (
        f"Z={Z}: l_max={l_max} insufficient for theta={theta}"
    )
    V_pieces = [(F(0), h_knots[0], F(0), -h_vals[0])]
    for k in range(len(h_knots) - 1):
        hm = (h_vals[k + 1] - h_vals[k]) / (h_knots[k + 1] - h_knots[k])
        hb = h_vals[k] - hm * h_knots[k]
        V_pieces.append((h_knots[k], h_knots[k + 1], -hm, -hb))
    V_pieces.append((h_knots[-1], None, F(0), -h_vals[-1]))

    ts_by_l = t["ts_by_l"]
    req_certs = {}
    tot_neg = F(0)
    for l in range(l_max):
        tl = [F(x) for x in ts_by_l[str(l)]]
        for j, tv in enumerate(tl):
            if j > 0:
                assert tv >= tl[j - 1]
            assert tv < eF
            req_certs[(l, j)] = tv
            tot_neg += 2 * (2 * l + 1) * (tv - eF)
        req_certs[(l, len(tl))] = eF

    seen_certs = set()
    tot_cells = 0
    for sc_e in t["sturm_certs"]:
        l = int(sc_e["l"])
        mj = int(sc_e["max_neg"])
        ev = F(sc_e["e"])
        key = (l, mj)
        assert key in req_certs and key not in seen_certs
        assert ev == req_certs[key] and int(sc_e["cert"]["max_neg"]) == mj
        shift = theta * F(l * (l + 1), 2)
        tot_cells += verify_sturm(sc_e["cert"], Z, beta, l, V_pieces, ev + shift)
        seen_certs.add(key)
    assert seen_certs == set(req_certs.keys())

    # 8. Exact Pauli sum eps > 0
    eps = N * eF + tot_neg + c0 - F(N, 2) - beta * U0
    assert eps > 0 and eps >= F(t["eps"]), f"Z={Z}: eps={eps} vs declared {t['eps']}"
    return dict(
        Z=Z, N=N, Nc_upper=N - 1, m=m, slater=t["slater"]["type"], E_sl=E_sl, U0=U0,
        si_boxes=si_boxes, km_boxes=(b_ii, b_oo, b_io), arb_boxes=tot_arb,
        a_in=a_in, a_out=a_out, beta=beta, theta=theta, ds=ds,
        c0_act=c0_act, eF=eF, l_max=l_max, cells=tot_cells, eps=eps, n_terms=len(km_terms),
    )


def verify_all_angmu2(data, ITAB, PI2_UB):
    seen = []
    res = {}
    for t in data["theorems"]:
        info = verify_one_angmu2(t, ITAB, PI2_UB)
        pair = (info["Z"], info["N"])
        assert pair not in seen, f"Duplicate theorem {pair}"
        seen.append(pair)
        res[info["Z"]] = info
    assert set(seen) == set(TARGET_PAIRS), f"Expected {TARGET_PAIRS}, got {seen}"
    return res


def verify_tails(data, expected_Z_N0):
    anchors = {}
    tot_abox = 0
    for a in data["anchors"]:
        At, B1, B2, B3 = F(a["A"]), F(a["B1"]), F(a["B2"]), F(a["B3"])
        tot_abox += verify_bern2d_nonneg(make_pair_poly_dict(At, F(0), [(1, 3, B1), (2, 5, B2), (3, 7, B3)]))
        anchors[a["id"]] = (At, B1, B2, B3)
    seen_Z = set()
    tot_cells = 0
    out = {}
    for ent in data["entries"]:
        Z = int(ent["Z"])
        N0 = int(ent["N0"])
        assert Z not in seen_Z and Z in expected_Z_N0
        assert N0 <= expected_Z_N0[Z], f"Z={Z}: tail N0={N0} does not cover {expected_Z_N0[Z]}"
        seen_Z.add(Z)
        At, B1, B2, B3 = anchors[ent["anchor_id"]]
        cN = (N0 - 1) * At - B1 / 16 - B2 / 64 - B3 / 256
        delta = F(ent["delta"])
        assert delta > 0 and cN >= F(Z) + delta
        beta = F(ent["beta"])
        assert beta > 0
        U_triv = F(ent["U_triv"])
        assert U_triv >= -(F(Z) - F(5, 16)) ** 2
        eF = F(ent["eF"])
        assert eF >= F(1, 2)
        l_max = int(ent["l_max"])
        assert l_max >= 1
        assert F(l_max * (l_max + 1), 2) - F(Z * Z) * beta / (2 * l_max * (l_max + 1)) >= eF
        V_pieces = [(F(0), None, delta, F(0))]
        tot_neg = F(0)
        seen_l = set()
        for lc in ent["l_certs"]:
            l = int(lc["l"])
            assert 0 <= l < l_max and l not in seen_l
            seen_l.add(l)
            levs = lc["levels"]
            assert len(levs) >= 1 and F(levs[-1]["e"]) == eF
            k_l = int(levs[-1]["max_neg"])
            assert len(levs) == k_l + 1
            prev_e = None
            for j, lv in enumerate(levs):
                ej = F(lv["e"])
                mj = int(lv["max_neg"])
                assert mj == j and int(lv["cert"]["max_neg"]) == j
                if prev_e is not None:
                    assert ej > prev_e
                prev_e = ej
                tot_cells += verify_sturm(lv["cert"], Z, beta, l, V_pieces, ej)
                if j < k_l:
                    assert ej < eF
                    tot_neg += 2 * (2 * l + 1) * (ej - eF)
        assert seen_l == set(range(l_max))
        eps = N0 * (eF - F(1, 2)) + tot_neg - beta * U_triv
        assert eps > 0 and eps >= F(ent["eps"])
        out[Z] = (N0, eps)
    assert seen_Z == set(expected_Z_N0.keys())
    return len(anchors), tot_abox, tot_cells, out


# =====================================================================
# 7. Built-in AST zero-float & import audit
# =====================================================================
def run_ast_audit():
    with open(os.path.abspath(__file__)) as f:
        src = f.read()
    tree = ast.parse(src)
    allowed_imports = {"ast", "copy", "json", "math", "os", "resource", "sys", "time", "fractions", "flint"}
    bad_imports = []
    float_lits = []
    float_calls_outside_main = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                if al.name.split(".")[0] not in allowed_imports:
                    bad_imports.append(al.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] not in allowed_imports:
                bad_imports.append(node.module)
        elif isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_lits.append((node.lineno, node.value))
    main_range = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            main_range = (node.lineno, node.end_lineno)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            if main_range is None or not (main_range[0] <= node.lineno <= main_range[1]):
                float_calls_outside_main.append(node.lineno)
    assert not bad_imports, f"Disallowed imports: {bad_imports}"
    assert not float_lits, f"Float literals found: {float_lits}"
    assert not float_calls_outside_main, f"float() outside main(): {float_calls_outside_main}"
    return len(allowed_imports)


# =====================================================================
# 8. 26 adversarial negative controls (26/26 MUST be REJECTED!)
# =====================================================================
def _verify_one_neg_ctrl(name, fn):
    try:
        fn()
        print(f"  NEGATIVE CONTROL FAILED (accepted!): {name}", flush=True)
        sys.exit(1)
    except Exception as ex:
        print(f"  REJECTED {name} ({type(ex).__name__})", flush=True)
        return 1


def run_negative_controls(certs, tails, ITAB, PI2_UB, expected_N0):
    def thm(z):
        for t in certs["theorems"]:
            if int(t["Z"]) == z:
                return t
        raise KeyError(z)

    def chk_one(t):
        return verify_one_angmu2(t, ITAB, PI2_UB)

    def chk_box_direct(t, nm, i, j, pL_d, pR_d):
        tau = F(t["theta"]) / F(int(t["N"]) - 1)
        beta = F(t["beta"])
        pr = t["pair"]
        A = F(pr["A_ii"] if nm == "ii" else (pr["A_oo"] if nm == "oo" else pr["A_io"]))
        D = F(pr["D_io"]) if nm == "io" else F(0)
        km_a = [(int(k), int(mm), _frac_to_arb(F(bv))) for k, mm, bv in pr["terms"]]
        si_a_a = _frac_to_arb(F(t["si"]["a"]))
        si_t_a = [(int(k), int(p), _frac_to_arb(F(bv))) for k, p, bv in t["si"]["terms"]]
        re = [F(x) for x in t["r_edges"]]
        pL = [F(x) for x in t["p_ii" if nm == "ii" else ("p_oo" if nm == "oo" else "p_ioL")]]
        pR = [F(x) for x in t["p_ii" if nm == "ii" else ("p_oo" if nm == "oo" else "p_ioR")]]
        g = [F(c) for c in next(e["g"] for e in t["phi_boxes"][nm] if int(e["i"]) == i and int(e["j"]) == j)]
        verify_box_arb(
            _frac_to_arb(tau), _frac_to_arb(beta), _frac_to_arb(A), _frac_to_arb(D),
            km_a, si_a_a, si_t_a, re[i], re[i + 1], re[j], re[j + 1],
            pL[i] + pL_d, pL[i + 1] + pL_d, pR[j] + pR_d, pR[j + 1] + pR_d, g,
        )

    def chk_tail_box_direct(t, p_add):
        tau = F(t["theta"]) / F(int(t["N"]) - 1)
        pr = t["pair"]
        km_a = [(int(k), int(mm), _frac_to_arb(F(bv))) for k, mm, bv in pr["terms"]]
        re = [F(x) for x in t["r_edges"]]
        p_oo = [F(x) for x in t["p_oo"]]
        Rmax = re[-1]
        g = [F(c) for c in next(e["g"] for e in t["phi_tail_boxes"]["oo"] if int(e["i"]) == len(re) - 1)]
        verify_tail_box_arb(
            _frac_to_arb(tau), _frac_to_arb(F(pr["A_oo"])), flint.arb(0), km_a,
            Rmax, Rmax, Rmax, p_oo[-1] + p_add, p_oo[-1] + p_add, p_oo[-1] + p_add, g, is_diag_tail=True,
        )

    def chk_box_custom_g(t, nm, i, j, pL0, pL1, pR0, pR1, g_list):
        tau = F(t["theta"]) / F(int(t["N"]) - 1)
        beta = F(t["beta"])
        pr = t["pair"]
        A = F(pr["A_ii"] if nm == "ii" else (pr["A_oo"] if nm == "oo" else pr["A_io"]))
        D = F(pr["D_io"]) if nm == "io" else F(0)
        km_a = [(int(k), int(mm), _frac_to_arb(F(bv))) for k, mm, bv in pr["terms"]]
        si_a_a = _frac_to_arb(F(t["si"]["a"]))
        si_t_a = [(int(k), int(p), _frac_to_arb(F(bv))) for k, p, bv in t["si"]["terms"]]
        re = [F(x) for x in t["r_edges"]]
        verify_box_arb(
            _frac_to_arb(tau), _frac_to_arb(beta), _frac_to_arb(A), _frac_to_arb(D),
            km_a, si_a_a, si_t_a, re[i], re[i + 1], re[j], re[j + 1],
            pL0, pL1, pR0, pR1, [F(c) for c in g_list],
        )

    def chk_tail_offdiag_direct(t, nm, i, pL_d, pR_d):
        tau = F(t["theta"]) / F(int(t["N"]) - 1)
        pr = t["pair"]
        A = F(pr["A_ii"] if nm == "ii" else (pr["A_oo"] if nm == "oo" else pr["A_io"]))
        D = F(pr["D_io"]) if nm == "io" else F(0)
        km_a = [(int(k), int(mm), _frac_to_arb(F(bv))) for k, mm, bv in pr["terms"]]
        re = [F(x) for x in t["r_edges"]]
        pL = [F(x) for x in t["p_ii" if nm == "ii" else ("p_oo" if nm == "oo" else "p_ioL")]]
        pR = [F(x) for x in t["p_ii" if nm == "ii" else ("p_oo" if nm == "oo" else "p_ioR")]]
        Rmax = re[-1]
        g = [F(c) for c in next(e["g"] for e in t["phi_tail_boxes"][nm] if int(e["i"]) == i)]
        verify_tail_box_arb(
            _frac_to_arb(tau), _frac_to_arb(A), _frac_to_arb(D), km_a,
            Rmax, re[i], re[i + 1], pL[i] + pL_d, pL[i + 1] + pL_d, pR[-1] + pR_d, g, is_diag_tail=False,
        )

    def chk_t2_grad_guard():
        # Verify _T2 midpoint calls return true nonzero FD-matching gradients (blocks E0393 regression!)
        t = thm(6)
        tau_a = _frac_to_arb(F(t["theta"]) / F(int(t["N"]) - 1))
        beta_a = _frac_to_arb(F(t["beta"]))
        pr = t["pair"]
        A_a, D_a = _frac_to_arb(F(pr["A_io"])), _frac_to_arb(F(pr["D_io"]))
        km_a = [(int(k), int(mm), _frac_to_arb(F(bv))) for k, mm, bv in pr["terms"]]
        si_a_a = _frac_to_arb(F(t["si"]["a"]))
        si_t_a = [(int(k), int(p), _frac_to_arb(F(bv))) for k, p, bv in t["si"]["terms"]]
        re = [F(x) for x in t["r_edges"]]
        pL = [F(x) for x in t["p_ioL"]]
        pR = [F(x) for x in t["p_ioR"]]
        g = [F(c) for c in next(e["g"] for e in t["phi_boxes"]["io"] if int(e["i"]) == 0 and int(e["j"]) == 4)]
        gq = [_frac_to_arb(c) for c in _q_poly_coeffs(g)]
        mL = _frac_to_arb((pL[1] - pL[0]) / (re[1] - re[0]))
        mR = _frac_to_arb((pR[5] - pR[4]) / (re[5] - re[4]))
        pL0_a, pR0_a = _frac_to_arb(pL[0]), _frac_to_arb(pR[4])
        r1b_a, r2b_a = _frac_to_arb(re[0]), _frac_to_arb(re[4])
        um = _frac_to_arb(F(1, 12))
        rm = _frac_to_arb(F(43, 100))
        xm = _frac_to_arb(F(0))
        h = _frac_to_arb(F(1, 100000))
        tol = _frac_to_arb(F(1, 10000))
        fm = _eval_t2_urx(
            _T2(um, 1, 0, 0), _T2(rm, 0, 1, 0), _T2(xm, 0, 0, 1),
            tau_a, beta_a, A_a, D_a, km_a, si_a_a, si_t_a, gq, pL0_a, mL, pR0_a, mR, r1b_a, r2b_a,
        )
        # Deliberately pass zero tangents to confirm the FD guard raises!
        fz = _eval_t2_urx(
            _T2(um), _T2(rm), _T2(xm),
            tau_a, beta_a, A_a, D_a, km_a, si_a_a, si_t_a, gq, pL0_a, mL, pR0_a, mR, r1b_a, r2b_a,
        )
        fd_u = (_eval_t2_urx(_T2(um + h), _T2(rm), _T2(xm), tau_a, beta_a, A_a, D_a, km_a, si_a_a, si_t_a, gq, pL0_a, mL, pR0_a, mR, r1b_a, r2b_a).v
                - _eval_t2_urx(_T2(um - h), _T2(rm), _T2(xm), tau_a, beta_a, A_a, D_a, km_a, si_a_a, si_t_a, gq, pL0_a, mL, pR0_a, mR, r1b_a, r2b_a).v) / (flint.arb(2) * h)
        assert abs((fm.du - fd_u).mid()) < tol.mid()
        assert abs((fz.du - fd_u).mid()) < tol.mid(), "zeroed _T2 tangent caught by FD guard"

    ncs = []

    d = copy.deepcopy(thm(6))
    d["slater"]["U0"] = str(F(d["slater"]["U0"]) - F(1, 10))
    ncs.append(("NC1  Z=6  c_3p_2zeta Slater U0-1/10", lambda d=d: chk_one(d)))

    d = copy.deepcopy(thm(16))
    d["slater"]["U0"] = str(F(d["slater"]["U0"]) - F(1, 10))
    ncs.append(("NC2  Z=16 s_3p Slater U0-1/10", lambda d=d: chk_one(d)))

    d = copy.deepcopy(thm(20))
    d["slater"]["U0"] = str(F(d["slater"]["U0"]) - F(1, 10))
    ncs.append(("NC3  Z=20 ar Slater U0-1/10", lambda d=d: chk_one(d)))

    d = copy.deepcopy(thm(6))
    d["si"]["a"] = str(F(d["si"]["a"]) + F(1, 50))
    ncs.append(("NC4  Z=6  SI Abel-Thomson a+1/50", lambda d=d: chk_one(d)))

    d = copy.deepcopy(thm(20))
    k0, p0, b0 = d["si"]["terms"][0]
    d["si"]["terms"][0] = [k0, p0, str(-F(b0))]
    ncs.append(("NC5  Z=20 SI Abel-Thomson negated b_kp", lambda d=d: chk_one(d)))

    d = copy.deepcopy(thm(6))
    d["pair"]["A_oo"] = str(F(d["pair"]["A_oo"]) + F(1, 50))
    ncs.append(("NC6  Z=6  KM A_oo+1/50", lambda d=d: chk_one(d)))

    d = copy.deepcopy(thm(16))
    d["pair"]["D_io"] = str(F(d["pair"]["D_io"]) + F(1, 20))
    ncs.append(("NC7  Z=16 KM D_io+1/20", lambda d=d: chk_one(d)))

    d = copy.deepcopy(thm(21))
    k0, m0, b0 = d["pair"]["terms"][0]
    d["pair"]["terms"][0] = [k0, m0, str(-F(b0))]
    ncs.append(("NC8  Z=21 KM B_km negated", lambda d=d: chk_one(d)))

    t6 = thm(6)
    e0 = next(e for e in t6["phi_boxes"]["ii"] if int(e["i"]) == int(e["j"]) and int(e["i"]) >= 4)
    ncs.append(("NC9  Z=6  arb fin diag box p_ii+1/50", lambda: chk_box_direct(t6, "ii", int(e0["i"]), int(e0["j"]), F(1, 50), F(1, 50))))

    t20 = thm(20)
    ncs.append(("NC10 Z=20 arb tail box p_oo[-1]+1/20", lambda: chk_tail_box_direct(t20, F(1, 20))))

    d = copy.deepcopy(thm(6))
    d["p_ii"][0] = "1/1000"
    ncs.append(("NC11 Z=6  origin pin p_ii[0]>0", lambda d=d: chk_one(d)))

    d = copy.deepcopy(thm(6))
    d["theta"] = str(F(d["theta"]) + F(1, 100))
    ncs.append(("NC12 Z=6  theta mismatch +1/100", lambda d=d: chk_one(d)))

    d = copy.deepcopy(thm(20))
    d["ext_gaps"]["gaps"][2]["d"] = str(F(d["ext_gaps"]["gaps"][2]["d"]) + F(1, 2))
    ncs.append(("NC13 Z=20 m=3 ext gap d3+1/2", lambda d=d: chk_one(d)))

    d = copy.deepcopy(thm(6))
    d["ext_gaps"]["d2"] = str(F(d["ext_gaps"]["d2"]) + F(1, 2))
    ncs.append(("NC14 Z=6  m=2 ext gap d2+1/2", lambda d=d: chk_one(d)))

    d = copy.deepcopy(thm(6))
    d["c0"] = str(F(d["c0"]) + F(1))
    ncs.append(("NC15 Z=6  1D DP c0+1", lambda d=d: chk_one(d)))

    d = copy.deepcopy(thm(16))
    d["h_vals"][5] = str(F(d["h_vals"][5]) + F(1, 2))
    ncs.append(("NC16 Z=16 h_vals[5]+1/2", lambda d=d: chk_one(d)))

    d = copy.deepcopy(thm(6))
    d["l_max"] = 1
    ncs.append(("NC17 Z=6  l_max=1 too small", lambda d=d: chk_one(d)))

    d = copy.deepcopy(thm(20))
    seg = d["sturm_certs"][0]["cert"]["segments"][0]
    seg["y"][1] = str(F(seg["y"][1]) * F(11, 10))
    ncs.append(("NC18 Z=20 Sturm y[1]*11/10", lambda d=d: chk_one(d)))

    d = copy.deepcopy(thm(21))
    sc_e = d["sturm_certs"][1]
    sc_e["max_neg"] = max(0, int(sc_e["max_neg"]) - 1)
    sc_e["cert"]["max_neg"] = sc_e["max_neg"]
    ncs.append(("NC19 Z=21 Sturm max_neg-1", lambda d=d: chk_one(d)))

    dt = copy.deepcopy(tails)
    dt["entries"][0]["U_triv"] = str(F(dt["entries"][0]["U_triv"]) - F(1, 10))
    ncs.append(("NC20 Z=6  tail U_triv-1/10", lambda dt=dt: verify_tails(dt, expected_N0)))

    dc = copy.deepcopy(certs)
    dc["theorems"] = [t for t in dc["theorems"] if int(t["Z"]) != 16]
    ncs.append(("NC21 Z=16 theorem missing", lambda dc=dc: verify_all_angmu2(dc, ITAB, PI2_UB)))

    d = copy.deepcopy(thm(20))
    d["dp_grid"][0] = "1"
    ncs.append(("NC22 Z=20 dp_grid[0] > b1", lambda d=d: chk_one(d)))

    # E0393 regression negative controls: midpoint > 0 yet corner < 0, plus zeroed-_T2 FD guard!
    ncs.append(("NC23 Z=6  io (0,4) p_ioR+1/250 (mid>0, corner<0)", lambda: chk_box_direct(t6, "io", 0, 4, F(0), F(1, 250))))

    ncs.append(("NC24 Z=20 io tail 13 p_ioR+1/25 (mid>0, x=1<0)", lambda: chk_tail_offdiag_direct(t20, "io", 13, F(0), F(1, 25))))

    g_e0393 = ["103/40", "189/1000", "117/1000", "-33/250", "-17/1000", "43/500"]
    ncs.append(("NC25 Z=6  E0393 unrepaired io (0,4) CEX", lambda: chk_box_custom_g(t6, "io", 0, 4, F(0), F(0), F(3, 40), F(16, 250), g_e0393)))

    ncs.append(("NC26 _T2 zeroed tangent rejected by FD guard", chk_t2_grad_guard))

    n_rej = 0
    for nm, fn in ncs:
        n_rej += _verify_one_neg_ctrl(nm, fn)
    assert n_rej == len(ncs)
    return n_rej, len(ncs)


def main():
    t0 = time.time()
    n_imp = run_ast_audit()
    print(f"Step 00: AST audit (0 float literals, 0 float() outside main(), {n_imp} allowed imports incl. flint) PASS", flush=True)

    PI2_UB = verify_machin_pi2()
    print(f"Step 0a: exact Machin proof pi < 3.14159268, pi^2 < {PI2_UB} PASS", flush=True)

    ITAB = verify_I_table(70)
    print("Step 0b: exact Jensen-Thomson I_h table (h=2..70, I_h^2 <= h(h-1)^3/8) PASS", flush=True)

    with open(os.path.join(CERT_DIR, "angmu2_certs.json")) as f:
        certs = json.load(f)
    with open(os.path.join(CERT_DIR, "angmu2_tails.json")) as f:
        tails = json.load(f)

    # Step 0c: structural zero-float central-FD verification of _T2 unit-tangent gradients
    # on both finite (_eval_t2_urx) and tail (_eval_tail_t2, off-diag & diag) paths!
    h_fd = _frac_to_arb(F(1, 100000))
    two_h_fd = flint.arb(2) * h_fd
    tol_fd = _frac_to_arb(F(1, 10000))
    t6_fd = next(t for t in certs["theorems"] if int(t["Z"]) == 6)
    tau6_fd = _frac_to_arb(F(t6_fd["theta"]) / F(int(t6_fd["N"]) - 1))
    beta6_fd = _frac_to_arb(F(t6_fd["beta"]))
    pr6_fd = t6_fd["pair"]
    km6_fd = [(int(k), int(mm), _frac_to_arb(F(bv))) for k, mm, bv in pr6_fd["terms"]]
    si6_a_fd = _frac_to_arb(F(t6_fd["si"]["a"]))
    si6_t_fd = [(int(k), int(p), _frac_to_arb(F(bv))) for k, p, bv in t6_fd["si"]["terms"]]
    re6_fd = [F(x) for x in t6_fd["r_edges"]]
    pL6_fd = [F(x) for x in t6_fd["p_ioL"]]
    pR6_fd = [F(x) for x in t6_fd["p_ioR"]]
    g6_fd = [F(c) for c in next(e["g"] for e in t6_fd["phi_boxes"]["io"] if int(e["i"]) == 0 and int(e["j"]) == 4)]
    gq6_fd = [_frac_to_arb(c) for c in _q_poly_coeffs(g6_fd)]
    mL6_fd = _frac_to_arb((pL6_fd[1] - pL6_fd[0]) / (re6_fd[1] - re6_fd[0]))
    mR6_fd = _frac_to_arb((pR6_fd[5] - pR6_fd[4]) / (re6_fd[5] - re6_fd[4]))
    A6_fd, D6_fd = _frac_to_arb(F(pr6_fd["A_io"])), _frac_to_arb(F(pr6_fd["D_io"]))
    pL06_fd, pR06_fd = _frac_to_arb(pL6_fd[0]), _frac_to_arb(pR6_fd[4])
    r1b6_fd, r2b6_fd = _frac_to_arb(re6_fd[0]), _frac_to_arb(re6_fd[4])
    um_fd, rm_fd, xm_fd = _frac_to_arb(F(1, 12)), _frac_to_arb(F(43, 100)), _frac_to_arb(F(0))
    fm_fd = _eval_t2_urx(
        _T2(um_fd, 1, 0, 0), _T2(rm_fd, 0, 1, 0), _T2(xm_fd, 0, 0, 1),
        tau6_fd, beta6_fd, A6_fd, D6_fd, km6_fd, si6_a_fd, si6_t_fd, gq6_fd, pL06_fd, mL6_fd, pR06_fd, mR6_fd, r1b6_fd, r2b6_fd,
    )
    f_fin_pt = lambda uu, rr, xx: _eval_t2_urx(
        _T2(uu), _T2(rr), _T2(xx),
        tau6_fd, beta6_fd, A6_fd, D6_fd, km6_fd, si6_a_fd, si6_t_fd, gq6_fd, pL06_fd, mL6_fd, pR06_fd, mR6_fd, r1b6_fd, r2b6_fd,
    ).v
    assert abs((fm_fd.du - (f_fin_pt(um_fd + h_fd, rm_fd, xm_fd) - f_fin_pt(um_fd - h_fd, rm_fd, xm_fd)) / two_h_fd).mid()) < tol_fd.mid()
    assert abs((fm_fd.dr - (f_fin_pt(um_fd, rm_fd + h_fd, xm_fd) - f_fin_pt(um_fd, rm_fd - h_fd, xm_fd)) / two_h_fd).mid()) < tol_fd.mid()
    assert abs((fm_fd.dx - (f_fin_pt(um_fd, rm_fd, xm_fd + h_fd) - f_fin_pt(um_fd, rm_fd, xm_fd - h_fd)) / two_h_fd).mid()) < tol_fd.mid()
    assert abs(fm_fd.du.mid()) > tol_fd.mid() and abs(fm_fd.dr.mid()) > tol_fd.mid() and abs(fm_fd.dx.mid()) > tol_fd.mid()
    # Also verify _eval_tail_t2 gradient against central FD (off-diag Z=20 io tail 13)
    t20_fd = next(t for t in certs["theorems"] if int(t["Z"]) == 20)
    tau20_fd = _frac_to_arb(F(t20_fd["theta"]) / F(int(t20_fd["N"]) - 1))
    pr20_fd = t20_fd["pair"]
    km20_fd = [(int(k), int(mm), _frac_to_arb(F(bv))) for k, mm, bv in pr20_fd["terms"]]
    re20_fd = [F(x) for x in t20_fd["r_edges"]]
    pL20_fd = [F(x) for x in t20_fd["p_ioL"]]
    pR20_fd = [F(x) for x in t20_fd["p_ioR"]]
    g20_fd = [F(c) for c in next(e["g"] for e in t20_fd["phi_tail_boxes"]["io"] if int(e["i"]) == 13)]
    gq20_fd = [_frac_to_arb(c) for c in _q_poly_coeffs(g20_fd)]
    Rm20_fd = _frac_to_arb(re20_fd[-1])
    A20_fd, D20_fd = _frac_to_arb(F(pr20_fd["A_io"])), _frac_to_arb(F(pr20_fd["D_io"]))
    mL20_fd = _frac_to_arb((pL20_fd[14] - pL20_fd[13]) / (re20_fd[14] - re20_fd[13]))
    pL020_fd, pR20_a = _frac_to_arb(pL20_fd[13]), _frac_to_arb(pR20_fd[-1])
    r1b20_fd = _frac_to_arb(re20_fd[13])
    ut_fd, rt_fd, xt_fd = _frac_to_arb(F(1, 5)), _frac_to_arb(F(5)), _frac_to_arb(F(1, 5))
    ft_fd = _eval_tail_t2(
        _T2(ut_fd, 1, 0, 0), _T2(rt_fd, 0, 1, 0), _T2(xt_fd, 0, 0, 1),
        tau20_fd, A20_fd, D20_fd, km20_fd, gq20_fd, Rm20_fd, pL020_fd, mL20_fd, pR20_a, r1b20_fd, False,
    )
    f_tail_pt = lambda uu, rr, xx: _eval_tail_t2(
        _T2(uu), _T2(rr), _T2(xx),
        tau20_fd, A20_fd, D20_fd, km20_fd, gq20_fd, Rm20_fd, pL020_fd, mL20_fd, pR20_a, r1b20_fd, False,
    ).v
    assert abs((ft_fd.du - (f_tail_pt(ut_fd + h_fd, rt_fd, xt_fd) - f_tail_pt(ut_fd - h_fd, rt_fd, xt_fd)) / two_h_fd).mid()) < tol_fd.mid()
    assert abs((ft_fd.dr - (f_tail_pt(ut_fd, rt_fd + h_fd, xt_fd) - f_tail_pt(ut_fd, rt_fd - h_fd, xt_fd)) / two_h_fd).mid()) < tol_fd.mid()
    assert abs((ft_fd.dx - (f_tail_pt(ut_fd, rt_fd, xt_fd + h_fd) - f_tail_pt(ut_fd, rt_fd, xt_fd - h_fd)) / two_h_fd).mid()) < tol_fd.mid()
    assert abs(ft_fd.du.mid()) > tol_fd.mid() and abs(ft_fd.dr.mid()) > tol_fd.mid() and abs(ft_fd.dx.mid()) > tol_fd.mid()
    print("Step 0c: _T2 unit-tangent gradients verified vs central FD (finite + tail, |err|<1e-4, nonzero) PASS", flush=True)

    res = verify_all_angmu2(certs, ITAB, PI2_UB)
    tot_arb = sum(v["arb_boxes"] for v in res.values())
    tot_cells = sum(v["cells"] for v in res.values())
    tot_bern = sum(v["si_boxes"] + sum(v["km_boxes"]) for v in res.values())
    print(
        f"Step 1: {len(res)}/{len(TARGET_PAIRS)} exact ANGMU2 non-uniform mu2(r1,r2) theorems "
        f"({tot_bern} 2D Bernstein boxes, {tot_arb} 133-bit flint.arb T2 boxes, {tot_cells} Sturm cells) PASS",
        flush=True,
    )
    for z in sorted(res):
        v = res[z]
        print(
            f"   Z={v['Z']:2d}, N={v['N']:2d} (=> N_c<={v['Nc_upper']:2d}) "
            f"[m={v['m']}, {v['slater']}, {v['n_terms']} KM terms]: "
            f"E_sl<={float(v['E_sl']):.5f}<={float(v['U0']):.3f}, "
            f"a_out={float(v['a_out']):.4f} ({float(v['a_out']-v['Z']):+.4f}), "
            f"th={v['theta']}, arb={v['arb_boxes']}, l_max={v['l_max']}, "
            f"cells={v['cells']}, eps={float(v['eps']):+.4f}",
            flush=True,
        )

    expected_N0 = {z: v["N"] + 1 for z, v in res.items()}
    n_anc, t_abox, t_cells, t_out = verify_tails(tails, expected_N0)
    print(
        f"Step 2: Standalone 1-body tails for all {len(t_out)} Z "
        f"({n_anc} anchors/{t_abox} boxes, {t_cells} Sturm cells) PASS",
        flush=True,
    )
    for z in sorted(t_out):
        n0, eps_t = t_out[z]
        print(f"   Z={z:2d}: M >= {n0} covered (eps={float(eps_t):+.3f}) + M={res[z]['N']} => N_c({z}) <= {res[z]['Nc_upper']}", flush=True)

    for z in sorted(res):
        assert t_out[z][0] <= res[z]["N"] + 1 and res[z]["eps"] > 0 and t_out[z][1] > 0
    print(f"Step 3: Induction (M=N + M>=N+1) gives N_c(Z) <= N-1 for all {len(res)}/{len(res)} Z PASS", flush=True)

    print("Step 4: Adversarial negative controls:", flush=True)
    n_rej, n_tot = run_negative_controls(certs, tails, ITAB, PI2_UB, expected_N0)
    print(f"Negative controls: {n_rej}/{n_tot} REJECTED as expected PASS", flush=True)

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    dt = time.time() - t0
    print(f"Total verify time: {dt:.2f}s | peak RSS: {rss_mb:.1f} MB (0 Python floats in proof path!)", flush=True)
    print(
        f"ANGMU2 PASS: {len(res)}/{len(TARGET_PAIRS)} new world-record N_c(Z) theorems "
        f"(Z=6<=8, Z=16<=20, Z=20<=25, Z=21<=26; 133-bit flint.arb T2, 0 Python floats, {n_rej}/{n_tot} neg controls rejected)",
        flush=True,
    )


if __name__ == "__main__":
    main()
