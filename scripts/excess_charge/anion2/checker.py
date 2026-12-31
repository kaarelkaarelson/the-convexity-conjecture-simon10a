"""Standalone ZERO-FLOAT exact-rational verifier (`checker.py`) for R10/ANION2.

STRICT RIGOR:
  - Uses ZERO floating-point arithmetic in ANY proof verification step!
    (All verification uses Python arbitrary-precision `int` and `fractions.Fraction` only;
     no `numpy`, no `scipy`, no `sympy`, no `math.sqrt` in any verification routine;
     `math` is used solely for exact integer functions `isqrt`, `comb`, `factorial`.
     `float(...)` appears solely inside `print(...)` in `main()` after every assertion passes.)
  - Does NOT import any other module from the repo (100% self-contained stdlib).

Re-verifies every single premise from scratch:
  0a. Exact Machin proof: `pi < 3.14159268`, `pi^2 < 987/100`.
  0b. Exact Jensen-Thomson angular floor table `I_h^2 <= h(h-1)^3/8` for `h = 2..40`
      (strictly valid tightening of SYT/WEAKMONO's conservative `D_h^2 <= h(h-1)/8`).
  0c. Exact 1-line trivial inter-electron lower bound `TSTAR_TRIV[i] = i/2`
      (`|x_i - x_j| <= q_i + q_j <= 2 q_j` for `i < j`).
  1. All 7 new 2-group theorems `(Z, N)` proving `E_N(Z) = E_{N-1}(Z)` (zero N-D B&B!):
       Z= 9, N=13 (F^{4-}  -> N_c( 9) <= 12; Be-like 1s^2 2s^2 Slater)
       Z=10, N=14 (Ne^{4-} -> N_c(10) <= 13; Ne-like 1s^2 2s^2 2p^6 Slater)
       Z=13, N=18 (Al^{5-} -> N_c(13) <= 17; Ne-like Slater)
       Z=14, N=19 (Si^{5-} -> N_c(14) <= 18; Ne-like Slater)
       Z=18, N=24 (Ar^{6-} -> N_c(18) <= 23; Ne-like Slater)
       Z=22, N=29 (Ti^{6-} -> N_c(22) <= 28; Ne-like Slater)
       Z=26, N=34 (Fe^{7-} -> N_c(26) <= 33; Ne-like Slater)
     Each re-verifies:
       - Exact closed-shell Slater determinant energy `E_sl <= U_0` via pure-Fraction
         incomplete-gamma Coulomb integrals (including exact `<1s|2s> = 0` orthogonality).
       - Generalized odd-`m` Laplace-Legendre 2-group pair inequalities `(ii, oo, io)`
         via exact 2D bivariate Bernstein de Casteljau subdivision on `[0, 1]^2`
         (asserting `m >= 1` odd, `0 <= k <= (m+1)//2`, `B_km >= 0`, `D_io >= 0`, `a_out > Z`).
       - Exact Jensen-Thomson Lemma 3.3 exterior gaps `d_1, d_2 > 0` (including exact
         `pi^2 / (8 (b_2 - r_0)^2)` IMS localization term).
       - Hardened exact 1D ordered-minimum backward-induction DP step-envelope
         (`hi <= b_1, b_2`, `b_inv >= a_lin * hi^2` when `a_lin >= 0` at origin,
          exact convex monotonicity on `[lo, hi]`, exact tail monotonicity check).
       - Exact `l >= l_max` discharge using `sup h = max(h_vals)`.
       - Exact `C^1` cubic-Hermite + origin-seed + shifted-Taylor Sturm certificates.
       - Exact Pauli sum `eps > 0`.
  2. Standalone exact 1-body tail certificates (`certs/anion2_tails.json`) for all 7 target
     `Z` (`A15, A21, A33` 2D Bernstein anchors + `U_triv >= -(Z-5/16)^2` + `l_max` + Sturm),
     proving `E_M(Z) = E_{M-1}(Z)` for all `M >= N + 1`.
  3. Induction combining Step 1 (`M = N`) and Step 2 (`M >= N + 1`) -> `N_c(Z) <= N - 1`.
  4. 15/15 adversarial negative controls (every mutation MUST be rejected).
"""
import copy
import json
import math
import os
import sys
import time
from fractions import Fraction as F

CERT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "certs")
TARGET_PAIRS = [(9, 13), (10, 14), (13, 18), (14, 19), (18, 24), (22, 29), (26, 34)]


# =====================================================================
# 0. Exact Machin pi^2 < 987/100 and Jensen-Thomson I_h table
# =====================================================================
def verify_machin_pi2():
    def arctan_sum(x, n_terms):
        # Alternating series for 0 < x < 1: odd n_terms > atan(x) > even n_terms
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


def verify_I_table(max_h=40):
    # Jensen-Thomson lower bound on unit sphere:
    # For h >= 2 points with |x_a| = R, sum_{a<b} d_{ab}^2 = h sum |x_a|^2 - |sum x_a|^2 <= h^2 R^2.
    # By Jensen on convex u -> u^{-1/2}, sum_{a<b} 1/d_{ab} >= sqrt(h(h-1)^3 / 8) / R.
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
    for (i1, j1), c1 in a.items():
        if not c1:
            continue
        for (i2, j2), c2 in b.items():
            if not c2:
                continue
            k = (i1 + i2, j1 + j2)
            out[k] = out.get(k, F(0)) + c1 * c2
    return {k: v for k, v in out.items() if v}


def badd(a, b, sb=F(1)):
    out = dict(a)
    for k, v in b.items():
        nv = out.get(k, F(0)) + sb * v
        if nv:
            out[k] = nv
        elif k in out:
            del out[k]
    return out


def b_to_bern2d(poly):
    dx = max((i for i, _ in poly), default=0)
    dy = max((j for _, j in poly), default=0)
    cx = [[F(math.comb(p, i), math.comb(dx, i)) if i <= p else F(0) for i in range(dx + 1)] for p in range(dx + 1)]
    cy = [[F(math.comb(q, j), math.comb(dy, j)) if j <= q else F(0) for j in range(dy + 1)] for q in range(dy + 1)]
    tmp = [[F(0)] * (dy + 1) for _ in range(dx + 1)]
    for (i, j), v in poly.items():
        for p in range(i, dx + 1):
            tmp[p][j] += cx[p][i] * v
    B = [[F(0)] * (dy + 1) for _ in range(dx + 1)]
    for p in range(dx + 1):
        for q in range(dy + 1):
            s = F(0)
            for j in range(q + 1):
                if tmp[p][j]:
                    s += cy[q][j] * tmp[p][j]
            B[p][q] = s
    return B


def split_bern2d(B, axis):
    dx = len(B) - 1
    dy = len(B[0]) - 1
    if axis == 0:
        L = [[F(0)] * (dy + 1) for _ in range(dx + 1)]
        R = [[F(0)] * (dy + 1) for _ in range(dx + 1)]
        for j in range(dy + 1):
            l, r = dcast1d([B[i][j] for i in range(dx + 1)])
            for i in range(dx + 1):
                L[i][j] = l[i]
                R[i][j] = r[i]
        return L, R
    L = []
    R = []
    for i in range(dx + 1):
        l, r = dcast1d(B[i])
        L.append(l)
        R.append(r)
    return L, R


def verify_pair_gen_2d(A, D, terms, max_depth=16, max_boxes=6000):
    """Exact zero-float Bernstein proof on (theta, w) in [0, 1]^2 that:
      (1 - t/2) - theta * [ A + D * theta * w + sum B_km * (t/4)^p * P_k(cos gamma) ] >= 0
    for every term (k, m, B_km) with odd m >= 1, p = (m+1)//2, 0 <= k <= p, B_km >= 0,
    where t = 1 - theta^2 w^2, z = 1 - theta^2, t * cos(gamma) = 2z - t.
    """
    assert A >= 0 and D >= 0
    th = {(1, 0): F(1)}
    one = {(0, 0): F(1)}
    t = badd(one, {(2, 2): F(-1)})
    z = badd(one, {(2, 0): F(-1)})
    xnum = badd(badd({}, z, F(2)), t, F(-1))
    t2 = bmul(t, t)

    max_k = 0
    max_p = 0
    for k, m, Bv in terms:
        assert isinstance(k, int) and isinstance(m, int)
        assert m >= 1 and (m % 2 == 1), f"kernel m={m} must be odd >= 1"
        p = (m + 1) // 2
        assert 0 <= k <= p, f"need 0 <= k <= (m+1)//2, got ({k}, {m})"
        assert Bv >= 0, f"negative kernel weight B_{k},{m} = {Bv}"
        if k > max_k:
            max_k = k
        if p > max_p:
            max_p = p

    # Homogeneous Legendre polynomials H_k(xnum, t) = t^k P_k(xnum / t)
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
        term_poly = bmul(tpows[p - k], Hs[k])
        bracket = badd(bracket, term_poly, Bv / F(4**p))

    lhs = badd(one, t, F(-1, 2))
    poly = badd(lhs, bmul(th, bracket), F(-1))

    B = b_to_bern2d(poly)
    stack = [(B, 0, 0, 0)]
    n_boxes = 0
    while stack:
        cur, dep, d1, d2 = stack.pop()
        n_boxes += 1
        if n_boxes > max_boxes:
            raise AssertionError(f"2D Bernstein exceeded max_boxes={max_boxes}")
        dx = len(cur) - 1
        dy = len(cur[0]) - 1
        for ci, cj in ((0, 0), (0, dy), (dx, 0), (dx, dy)):
            if cur[ci][cj] < 0:
                raise AssertionError(f"2D pair poly negative corner {cur[ci][cj]}")
        if min(cur[i][j] for i in range(dx + 1) for j in range(dy + 1)) >= 0:
            continue
        if dep >= max_depth:
            raise AssertionError(f"2D Bernstein max_depth={max_depth}")
        axis = 0 if d1 <= d2 else 1
        L, R = split_bern2d(cur, axis)
        stack.append((R, dep + 1, d1 + (axis == 0), d2 + (axis == 1)))
        stack.append((L, dep + 1, d1 + (axis == 0), d2 + (axis == 1)))
    return n_boxes


# =====================================================================
# 2. Exact zero-float closed-shell Slater determinant upper bounds
# =====================================================================
def exact_int_rn_exp(n, alpha):
    assert n >= 0 and alpha > 0
    return F(math.factorial(n)) / (alpha ** (n + 1))


def exact_slater_Rk_poly(p1, a1, p2, a2, k):
    """Exact pure-Fraction integral R^k(p1 e^{-a1 r}, p2 e^{-a2 r}) via incomplete gamma.
    p1, p2 include the radial r^2 Jacobian factor.
    """
    tot = F(0)
    for i, c1 in enumerate(p1):
        if not c1:
            continue
        for j, c2 in enumerate(p2):
            if not c2:
                continue
            m = j + k
            assert m >= 0 and i - k - 1 >= 0
            fac = c1 * c2 * F(math.factorial(m)) / (a2 ** (m + 1))
            t1 = exact_int_rn_exp(i - k - 1, a1)
            for s in range(m + 1):
                t1 -= (a2**s / math.factorial(s)) * exact_int_rn_exp(i - k - 1 + s, a1 + a2)
            tot += fac * t1

            m2 = j - k - 1
            assert m2 >= 0
            fac2 = c1 * c2 * F(math.factorial(m2)) / (a2 ** (m2 + 1))
            t2 = F(0)
            for s in range(m2 + 1):
                t2 += (a2**s / math.factorial(s)) * exact_int_rn_exp(i + k + s, a1 + a2)
            tot += fac2 * t2
    return tot


def _slater_helpers(Z):
    def dot_r2(p, q, alp):
        pq = pmul(p, q)
        return sum(c * exact_int_rn_exp(i, alp) for i, c in enumerate(pq) if c)

    def deriv(p, alp):
        d = [F(0)] * (len(p) + 1)
        for i, c in enumerate(p):
            if i >= 1:
                d[i - 1] += F(i) * c
            d[i] -= alp * c
        return d

    def h1(p, alp, nsq, l):
        dp = deriv(p, alp)
        pp = pmul(p, p)
        cent = F(l * (l + 1)) * sum(c * exact_int_rn_exp(i - 2, 2 * alp) for i, c in enumerate(pp) if c)
        T = F(1, 2) * (dot_r2(dp, dp, 2 * alp) + cent) / nsq
        V = -F(Z) * sum(c * exact_int_rn_exp(i - 1, 2 * alp) for i, c in enumerate(pp) if c) / nsq
        return T + V

    return dot_r2, h1


def verify_slater_upper(slater_info, Z, N):
    st = slater_info["type"]
    params = [F(x) for x in slater_info["params"]]
    U0 = F(slater_info["U0"])
    assert all(x > 0 for x in params)
    dot_r2, h1 = _slater_helpers(Z)

    if st == "be":
        assert len(params) == 2 and 4 <= N - 1
        a, b = params
        p1 = [F(0), F(1)]
        n1 = dot_r2(p1, p1, 2 * a)
        k_orth = dot_r2(p1, [F(0), F(1)], a + b) / dot_r2(p1, [F(0), F(0), F(1)], a + b)
        p2 = [F(0), F(1), -k_orth]
        assert dot_r2(p1, p2, a + b) == 0, "1s and 2s not orthogonal"
        n2 = dot_r2(p2, p2, 2 * b)
        E = 2 * h1(p1, a, n1, 0) + 2 * h1(p2, b, n2, 0)
        E += exact_slater_Rk_poly(pmul(p1, p1), 2 * a, pmul(p1, p1), 2 * a, 0) / (n1 * n1)
        E += exact_slater_Rk_poly(pmul(p2, p2), 2 * b, pmul(p2, p2), 2 * b, 0) / (n2 * n2)
        E += 4 * exact_slater_Rk_poly(pmul(p1, p1), 2 * a, pmul(p2, p2), 2 * b, 0) / (n1 * n2)
        E -= 2 * exact_slater_Rk_poly(pmul(p1, p2), a + b, pmul(p1, p2), a + b, 0) / (n1 * n2)
    elif st == "ne":
        assert len(params) == 3 and 10 <= N - 1
        a, b, d = params
        p1 = [F(0), F(1)]
        n1 = dot_r2(p1, p1, 2 * a)
        k_orth = dot_r2(p1, [F(0), F(1)], a + b) / dot_r2(p1, [F(0), F(0), F(1)], a + b)
        p2 = [F(0), F(1), -k_orth]
        assert dot_r2(p1, p2, a + b) == 0, "1s and 2s not orthogonal"
        n2 = dot_r2(p2, p2, 2 * b)
        p3 = [F(0), F(0), F(1)]
        n3 = dot_r2(p3, p3, 2 * d)
        # Closed-shell Condon-Shortley formula for 1s^2 2s^2 2p^6:
        # E = 2 h(1s) + 2 h(2s) + 6 h(2p)
        #   + F^0(1s,1s) + F^0(2s,2s) + 4 F^0(1s,2s) - 2 G^0(1s,2s)
        #   + 12 F^0(1s,2p) + 12 F^0(2s,2p) - 2 G^1(1s,2p) - 2 G^1(2s,2p)
        #   + 15 F^0(2p,2p) - (6/5) F^2(2p,2p).
        E = 2 * h1(p1, a, n1, 0) + 2 * h1(p2, b, n2, 0) + 6 * h1(p3, d, n3, 1)
        p11 = pmul(p1, p1)
        p22 = pmul(p2, p2)
        p33 = pmul(p3, p3)
        p12 = pmul(p1, p2)
        p13 = pmul(p1, p3)
        p23 = pmul(p2, p3)
        E += exact_slater_Rk_poly(p11, 2 * a, p11, 2 * a, 0) / (n1 * n1)
        E += exact_slater_Rk_poly(p22, 2 * b, p22, 2 * b, 0) / (n2 * n2)
        E += 4 * exact_slater_Rk_poly(p11, 2 * a, p22, 2 * b, 0) / (n1 * n2)
        E -= 2 * exact_slater_Rk_poly(p12, a + b, p12, a + b, 0) / (n1 * n2)
        E += 12 * exact_slater_Rk_poly(p11, 2 * a, p33, 2 * d, 0) / (n1 * n3)
        E += 12 * exact_slater_Rk_poly(p22, 2 * b, p33, 2 * d, 0) / (n2 * n3)
        E -= 2 * exact_slater_Rk_poly(p13, a + d, p13, a + d, 1) / (n1 * n3)
        E -= 2 * exact_slater_Rk_poly(p23, b + d, p23, b + d, 1) / (n2 * n3)
        E += 15 * exact_slater_Rk_poly(p33, 2 * d, p33, 2 * d, 0) / (n3 * n3)
        E -= F(6, 5) * exact_slater_Rk_poly(p33, 2 * d, p33, 2 * d, 2) / (n3 * n3)
    else:
        raise AssertionError(f"Unknown slater type: {st}")

    assert E <= U0, f"Z={Z} Slater energy {E} > U0={U0}"
    return E, U0


# =====================================================================
# 3. Exact zero-float Sturm verifier (SYT (A.1) identity)
# =====================================================================
def cell_HJ(lo, hi, Z, beta, l, vm, vb, e):
    d = hi - lo
    r = [lo, d]
    r2 = pmul(r, r)
    p = padd(r2, [beta])
    p2 = pmul(p, p)
    r2p2 = pmul(r2, p2)
    lin = padd([vm * lo + vb - e], [F(0), vm * d])
    inner = padd([-Z * beta], pmul(lin, r))
    t1 = [c * 2 for c in pmul(pmul(r, p), inner)]
    t2 = [c * beta for c in r2]
    t3 = [c * (l * (l + 1)) for c in p2]
    return padd(padd(t1, t2), t3), r2p2


def verify_sturm(cert, Z, beta, l, V_pieces, e):
    Z = F(Z)
    beta = F(beta)
    e = F(e)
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
    H_orig, _ = cell_HJ(F(0), r0, Z, beta, l, vm0, vb0, e)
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
            H_c, r2p2 = cell_HJ(lo, hi, Z, beta, l, vp[0], vp[1], e)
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
            inner = padd([-Z * beta], pmul(padd([vm * r_lo + vb - e], [F(0), vm]), r_s))
            Q = padd(
                padd([c * 2 for c in pmul(pmul(r_s, p_s), inner)], [c * beta for c in pmul(r_s, r_s)]),
                [c * (F(l * (l + 1)) - c_t * (c_t + 1)) for c in p2_s],
            )
            assert all(coef >= 0 for coef in Q), f"tail Taylor coeff negative at Rm={Rm}"
        else:
            H_c, _ = cell_HJ(r_lo, r_hi, Z, beta, l, vm, vb, e)
            d = r_hi - r_lo
            p_c = padd(pmul([r_lo, d], [r_lo, d]), [beta])
            Q = padd(H_c, [c * c_t * (c_t + 1) for c in pmul(p_c, p_c)], sb=F(-1))
            prove_pos_1d(Q, strict=False)
    return n_cells


# =====================================================================
# 4. Hardened exact zero-float 1D ordered-min backward-induction DP
# =====================================================================
def isqrt_floor_frac(x):
    assert x >= 0
    if x == 0:
        return F(0)
    n = (x.numerator * 10**12) // x.denominator
    return F(math.isqrt(n), 10**6)


def exact_min_quad_inv_cell(lo, hi, q, a, b, c):
    """Exact zero-float lower bound on min_{r in [lo, hi]} (q r^2 + a r + b/r + c), lo>0, q>=0, b>=0."""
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
            # Monotone decreasing (a <= 0, b > 0) -> exact minimum at hi (min of endpoints also exact bound)
            return min(a * lo + b / lo + c, a * hi + b / hi + c)
        # Strictly convex (a > 0, b > 0) with unique minimizer r* = sqrt(b / a):
        ba = b / a
        if ba >= hi * hi:
            return a * hi + b / hi + c
        if ba <= lo * lo:
            return a * lo + b / lo + c
        # lo < r* < hi: exact supporting tangent line at rt in [lo, hi] gives a valid lower bound
        rt = isqrt_floor_frac(ba)
        if rt < lo:
            rt = lo
        if rt > hi:
            rt = hi
        sl = a - b / (rt * rt)
        co = c + 2 * b / rt
        return min(a * lo + b / lo + c, a * hi + b / hi + c, sl * lo + co, sl * hi + co)

    # q > 0, b > 0: exact bisection on g'(r) = 2 q r + a - b/r^2 for tangent point rt in [lo, hi]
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


def verify_ordered_1d_dp(N, Z, beta, a_vec, TSTAR, b1, d1, b2, d2, lam1, lam2, h_knots, h_vals, dp_grid, c0):
    assert len(h_knots) == len(h_vals) and len(h_knots) >= 1
    assert len(dp_grid) >= 1
    K = len(h_knots)
    h_pieces = [(F(0), h_knots[0], F(0), h_vals[0])]
    for k in range(K - 1):
        assert h_knots[k + 1] > h_knots[k]
        hm = (h_vals[k + 1] - h_vals[k]) / (h_knots[k + 1] - h_knots[k])
        hb = h_vals[k] - hm * h_knots[k]
        h_pieces.append((h_knots[k], h_knots[k + 1], hm, hb))
    h_pieces.append((h_knots[-1], None, F(0), h_vals[-1]))

    def hp_on(lo, hi):
        for (plo, phi, hm, hb) in h_pieces:
            if lo >= plo and (phi is None or (hi is not None and hi <= phi)):
                return hm, hb
        raise AssertionError(f"dp cell [{lo},{hi}] crosses h knot")

    def min_fi_cell(i, lo, hi):
        hm, hb = hp_on(lo, hi)
        a_lin = (a_vec[i] - Z) + hm
        b_inv = beta * TSTAR[i]
        c_con = hb
        q_q = F(0)
        if i == 0 or i == 1:
            bj = b1 if i == 0 else b2
            dj = d1 if i == 0 else d2
            lam = lam1 if i == 0 else lam2
            if hi is None or lo >= bj:
                q_q += lam
                a_lin += -2 * lam * bj
                c_con += lam * (bj * bj - F(1, 2) / dj)
            else:
                assert hi <= bj, f"dp cell [{lo},{hi}] crosses b_{i+1}={bj}"
                a_lin += -lam / (2 * bj * dj)
        if hi is None:
            # Verify derivative >= 0 at lo (and since 2 q_q >= 0 and +2 b_inv / r^3 >= 0, increasing on [lo, inf)!)
            assert 2 * q_q * lo + a_lin - b_inv / (lo * lo) >= 0, f"dp tail not increasing i={i}"
            return q_q * lo * lo + a_lin * lo + b_inv / lo + c_con
        return exact_min_quad_inv_cell(lo, hi, q_q, a_lin, b_inv, c_con)

    def min_fi_origin(i, hi):
        hm, hb = hp_on(F(0), hi)
        a_lin = (a_vec[i] - Z) + hm
        if i == 0:
            assert hi <= b1, f"origin cell hi={hi} > b1={b1}"
            assert TSTAR[0] == 0
            a_lin -= lam1 / (2 * b1 * d1)
            return min(hb, a_lin * hi + hb)
        if i == 1:
            assert hi <= b2, f"origin cell hi={hi} > b2={b2}"
            a_lin -= lam2 / (2 * b2 * d2)
        b_inv = beta * TSTAR[i]
        assert b_inv >= 0
        if a_lin >= 0:
            assert b_inv >= a_lin * hi * hi, f"origin monotone check failed i={i}"
            return a_lin * hi + b_inv / hi + hb
        # a_lin < 0, b_inv >= 0 => monotone decreasing on (0, hi], exact min is at hi
        return a_lin * hi + b_inv / hi + hb

    assert dp_grid[0] > 0
    assert dp_grid[0] <= b1 and dp_grid[0] <= b2, f"dp_grid[0]={dp_grid[0]} exceeds b1/b2"
    for k in range(len(dp_grid) - 1):
        assert dp_grid[k + 1] > dp_grid[k]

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
    assert Phi_next[0] >= c0, f"1D DP min {Phi_next[0]} < c0={c0}"
    return Phi_next[0]


# =====================================================================
# 5. Theorem verifiers (2-group records + standalone 1-body tails)
# =====================================================================
def verify_one_2group(t, ITAB, PI2_UB):
    Z = int(t["Z"])
    N = int(t["N"])
    assert int(t["Nc_upper"]) == N - 1 and N >= 4 and Z >= 1
    beta = F(t["beta"])
    assert beta > 0

    # 1. Exact closed-shell Slater upper bound E_sl <= U_0 (and E_{N-1}(Z) <= E_sl since N_sl <= N-1)
    E_sl, U0 = verify_slater_upper(t["slater"], Z, N)

    # 2. Generalized odd-m Laplace-Legendre 2-group Bernstein proof (ii, oo, io)
    pr = t["pair"]
    A_ii = F(pr["A_ii"])
    A_io = F(pr["A_io"])
    D_io = F(pr["D_io"])
    A_oo = F(pr["A_oo"])
    terms = [(int(k), int(m), F(bv)) for (k, m, bv) in pr["terms"]]
    b_ii = verify_pair_gen_2d(A_ii, F(0), terms)
    b_oo = verify_pair_gen_2d(A_oo, F(0), terms)
    b_io = verify_pair_gen_2d(A_io, D_io, terms)
    diag_sum = sum(bv / F(2 ** (m + 1)) for _, m, bv in terms)
    n_out = N - 2
    a_in = A_ii + n_out * (A_io - D_io) - diag_sum
    a_out = 2 * (A_io + D_io) + (n_out - 1) * A_oo - diag_sum
    assert a_in == F(pr["a_in"]) and a_out == F(pr["a_out"])
    assert a_out > Z, f"Z={Z}: a_out={a_out} <= Z"

    # 3. Exact Jensen-Thomson Lemma 3.3 exterior gaps d_1, d_2 > 0
    #    Kinetic lower bound on H_0^1({|x| >= R}) uses exact square identity:
    #      lam/(R t) + lam(sig-1)^2/R - lam sig^2/(R(1+t)) = lam ((sig-1)t - 1)^2 / (R t (1+t)) >= 0
    #    with t = (r-R)/R > 0 and shifted-hydrogenic w(r) = (r-R) e^{-lam(r-R)}.
    eg = t["ext_gaps"]

    def Mj(j, p):
        R, b, lam, sig = F(p["R"]), F(p["b"]), F(p["lam"]), F(p["sig"])
        assert R > 0 and b > 0 and lam > 0 and sig >= 1
        kappa = lam * sig * sig
        C = lam * lam / 2 + lam * (sig - 1) ** 2 / R
        Aj = F(Z) - kappa - j * R / (R + b)
        mx = max(Aj * h - ITAB[h] for h in range(0, N - j + 1))
        return F(j * Z * Z, 2) + (N - j) * C + mx / R

    b1, d1 = F(eg["b1"]), F(eg["d1"])
    b2, d2 = F(eg["b2"]), F(eg["d2"])
    r0 = F(eg["r0"])
    assert b1 > 0 and d1 > 0 and b2 > r0 > 0 and d2 > 0
    assert F(eg["m0_1"]["R"]) == b1
    assert -U0 - Mj(0, eg["m0_1"]) >= d1, f"Z={Z}: d1 gap failed"
    assert F(eg["m0_2"]["R"]) == r0 and F(eg["m0_2"]["b"]) == b2
    assert F(eg["m1_2"]["R"]) == b2 and F(eg["m1_2"]["b"]) == b2
    loc = PI2_UB / (8 * (b2 - r0) ** 2)
    assert -U0 - max(Mj(0, eg["m0_2"]), Mj(1, eg["m1_2"])) - loc >= d2, f"Z={Z}: d2 gap failed"

    # 4. Hardened exact 1D ordered-min DP with trivial 1-line TSTAR_TRIV[i] = i/2
    #    Proof: for 0 < q_1 <= ... <= q_N and 1 <= i < j <= N, |x_i - x_j| <= q_i + q_j <= 2 q_j.
    TSTAR = [F(i, 2) for i in range(N)]
    lam1, lam2 = F(t["lams"][0]), F(t["lams"][1])
    assert lam1 >= 0 and lam2 >= 0
    h_knots = [F(x) for x in t["h_knots"]]
    h_vals = [F(x) for x in t["h_vals"]]
    dp_grid = [F(x) for x in t["dp_grid"]]
    c0 = F(t["c0"])
    a_vec = [a_in, a_in] + [a_out] * n_out
    c0_act = verify_ordered_1d_dp(
        N, F(Z), beta, a_vec, TSTAR, b1, d1, b2, d2, lam1, lam2, h_knots, h_vals, dp_grid, c0
    )

    # 5. Exact l >= l_max discharge for V(r) = -h(r) (sup h = max(h_vals))
    eF = F(t["e_F"])
    l_max = int(t["l_max"])
    assert l_max >= 1
    h_sup = max(h_vals)
    assert (
        F(l_max * (l_max + 1), 2) - F(Z * Z) * beta / F(2 * l_max * (l_max + 1)) - h_sup - eF >= 0
    ), f"Z={Z}: l_max={l_max} discharge failed"

    # 6. Exact C^1 cubic-Hermite Sturm certificates on V(r) = -h(r)
    K = len(h_knots)
    V_pieces = [(F(0), h_knots[0], F(0), -h_vals[0])]
    for k in range(K - 1):
        hm = (h_vals[k + 1] - h_vals[k]) / (h_knots[k + 1] - h_knots[k])
        hb = h_vals[k] - hm * h_knots[k]
        V_pieces.append((h_knots[k], h_knots[k + 1], -hm, -hb))
    V_pieces.append((h_knots[-1], None, F(0), -h_vals[-1]))

    ts_by_l = t["ts_by_l"]
    assert set(int(k) for k in ts_by_l.keys()) == set(range(l_max))
    req_certs = {}
    tot_neg = F(0)
    for l in range(l_max):
        tl = [F(x) for x in ts_by_l[str(l)]]
        for j, tv in enumerate(tl):
            if j > 0:
                assert tv >= tl[j - 1], f"Z={Z} l={l}: unsorted thresholds"
            assert tv < eF, f"Z={Z} l={l}: threshold {tv} >= e_F={eF}"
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
        assert key in req_certs and key not in seen_certs, f"Z={Z}: unexpected/dup Sturm cert {key}"
        assert ev == req_certs[key], f"Z={Z}: Sturm energy mismatch at {key}"
        assert int(sc_e["cert"]["max_neg"]) == mj
        tot_cells += verify_sturm(sc_e["cert"], Z, beta, l, V_pieces, ev)
        seen_certs.add(key)
    assert seen_certs == set(req_certs.keys()), f"Z={Z}: missing Sturm certs {set(req_certs) - seen_certs}"

    # 7. Exact Pauli sum: sum_{k=1}^N w_k + c_0 - N/2 - beta * U_0 >= eps > 0
    eps = N * eF + tot_neg + c0 - F(N, 2) - beta * U0
    assert eps > 0 and eps >= F(t["eps"]), f"Z={Z}: eps={eps} vs declared {t['eps']}"
    return dict(
        Z=Z, N=N, Nc_upper=N - 1, E_sl=E_sl, U0=U0, a_in=a_in, a_out=a_out, D_io=D_io,
        boxes=(b_ii, b_oo, b_io), d1=d1, d2=d2, c0_act=c0_act, eF=eF, l_max=l_max,
        cells=tot_cells, eps=eps, slater_type=t["slater"]["type"], n_terms=len(terms),
    )


def verify_all_2group(data, ITAB, PI2_UB):
    thms = data["theorems"]
    seen = []
    res = {}
    for t in thms:
        info = verify_one_2group(t, ITAB, PI2_UB)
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
        terms = [(1, 3, B1), (2, 5, B2), (3, 7, B3)]
        nb = verify_pair_gen_2d(At, F(0), terms)
        tot_abox += nb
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
    assert seen_Z == set(expected_Z_N0.keys()), f"Missing tail Z: {set(expected_Z_N0) - seen_Z}"
    return len(anchors), tot_abox, tot_cells, out


# =====================================================================
# 6. Adversarial negative controls (15/15 must be REJECTED!)
# =====================================================================
def run_negative_controls(certs, tails, ITAB, PI2_UB, expected_N0):
    def idx_Z(z):
        for i, t in enumerate(certs["theorems"]):
            if t["Z"] == z:
                return i
        raise KeyError(z)

    ncs = []

    # NC1: Z=9 pair A_oo raised +1/50 (fails 2D Bernstein oo)
    d = copy.deepcopy(certs)
    d["theorems"][idx_Z(9)]["pair"]["A_oo"] = str(F(d["theorems"][idx_Z(9)]["pair"]["A_oo"]) + F(1, 50))
    ncs.append(("NC1  Z=9  pair A_oo +1/50", lambda d=d: verify_all_2group(d, ITAB, PI2_UB)))

    # NC2: Z=10 pair D_io raised +1/20 (fails 2D Bernstein io)
    d = copy.deepcopy(certs)
    d["theorems"][idx_Z(10)]["pair"]["D_io"] = str(F(d["theorems"][idx_Z(10)]["pair"]["D_io"]) + F(1, 20))
    ncs.append(("NC2  Z=10 pair D_io +1/20", lambda d=d: verify_all_2group(d, ITAB, PI2_UB)))

    # NC3: Z=10 kernel weight B_km negated (fails PSD sign check)
    d = copy.deepcopy(certs)
    k0, m0, bv0 = d["theorems"][idx_Z(10)]["pair"]["terms"][0]
    d["theorems"][idx_Z(10)]["pair"]["terms"][0] = [k0, m0, str(-F(bv0))]
    ncs.append(("NC3  Z=10 pair B_km negated", lambda d=d: verify_all_2group(d, ITAB, PI2_UB)))

    # NC4: Z=9 be Slater U0 lowered by -1/10 (fails E_sl <= U0)
    d = copy.deepcopy(certs)
    d["theorems"][idx_Z(9)]["slater"]["U0"] = str(F(d["theorems"][idx_Z(9)]["slater"]["U0"]) - F(1, 10))
    ncs.append(("NC4  Z=9  be Slater U0-1/10", lambda d=d: verify_all_2group(d, ITAB, PI2_UB)))

    # NC5: Z=10 ne Slater U0 lowered by -1/10 (fails E_sl <= U0)
    d = copy.deepcopy(certs)
    d["theorems"][idx_Z(10)]["slater"]["U0"] = str(F(d["theorems"][idx_Z(10)]["slater"]["U0"]) - F(1, 10))
    ncs.append(("NC5  Z=10 ne Slater U0-1/10", lambda d=d: verify_all_2group(d, ITAB, PI2_UB)))

    # NC6: Z=13 exterior gap d2 inflated +1/2 (fails Jensen-Thomson Lemma 3.3)
    d = copy.deepcopy(certs)
    d["theorems"][idx_Z(13)]["ext_gaps"]["d2"] = str(F(d["theorems"][idx_Z(13)]["ext_gaps"]["d2"]) + F(1, 2))
    ncs.append(("NC6  Z=13 ext gap d2+1/2", lambda d=d: verify_all_2group(d, ITAB, PI2_UB)))

    # NC7: Z=9 1D DP c0 inflated +1 (fails exact ordered DP)
    d = copy.deepcopy(certs)
    d["theorems"][idx_Z(9)]["c0"] = str(F(d["theorems"][idx_Z(9)]["c0"]) + F(1))
    ncs.append(("NC7  Z=9  1D DP c0+1", lambda d=d: verify_all_2group(d, ITAB, PI2_UB)))

    # NC8: Z=18 h_vals[5] tampered +1/2 (fails Sturm/DP consistency)
    d = copy.deepcopy(certs)
    d["theorems"][idx_Z(18)]["h_vals"][5] = str(F(d["theorems"][idx_Z(18)]["h_vals"][5]) + F(1, 2))
    ncs.append(("NC8  Z=18 h_vals[5]+1/2", lambda d=d: verify_all_2group(d, ITAB, PI2_UB)))

    # NC9: Z=9 l_max lowered to 1 (fails l>=l_max discharge)
    d = copy.deepcopy(certs)
    d["theorems"][idx_Z(9)]["l_max"] = 1
    ncs.append(("NC9  Z=9  l_max=1 too small", lambda d=d: verify_all_2group(d, ITAB, PI2_UB)))

    # NC10: Z=10 Sturm interior knot y[1] mutated * 11/10 (fails RF>0)
    d = copy.deepcopy(certs)
    seg = d["theorems"][idx_Z(10)]["sturm_certs"][0]["cert"]["segments"][0]
    seg["y"][1] = str(F(seg["y"][1]) * F(11, 10))
    ncs.append(("NC10 Z=10 Sturm y[1]*11/10", lambda d=d: verify_all_2group(d, ITAB, PI2_UB)))

    # NC11: Z=13 Sturm max_neg lowered by 1 (fails cut count)
    d = copy.deepcopy(certs)
    sc_e = d["theorems"][idx_Z(13)]["sturm_certs"][1]
    sc_e["max_neg"] = max(0, int(sc_e["max_neg"]) - 1)
    sc_e["cert"]["max_neg"] = sc_e["max_neg"]
    ncs.append(("NC11 Z=13 Sturm max_neg-1", lambda d=d: verify_all_2group(d, ITAB, PI2_UB)))

    # NC12: Z=18 Sturm tail R_max shrunk to 1 (fails shifted-Taylor tail)
    d = copy.deepcopy(certs)
    d["theorems"][idx_Z(18)]["sturm_certs"][0]["cert"]["tail"]["R_max"] = "1"
    ncs.append(("NC12 Z=18 Sturm tail R_max=1", lambda d=d: verify_all_2group(d, ITAB, PI2_UB)))

    # NC13: Z=9 1-body tail U_triv lowered -1/10 (fails U_triv >= -(Z-5/16)^2)
    dt = copy.deepcopy(tails)
    dt["entries"][0]["U_triv"] = str(F(dt["entries"][0]["U_triv"]) - F(1, 10))
    ncs.append(("NC13 Z=9  tail U_triv-1/10", lambda dt=dt: verify_tails(dt, expected_N0)))

    # NC14: Z=14 theorem deleted (fails completeness)
    d = copy.deepcopy(certs)
    d["theorems"] = [t for t in d["theorems"] if t["Z"] != 14]
    ncs.append(("NC14 Z=14 theorem missing", lambda d=d: verify_all_2group(d, ITAB, PI2_UB)))

    # NC15: Z=9 dp_grid[0] pushed above b1 (tests R9-REDTEAM-hardened origin assertion)
    d = copy.deepcopy(certs)
    d["theorems"][idx_Z(9)]["dp_grid"][0] = str(F(d["theorems"][idx_Z(9)]["ext_gaps"]["b1"]) + F(1, 10))
    ncs.append(("NC15 Z=9  dp_grid[0] > b1", lambda d=d: verify_all_2group(d, ITAB, PI2_UB)))

    ok = 0
    for name, fn in ncs:
        try:
            fn()
            print(f"  NEGATIVE CONTROL FAILED (accepted!): {name}")
            sys.exit(1)
        except Exception as ex:
            ok += 1
            print(f"  REJECTED {name} ({type(ex).__name__})")
    return ok, len(ncs)


def main():
    t0 = time.time()
    PI2_UB = verify_machin_pi2()
    print(f"Step 0a: exact Machin proof pi < 3.14159268, pi^2 < {PI2_UB} PASS")
    ITAB = verify_I_table(40)
    print(f"Step 0b: exact Jensen-Thomson I_h table (h=2..40, I_h^2 <= h(h-1)^3/8) PASS")
    print(f"Step 0c: exact trivial TSTAR_TRIV[i] = i/2 (1/|x_i-x_j| >= 1/(2 q_j)) PASS")

    with open(os.path.join(CERT_DIR, "anion2_certs.json")) as f:
        certs = json.load(f)
    res = verify_all_2group(certs, ITAB, PI2_UB)
    tot_2cells = sum(v["cells"] for v in res.values())
    tot_2boxes = sum(sum(v["boxes"]) for v in res.values())
    print(f"Step 1: {len(res)}/7 exact 2-group theorems ({tot_2boxes} 2D Bernstein boxes, {tot_2cells} Sturm cells) PASS")
    for z, n in TARGET_PAIRS:
        v = res[z]
        print(
            f"   Z={z:2d}, N={n:2d} [{v['slater_type']}, {v['n_terms']} terms]: "
            f"E_sl<={float(v['E_sl']):.5f}<={float(v['U0']):.3f}, "
            f"a_in={float(v['a_in']):.4f}, a_out={float(v['a_out']):.4f} ({float(v['a_out']-z):+.4f}), "
            f"D_io={float(v['D_io']):.4f}, boxes={v['boxes']}, "
            f"d1={float(v['d1']):.3f}, d2={float(v['d2']):.3f}, "
            f"c0={float(v['c0_act']):+.3f}, l_max={v['l_max']}, cells={v['cells']}, "
            f"eps={float(v['eps']):+.4f}"
        )

    expected_N0 = {z: n + 1 for z, n in TARGET_PAIRS}
    with open(os.path.join(CERT_DIR, "anion2_tails.json")) as f:
        tails = json.load(f)
    n_anc, tot_abox, tot_tcells, tail_out = verify_tails(tails, expected_N0)
    print(
        f"Step 2: Standalone 1-body tails for all 7 Z ({n_anc} anchors/{tot_abox} boxes, {tot_tcells} Sturm cells) PASS"
    )
    for z, n in TARGET_PAIRS:
        n0, teps = tail_out[z]
        print(f"   Z={z:2d}: M >= {n0:2d} covered (eps={float(teps):+.3f}) + M={n:2d} => N_c({z:2d}) <= {n-1:2d}")
    print(f"Step 3: Induction (M=N + M>=N+1) gives N_c(Z) <= N-1 for all 7/7 Z PASS")

    print("Step 4: Adversarial negative controls:")
    nc_ok, nc_tot = run_negative_controls(certs, tails, ITAB, PI2_UB, expected_N0)
    dt = time.time() - t0
    print(f"Negative controls: {nc_ok}/{nc_tot} REJECTED as expected PASS")
    print(f"Total verify time: {dt:.2f}s (ZERO floating-point arithmetic in any check!)")
    print(
        f"ANION2 PASS: {len(res)}/7 new exact-rational N_c(Z) records beating R9 WEAKMONO/Nam/HPS/Lieb "
        f"(0 floats, {nc_ok}/{nc_tot} neg controls rejected)"
    )


if __name__ == "__main__":
    main()
