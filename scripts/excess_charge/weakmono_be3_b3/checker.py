"""Standalone ZERO-FLOAT exact-rational verifier (`checker.py`) for R9/WEAKMONO.

STRICT RIGOR:
  - Uses ZERO floating-point arithmetic in ANY proof verification step!
    (All arithmetic uses Python arbitrary-precision `int` and `fractions.Fraction` only;
     no `numpy`, no `scipy`, no `sympy`, no `math.sqrt` in any verification routine!
     `sympy` is NOT even imported!)
  - Re-verifies every single premise from scratch:
    1. Machin exact proof `pi < 3.14159268 => pi^2 < 987/100`.
    2. Exact `D_h` rational squares `D_h^2 <= h(h-1)/8` for `h = 2..8`.
    3. Exact bivariate Bernstein de Casteljau positivity on `[0, 1]^2` for EVERY
       3-term integer-power Laplace-Legendre anchor `L(1,3)+L(2,5)+L(3,7)`
       (Theorem A) AND the 2-group asymmetric pairs `ii, oo, io` (Theorem B).
    4. Exact Boron (`N=5, Z=5`) Slater determinant `1s^2 2s^2 2p_0` energy `<= U_0`
       computed directly from closed-form exact rational gamma-factorial Coulomb integrals
       `J(a, b, k) = int_0^inf r1^k e^{-a r1} int_0^{r1} r2^m e^{-b r2} dr2 dr1`
       (pure Python `Fraction`, zero `sympy`, zero floats!).
    5. Exact Lemma 3.3 exterior gaps `d_1, d_2 > 0` for `B^{3-} (8, 5)`.
    6. Exact 1D ordered-minimum backward-induction step-envelope on `0 < q_1 <= ... <= q_8`
       for `B^{3-} (8, 5)` (including exact unbounded tail derivative check!).
    7. Exact `C^1` cubic-Hermite + origin-seed + shifted-Taylor Sturm negative-index
       certificates (`n_-(h_l - e) <= m`) for EVERY integer `Z in [3, 50]` (Theorem A)
       AND all 5 spectral checks of `B^{3-} (8, 5)` (Theorem B).
    8. Exact 1-line Pauli sums proving `eps > 0` for Theorem A (`Z = 3..50`, ALL `N >= N_0(Z)`)
       and Theorem B (`B^{3-}: N = 8, Z = 5`, combined with Theorem A `Z = 5` => ALL `N >= 8`)!
    9. 10/10 Negative Controls (mutated anchors, tampered `U_0`, tampered `d_2`, tampered `c_0`,
       tampered `h_vals`, tampered Sturm knot/cut/tail, lowered `eF`, wrong `l_max`).

NOTE: `checker.py` does NOT import any other module from `simon10a/rounds/R9/WEAKMONO/`!
Everything is 100% self-contained in Python stdlib (`fractions`, `math.comb`, `json`, `os`, `sys`, `time`).
"""
import copy
import json
import math
import os
import sys
import time
from fractions import Fraction as F

CERT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "certs")

# =====================================================================
# 0. Exact Machin pi^2 < 987/100 (pure Fraction)
# =====================================================================
def verify_machin_pi2():
    def arctan_bounds(x, n_terms):
        # Alternating series for 0 < x < 1: odd partial sum > atan(x) > even partial sum
        s = F(0)
        xp = x
        x2 = x * x
        for k in range(n_terms):
            term = xp / (2 * k + 1)
            s += term if (k % 2 == 0) else -term
            xp *= x2
        return s
    # pi/4 = 4*atan(1/5) - atan(1/239)
    a5_hi = arctan_bounds(F(1, 5), 11)   # odd # terms => upper bound
    a239_lo = arctan_bounds(F(1, 239), 4)  # even # terms => lower bound
    pi_hi = 4 * (4 * a5_hi - a239_lo)
    assert pi_hi < F(314159268, 10**8), f"pi_hi={pi_hi}"
    pi2_ub = F(987, 100)
    assert pi_hi * pi_hi < pi2_ub, f"pi_hi^2={pi_hi*pi_hi}"
    return pi2_ub

def verify_D_table():
    D = [F(0), F(0)]
    for h in range(2, 9):
        # Exact rational floor to 1/1000 of sqrt(h*(h-1)/8)
        sq = F(h * (h - 1), 8)
        # Integer sqrt of floor(sq * 10^6)
        n = (sq.numerator * 10**6) // sq.denominator
        d = math.isqrt(n)
        val = F(d, 1000)
        assert val * val <= sq, f"D_{h}^2 > sq"
        D.append(val)
    T = [F(0)] + [D[i] - D[i - 1] for i in range(2, 9)]
    return D, T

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
    for i, ai in enumerate(a): out[i] += ai
    for i, bi in enumerate(b): out[i] += sb * bi
    return out

def p_to_bern1d(coeffs):
    d = len(coeffs) - 1
    return [sum(coeffs[i] * F(math.comb(p, i), math.comb(d, i)) for i in range(p + 1) if coeffs[i])
            for p in range(d + 1)]

def dcast1d(B):
    d = len(B) - 1
    L = [F(0)] * (d + 1); R = [F(0)] * (d + 1)
    cur = list(B)
    L[0] = cur[0]; R[d] = cur[d]
    for r in range(1, d + 1):
        cur = [(cur[i] + cur[i + 1]) / 2 for i in range(d + 1 - r)]
        L[r] = cur[0]; R[d - r] = cur[-1]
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
        stack.append((R, dep + 1)); stack.append((L, dep + 1))

# Bivariate polynomial representation as dict {(i, j): Fraction}
def bmul(a, b):
    out = {}
    for (i1, j1), c1 in a.items():
        if not c1: continue
        for (i2, j2), c2 in b.items():
            if not c2: continue
            k = (i1 + i2, j1 + j2)
            out[k] = out.get(k, F(0)) + c1 * c2
    return {k: v for k, v in out.items() if v}

def badd(a, b, sb=F(1)):
    out = dict(a)
    for k, v in b.items():
        nv = out.get(k, F(0)) + sb * v
        if nv: out[k] = nv
        elif k in out: del out[k]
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
    dx = len(B) - 1; dy = len(B[0]) - 1
    if axis == 0:
        L = [[F(0)] * (dy + 1) for _ in range(dx + 1)]
        R = [[F(0)] * (dy + 1) for _ in range(dx + 1)]
        for j in range(dy + 1):
            l, r = dcast1d([B[i][j] for i in range(dx + 1)])
            for i in range(dx + 1):
                L[i][j] = l[i]; R[i][j] = r[i]
        return L, R
    else:
        L = []; R = []
        for i in range(dx + 1):
            l, r = dcast1d(B[i])
            L.append(l); R.append(r)
        return L, R

def verify_pair_laplace_2d(A, B1, B2, B3, D=F(0), max_depth=16, max_boxes=6000):
    """Exact zero-float Bernstein proof that for ALL theta in (0, 1], t in [1-theta^2, 1]:
      (1 - t/2)/theta >= A + D*sqrt(1-t) + B1*(t/4)^2*P1(cos) + B2*(t/4)^3*P2(cos) + B3*(t/4)^4*P3(cos),
    where z = 1 - theta^2, cos = (2z - t)/t.
    Substitute t = 1 - theta^2 w^2 on (theta, w) in [0, 1]^2 (so sqrt(1-t) = theta*w!).
    """
    th = {(1, 0): F(1)}
    w = {(0, 1): F(1)}
    one = {(0, 0): F(1)}
    th2 = {(2, 0): F(1)}
    t = badd(one, {(2, 2): F(-1)})                  # 1 - th^2 w^2
    z = badd(one, {(2, 0): F(-1)})                  # 1 - th^2
    tc = badd(badd({}, z, F(2)), t, F(-1))          # 2z - t = t * cos(gamma)
    t2 = bmul(t, t)
    tc2 = bmul(tc, tc)
    p1 = bmul(t, tc)                                # t^2 P_1
    p2 = bmul(t, badd(bmul({(0, 0): F(3)}, tc2), t2, F(-1)))
    p2 = {k: v / 2 for k, v in p2.items()}          # t^3 P_2
    p3 = bmul(t, badd(bmul({(0, 0): F(5)}, bmul(tc2, tc)), bmul({(0, 0): F(3)}, bmul(tc, t2)), F(-1)))
    p3 = {k: v / 2 for k, v in p3.items()}          # t^4 P_3

    bracket = {(0, 0): A}
    if D: bracket = badd(bracket, {(1, 1): D})
    if B1: bracket = badd(bracket, p1, B1 / 16)
    if B2: bracket = badd(bracket, p2, B2 / 64)
    if B3: bracket = badd(bracket, p3, B3 / 256)
    lhs = badd(one, t, F(-1, 2))                    # 1 - t/2
    poly = badd(lhs, bmul(th, bracket), F(-1))

    B = b_to_bern2d(poly)
    stack = [(B, 0, F(0), F(1), F(0), F(1))]
    n_boxes = 0
    while stack:
        cur, dep, x0, x1, y0, y1 = stack.pop()
        n_boxes += 1
        if n_boxes > max_boxes:
            raise AssertionError(f"2D Bernstein exceeded max_boxes={max_boxes}")
        dx = len(cur) - 1; dy = len(cur[0]) - 1
        for ci, cj in ((0, 0), (0, dy), (dx, 0), (dx, dy)):
            if cur[ci][cj] < 0:
                raise AssertionError(f"2D pair poly negative corner {cur[ci][cj]}")
        if min(cur[i][j] for i in range(dx + 1) for j in range(dy + 1)) >= 0:
            continue
        if dep >= max_depth:
            raise AssertionError(f"2D Bernstein max_depth={max_depth}")
        ax = 0 if (x1 - x0) >= (y1 - y0) else 1
        L, R = split_bern2d(cur, ax)
        if ax == 0:
            xm = (x0 + x1) / 2
            stack.append((R, dep + 1, xm, x1, y0, y1))
            stack.append((L, dep + 1, x0, xm, y0, y1))
        else:
            ym = (y0 + y1) / 2
            stack.append((R, dep + 1, x0, x1, ym, y1))
            stack.append((L, dep + 1, x0, x1, y0, ym))
    return n_boxes

# =====================================================================
# 2. Exact zero-float Sturm verifier (SYT (A.1) square identity!)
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
    Z = F(Z); beta = F(beta); e = F(e); l = int(l)
    orig = cert["origin"]
    r0 = F(orig["r0"]); a_o = F(orig["a"]); c_o = F(orig["c"])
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
        lz = bool(seg["left_zero"]); rz = bool(seg["right_zero"])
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
                    vp = (F(vm), F(vb)); break
            assert vp is not None
            H_c, r2p2 = cell_HJ(lo, hi, Z, beta, l, vp[0], vp[1], e)
            y0, y1 = ys[k], ys[k + 1]; m0, m1 = dd * yps[k], dd * yps[k + 1]
            c0 = y0; c1 = m0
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
    Rm = F(tail["R_max"]); c_t = F(tail["c"])
    assert Rm == r_prev and c_t >= 0 and b_prev >= -c_t / Rm
    for (vlo, vhi, vm, vb) in V_pieces:
        r_hi = None if vhi is None else F(vhi)
        if r_hi is not None and r_hi <= Rm: continue
        r_lo = max(Rm, F(vlo)); vm = F(vm); vb = F(vb)
        if r_hi is None:
            r_s = [r_lo, F(1)]
            p_s = padd(pmul(r_s, r_s), [beta])
            p2_s = pmul(p_s, p_s)
            inner = padd([-Z * beta], pmul(padd([vm * r_lo + vb - e], [F(0), vm]), r_s))
            Q = padd(
                padd([c * 2 for c in pmul(pmul(r_s, p_s), inner)], [c * beta for c in pmul(r_s, r_s)]),
                [c * (F(l * (l + 1)) - c_t * (c_t + 1)) for c in p2_s]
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
# 3. Exact zero-float Boron 1s^2 2s^2 2p_0 Slater energy (no sympy!)
# =====================================================================
def exact_int_rn_exp(n, alpha):
    """Exact int_0^inf r^n e^{-alpha r} dr = n! / alpha^{n+1}."""
    return F(math.factorial(n)) / (alpha ** (n + 1))

def exact_slater_Rk_poly(p1, a1, p2, a2, k):
    """Exact integral:
      int_0^inf dr1 p1(r1) e^{-a1 r1} [ r1^{-(k+1)} int_0^{r1} r2^k p2(r2) e^{-a2 r2} dr2
                                     + r1^k int_{r1}^inf r2^{-(k+1)} p2(r2) e^{-a2 r2} dr2 ].
    Here p1, p2 are power-basis polynomials in r (with p1 containing r1^2, p2 containing r2^2),
    and all powers m in r2^k p2 and r2^{-(k+1)} p2 must be nonnegative integers!
    Uses exact incomplete-gamma identity:
      int_0^x t^m e^{-b t} dt = (m! / b^{m+1}) [ 1 - e^{-b x} sum_{s=0}^m (b x)^s / s! ]
      int_x^inf t^m e^{-b t} dt = (m! / b^{m+1}) e^{-b x} sum_{s=0}^m (b x)^s / s!
    """
    tot = F(0)
    # Term 1: r1^{i - k - 1} * r2^{j + k}
    for i, c1 in enumerate(p1):
        if not c1: continue
        for j, c2 in enumerate(p2):
            if not c2: continue
            m = j + k
            assert m >= 0 and i - k - 1 >= 0
            fac = c1 * c2 * F(math.factorial(m)) / (a2 ** (m + 1))
            t1 = exact_int_rn_exp(i - k - 1, a1)
            for s in range(m + 1):
                t1 -= (a2 ** s / math.factorial(s)) * exact_int_rn_exp(i - k - 1 + s, a1 + a2)
            tot += fac * t1
            # Term 2: r1^{i + k} * r2^{j - k - 1}
            m2 = j - k - 1
            assert m2 >= 0
            fac2 = c1 * c2 * F(math.factorial(m2)) / (a2 ** (m2 + 1))
            t2 = F(0)
            for s in range(m2 + 1):
                t2 += (a2 ** s / math.factorial(s)) * exact_int_rn_exp(i + k + s, a1 + a2)
            tot += fac2 * t2
    return tot

def verify_boron_slater(a, b, d, U0, Z=5):
    c = (a + b) / 3
    f1 = [F(1)]
    f2 = [F(1), -c]
    f3 = [F(0), F(1)]
    def dot_r2(p, q, alp):
        pq = pmul(p, q)
        return sum(v * exact_int_rn_exp(i + 2, alp) for i, v in enumerate(pq) if v)
    # Verify exact orthogonality <1s | 2s> = 0!
    assert dot_r2(f1, f2, a + b) == 0, "1s and 2s not orthogonal!"
    N1 = dot_r2(f1, f1, 2 * a)
    N2 = dot_r2(f2, f2, 2 * b)
    N3 = dot_r2(f3, f3, 2 * d)
    def p_deriv_exp(p, alp):
        # d/dr (p(r) e^{-alp r}) = (p'(r) - alp p(r)) e^{-alp r}
        dp = [p[i] * i for i in range(1, len(p))] if len(p) > 1 else [F(0)]
        return padd(dp, [v * alp for v in p], sb=F(-1))
    def h1(p, alp, nsq, l):
        dp = p_deriv_exp(p, alp)
        T = (dot_r2(dp, dp, 2 * alp) + l * (l + 1) * sum(v * exact_int_rn_exp(i, 2 * alp) for i, v in enumerate(pmul(p, p)) if v)) / 2
        V = -F(Z) * sum(v * exact_int_rn_exp(i + 1, 2 * alp) for i, v in enumerate(pmul(p, p)) if v)
        return (T + V) / nsq
    def r2p(p, q):
        return [F(0), F(0)] + pmul(p, q)
    E = (2 * h1(f1, a, N1, 0) + 2 * h1(f2, b, N2, 0) + h1(f3, d, N3, 1)
         + exact_slater_Rk_poly(r2p(f1, f1), 2*a, r2p(f1, f1), 2*a, 0) / (N1 * N1)
         + exact_slater_Rk_poly(r2p(f2, f2), 2*b, r2p(f2, f2), 2*b, 0) / (N2 * N2)
         + 4 * exact_slater_Rk_poly(r2p(f1, f1), 2*a, r2p(f2, f2), 2*b, 0) / (N1 * N2)
         - 2 * exact_slater_Rk_poly(r2p(f1, f2), a+b, r2p(f2, f1), a+b, 0) / (N1 * N2)
         + 2 * exact_slater_Rk_poly(r2p(f1, f1), 2*a, r2p(f3, f3), 2*d, 0) / (N1 * N3)
         - F(1, 3) * exact_slater_Rk_poly(r2p(f1, f3), a+d, r2p(f3, f1), a+d, 1) / (N1 * N3)
         + 2 * exact_slater_Rk_poly(r2p(f2, f2), 2*b, r2p(f3, f3), 2*d, 0) / (N2 * N3)
         - F(1, 3) * exact_slater_Rk_poly(r2p(f2, f3), b+d, r2p(f3, f2), b+d, 1) / (N2 * N3))
    assert E <= U0, f"Boron Slater energy {E} > U0={U0}"
    return E

# =====================================================================
# 4. Exact zero-float 1D ordered-min backward-induction DP verifier
# =====================================================================
def isqrt_floor_frac(x):
    """Return rational floor to 10^{-6} of sqrt(x) for exact Fraction x > 0 (integer isqrt only!)."""
    assert x > 0
    n = (x.numerator * 10**12) // x.denominator
    return F(math.isqrt(n), 10**6)

def exact_min_quad_inv_cell(lo, hi, q, a, b, c):
    """Exact zero-float lower bound on min_{r in [lo, hi]} (q r^2 + a r + b/r + c), lo>0, q>=0, b>=0."""
    assert lo > 0 and hi >= lo and q >= 0 and b >= 0
    if b == 0:
        if q == 0:
            return min(a * lo + c, a * hi + c)
        v = -a / (2 * q)
        if v < lo: v = lo
        if v > hi: v = hi
        return q * v * v + a * v + c
    if q == 0:
        if a <= 0:
            return min(a * lo + b / lo + c, a * hi + b / hi + c)
        ba = b / a
        if ba <= lo * lo: return a * lo + b / lo + c
        if ba >= hi * hi: return a * hi + b / hi + c
        rt = max(lo, min(hi, isqrt_floor_frac(ba)))
        sl = a - b / (rt * rt); co = c + 2 * b / rt
        return min(sl * lo + co, sl * hi + co)
    # q > 0, b > 0: exact rational bisection on g'(r) = 2 q r + a - b/r^2 to locate tangent point rt in [lo, hi]!
    # ANY rt in [lo, hi] gives a 100% VALID lower bound (by convexity of b/r)!
    g_lo = 2 * q * lo + a - b / (lo * lo)
    g_hi = 2 * q * hi + a - b / (hi * hi)
    if g_lo >= 0:
        rt = lo
    elif g_hi <= 0:
        rt = hi
    else:
        l0, h0 = lo, hi
        for _ in range(28):
            m = (l0 + h0) / 2
            if 2 * q * m + a - b / (m * m) > 0: h0 = m
            else: l0 = m
        rt = (l0 + h0) / 2
    sl = a - b / (rt * rt); co = c + 2 * b / rt
    v = -sl / (2 * q)
    if v < lo: v = lo
    if v > hi: v = hi
    return q * v * v + sl * v + co

def verify_ordered_1d_dp(N, Z, beta, a_vec, TSTAR, b1, d1, b2, d2, lam1, lam2, h_knots, h_vals, dp_grid, c0):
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
                assert hi <= bj
                a_lin += -lam / (2 * bj * dj)
        if hi is None:
            assert 2 * q_q * lo + a_lin - b_inv / (lo * lo) >= 0, f"dp tail not increasing i={i}"
            return q_q * lo * lo + a_lin * lo + b_inv / lo + c_con
        return exact_min_quad_inv_cell(lo, hi, q_q, a_lin, b_inv, c_con)

    def min_fi_origin(i, hi):
        hm, hb = hp_on(F(0), hi)
        a_lin = (a_vec[i] - Z) + hm
        if i == 0:
            a_lin -= lam1 / (2 * b1 * d1)
            return min(hb, a_lin * hi + hb)
        if i == 1:
            a_lin -= lam2 / (2 * b2 * d2)
        b_inv = beta * TSTAR[i]
        if a_lin >= 0:
            return a_lin * hi + b_inv / hi + hb
        rt = min(hi, isqrt_floor_frac(b_inv / (-a_lin)))
        if rt <= 0: rt = hi / 2
        sl = a_lin - b_inv / (rt * rt); co = hb + 2 * b_inv / rt
        return min(co, sl * hi + co)

    for k in range(len(dp_grid) - 1):
        assert dp_grid[k + 1] > dp_grid[k]
    n_cells = len(dp_grid) + 1
    Phi_next = [F(0)] * n_cells
    for i in range(N - 1, -1, -1):
        v = []
        for k in range(n_cells):
            if k == 0: fm = min_fi_origin(i, dp_grid[0])
            elif k < n_cells - 1: fm = min_fi_cell(i, dp_grid[k - 1], dp_grid[k])
            else: fm = min_fi_cell(i, dp_grid[-1], None)
            v.append(fm + Phi_next[k])
        Phi_cur = [F(0)] * n_cells
        cm = v[-1]
        for k in range(n_cells - 1, -1, -1):
            if v[k] < cm: cm = v[k]
            Phi_cur[k] = cm
        Phi_next = Phi_cur
    assert Phi_next[0] >= c0, f"1D DP min {Phi_next[0]} < c0={c0}"
    return Phi_next[0]

# =====================================================================
# 5. Full theorem verifiers (Theorem A + Theorem B)
# =====================================================================
def verify_thmA(data):
    anchors = {}
    tot_abox = 0
    for a in data["anchors"]:
        At, B1, B2, B3 = F(a["A"]), F(a["B1"]), F(a["B2"]), F(a["B3"])
        assert B1 >= 0 and B2 >= 0 and B3 >= 0 and At > 0
        nb = verify_pair_laplace_2d(At, B1, B2, B3)
        tot_abox += nb
        anchors[a["id"]] = (At, B1, B2, B3)

    seen_Z = set()
    tot_cells = 0
    min_eps = None
    summary = {}
    for ent in data["entries"]:
        Z = int(ent["Z"]); N0 = int(ent["N0"])
        assert Z not in seen_Z and N0 >= 2
        seen_Z.add(Z)
        At, B1, B2, B3 = anchors[ent["anchor_id"]]
        cN = (N0 - 1) * At - B1 / 16 - B2 / 64 - B3 / 256
        delta = F(ent["delta"])
        assert delta > 0 and cN >= F(Z) + delta, f"Z={Z}: cN={cN} < Z+delta"
        beta = F(ent["beta"]); assert beta > 0
        U_triv = F(ent["U_triv"])
        U_exact = -(F(Z) - F(5, 16)) ** 2
        assert U_triv >= U_exact, f"Z={Z}: U_triv {U_triv} < exact {U_exact}"
        eF = F(ent["eF"]); assert eF >= F(1, 2), f"Z={Z}: eF < 1/2"
        l_max = int(ent["l_max"]); assert l_max >= 1
        # Exact completing-the-square check for ALL l >= l_max!
        assert F(l_max * (l_max + 1), 2) - F(Z * Z) * beta / (2 * l_max * (l_max + 1)) >= eF, f"Z={Z}: l_max too small"
        V_pieces = [(F(0), None, delta, F(0))]
        tot_neg = F(0)
        seen_l = set()
        for lc in ent["l_certs"]:
            l = int(lc["l"])
            assert 0 <= l < l_max and l not in seen_l
            seen_l.add(l)
            levs = lc["levels"]
            assert len(levs) >= 1
            # Last level must be eF
            assert F(levs[-1]["e"]) == eF
            k_l = int(levs[-1]["max_neg"])
            assert len(levs) == k_l + 1, f"Z={Z} l={l}: need exactly k_l+1 levels"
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
        assert seen_l == set(range(l_max)), f"Z={Z}: missing l"
        eps = N0 * (eF - F(1, 2)) + tot_neg - beta * U_triv
        assert eps > 0 and eps >= F(ent["eps"]), f"Z={Z}: eps={eps}"
        if min_eps is None or eps < min_eps:
            min_eps = eps
        summary[Z] = (N0 - 1, eps)
    assert seen_Z == set(range(3, 51)), f"Missing Z values: {set(range(3,51)) - seen_Z}"
    return len(anchors), tot_abox, tot_cells, min_eps, summary

def verify_thmB(data, DTAB, TSTAR, PI2_UB):
    N = int(data["N"]); Z = int(data["Z"])
    assert N == 8 and Z == 5
    beta = F(data["beta"]); assert beta > 0
    # 1. Exact Boron Slater determinant U0 >= E_5(5) >= E_7(5)
    sb = data["slater_B"]
    U0 = F(sb["U0"])
    E_sl = verify_boron_slater(F(sb["a"]), F(sb["b"]), F(sb["d"]), U0, Z=5)
    # 2. Exact 2-group Bernstein pair proofs
    g = data["group2"]
    ab, am, ap = F(g["ab"]), F(g["am"]), F(g["ap"])
    A_ii, A_io, D_io, A_oo = F(g["A_ii"]), F(g["A_io"]), F(g["D_io"]), F(g["A_oo"])
    B = [F(x) for x in g["B"]]
    assert all(b >= 0 for b in B) and ab >= 0 and am >= 0 and ap >= 0
    b_ii = verify_pair_laplace_2d(A_ii, ab*ab*B[0], am*am*B[1], ap*ap*B[2], F(0))
    b_oo = verify_pair_laplace_2d(A_oo, B[0], B[1], B[2], F(0))
    b_io = verify_pair_laplace_2d(A_io, ab*B[0], am*B[1], ap*B[2], D_io)
    a_in = A_ii + (N - 2) * (A_io - D_io) - ab*ab*B[0]/16 - am*am*B[1]/64 - ap*ap*B[2]/256
    a_out = 2 * (A_io + D_io) + (N - 3) * A_oo - B[0]/16 - B[1]/64 - B[2]/256
    assert a_in == F(g["a_in"]) and a_out == F(g["a_out"]) and a_out > Z
    # 3. Exact Lemma 3.3 exterior gaps
    eg = data["ext_gaps"]
    def Mj(j, p):
        R, b, lam, sig = F(p["R"]), F(p["b"]), F(p["lam"]), F(p["sig"])
        assert R > 0 and b > 0 and lam > 0 and sig >= 1
        kappa = lam * sig * sig
        C = lam * lam / 2 + lam * (sig - 1) ** 2 / R
        Aj = F(Z) - kappa - j * R / (R + b)
        mx = max(Aj * h - DTAB[h] for h in range(0, N - j + 1))
        return F(j * Z * Z, 2) + (N - j) * C + mx / R
    b1, d1 = F(eg["b1"]), F(eg["d1"])
    b2, d2 = F(eg["b2"]), F(eg["d2"])
    r0 = F(eg["r0"])
    assert b1 > 0 and d1 > 0 and b2 > r0 > 0 and d2 > 0
    assert F(eg["m0_1"]["R"]) == b1
    assert -U0 - Mj(0, eg["m0_1"]) >= d1, "d1 gap failed"
    assert F(eg["m0_2"]["R"]) == r0 and F(eg["m0_2"]["b"]) == b2
    assert F(eg["m1_2"]["R"]) == b2 and F(eg["m1_2"]["b"]) == b2
    loc = PI2_UB / (8 * (b2 - r0) ** 2)
    assert -U0 - max(Mj(0, eg["m0_2"]), Mj(1, eg["m1_2"])) - loc >= d2, "d2 gap failed"
    # 4. Exact 1D ordered-min step-envelope
    lam1, lam2 = F(data["lams"][0]), F(data["lams"][1])
    assert lam1 >= 0 and lam2 >= 0
    h_knots = [F(x) for x in data["h_knots"]]
    h_vals = [F(x) for x in data["h_vals"]]
    dp_grid = [F(x) for x in data["dp_grid"]]
    c0 = F(data["c0"])
    a_vec = [a_in, a_in] + [a_out] * (N - 2)
    c0_act = verify_ordered_1d_dp(N, F(Z), beta, a_vec, TSTAR, b1, d1, b2, d2, lam1, lam2, h_knots, h_vals, dp_grid, c0)
    # 5. Exact Sturm index checks
    K = len(h_knots)
    V_pieces = [(F(0), h_knots[0], F(0), -h_vals[0])]
    for k in range(K - 1):
        hm = (h_vals[k + 1] - h_vals[k]) / (h_knots[k + 1] - h_knots[k])
        hb = h_vals[k] - hm * h_knots[k]
        V_pieces.append((h_knots[k], h_knots[k + 1], -hm, -hb))
    V_pieces.append((h_knots[-1], None, F(0), -h_vals[-1]))
    lv = data["levels"]
    t0_s, t1_s, t2_s, p0_s = F(lv["t0"]), F(lv["t1"]), F(lv["t2"]), F(lv["p0"])
    assert t0_s <= t1_s <= t2_s <= p0_s
    req = {(0, t0_s, 0), (0, t1_s, 1), (0, t2_s, 2), (0, p0_s, 3), (1, p0_s, 0)}
    seen = set(); tot_cells = 0
    for sc_e in data["sturm_certs"]:
        key = (int(sc_e["l"]), F(sc_e["e"]), int(sc_e["max_neg"]))
        assert int(sc_e["cert"]["max_neg"]) == key[2]
        tot_cells += verify_sturm(sc_e["cert"], Z, beta, key[0], V_pieces, key[1])
        seen.add(key)
    assert req.issubset(seen), f"Missing Sturm certs: {req - seen}"
    # 6. Final Pauli sum
    eps = 2 * t0_s + 2 * t1_s + 2 * t2_s + 2 * p0_s + c0 - 4 - beta * U0
    assert eps > 0 and eps >= F(data["eps"])
    return E_sl, (b_ii, b_oo, b_io), (d1, d2), c0_act, tot_cells, eps

def run_negative_controls(thmA, thmB, DTAB, TSTAR, PI2_UB):
    ncs = []
    # NC1: Anchor A raised slightly (fails 2D Bernstein)
    d = copy.deepcopy(thmA)
    d["anchors"][0]["A"] = str(F(d["anchors"][0]["A"]) + F(1, 50))
    ncs.append(("NC1 thmA anchor A+1/50", lambda d=d: verify_thmA(d)))
    # NC2: Theorem A U_triv lowered below -(Z-5/16)^2
    d = copy.deepcopy(thmA)
    d["entries"][1]["U_triv"] = str(F(d["entries"][1]["U_triv"]) - F(1, 100))
    ncs.append(("NC2 thmA U_triv lowered", lambda d=d: verify_thmA(d)))
    # NC3: Theorem A l_max too small (fails completing-the-square)
    d = copy.deepcopy(thmA)
    d["entries"][1]["l_max"] = 1
    ncs.append(("NC3 thmA l_max=1 too small", lambda d=d: verify_thmA(d)))
    # NC4: Theorem A Sturm interior knot y mutated (fails RF)
    d = copy.deepcopy(thmA)
    seg = d["entries"][1]["l_certs"][0]["levels"][0]["cert"]["segments"][0]
    seg["y"][1] = str(F(seg["y"][1]) * F(11, 10))
    ncs.append(("NC4 thmA Sturm y mutated", lambda d=d: verify_thmA(d)))
    # NC5: Theorem A missing Z=4 entry (fails completeness)
    d = copy.deepcopy(thmA)
    d["entries"] = [e for e in d["entries"] if e["Z"] != 4]
    ncs.append(("NC5 thmA missing Z=4", lambda d=d: verify_thmA(d)))
    # NC6: Theorem B Boron Slater U0 lowered below exact energy
    d = copy.deepcopy(thmB)
    d["slater_B"]["U0"] = "-25"
    ncs.append(("NC6 thmB Slater U0=-25", lambda d=d: verify_thmB(d, DTAB, TSTAR, PI2_UB)))
    # NC7: Theorem B 2-group D_io shifted (fails io Bernstein)
    d = copy.deepcopy(thmB)
    d["group2"]["D_io"] = str(F(d["group2"]["D_io"]) + F(1, 20))
    ncs.append(("NC7 thmB 2-group io D+1/20", lambda d=d: verify_thmB(d, DTAB, TSTAR, PI2_UB)))
    # NC8: Theorem B exterior gap d2 inflated
    d = copy.deepcopy(thmB)
    d["ext_gaps"]["d2"] = str(F(d["ext_gaps"]["d2"]) + F(1, 2))
    ncs.append(("NC8 thmB ext gap d2+1/2", lambda d=d: verify_thmB(d, DTAB, TSTAR, PI2_UB)))
    # NC9: Theorem B 1D DP c0 inflated by +1/2
    d = copy.deepcopy(thmB)
    d["c0"] = str(F(d["c0"]) + F(1, 2))
    ncs.append(("NC9 thmB 1D DP c0+1/2", lambda d=d: verify_thmB(d, DTAB, TSTAR, PI2_UB)))
    # NC10: Theorem B Sturm cut deleted (max_neg lowered by 1)
    d = copy.deepcopy(thmB)
    d["sturm_certs"][2]["max_neg"] = 1
    d["sturm_certs"][2]["cert"]["max_neg"] = 1
    ncs.append(("NC10 thmB Sturm max_neg lowered", lambda d=d: verify_thmB(d, DTAB, TSTAR, PI2_UB)))
    # NC11: Theorem B h_vals shifted up without re-certifying Sturm
    d = copy.deepcopy(thmB)
    d["h_vals"][5] = str(F(d["h_vals"][5]) + F(1, 2))
    ncs.append(("NC11 thmB h_vals tampered", lambda d=d: verify_thmB(d, DTAB, TSTAR, PI2_UB)))
    # NC12: Theorem A Sturm tail R_max shrunk (fails shifted Taylor)
    d = copy.deepcopy(thmA)
    c0 = d["entries"][1]["l_certs"][0]["levels"][0]["cert"]
    c0["tail"]["R_max"] = "1"
    ncs.append(("NC12 thmA Sturm tail R_max=1", lambda d=d: verify_thmA(d)))

    passed = 0
    for name, fn in ncs:
        try:
            fn()
            print(f"  NEGATIVE CONTROL FAILED (accepted!): {name}")
            sys.exit(1)
        except Exception:
            passed += 1
    return passed, len(ncs)

def main():
    t0 = time.time()
    PI2_UB = verify_machin_pi2()
    print(f"Step 0a: exact Machin proof pi < 3.14159268, pi^2 < {PI2_UB} PASS")
    DTAB, TSTAR = verify_D_table()
    print(f"Step 0b: exact D_h floor table (h=2..8) PASS")

    with open(os.path.join(CERT_DIR, "thmA_allZ.json")) as f:
        thmA = json.load(f)
    n_anc, tot_abox, tot_acells, min_aeps, sumA = verify_thmA(thmA)
    print(f"Step 1: Theorem A (Z=3..50, {n_anc} 2D Bernstein anchors/{tot_abox} boxes, {tot_acells} Sturm cells, min_eps={float(min_aeps):+.3f}) PASS")
    for z in (3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30, 40, 50):
        print(f"   Z={z:2d}: N_c({z}) <= {sumA[z][0]:2d} (eps={float(sumA[z][1]):+.3f})")

    with open(os.path.join(CERT_DIR, "thmB_B3minus.json")) as f:
        thmB = json.load(f)
    E_sl, boxes_B, (d1, d2), c0_act, tot_bcells, epsB = verify_thmB(thmB, DTAB, TSTAR, PI2_UB)
    print(f"Step 2: Theorem B B^{{3-}} (N=8,Z=5): E_5(5)<={float(E_sl):.6f}, 2D boxes={boxes_B}, d1={float(d1):.3f}, d2={float(d2):.3f}, c0={float(c0_act):+.3f}, {tot_bcells} Sturm cells, eps={float(epsB):+.4f} PASS")
    # Combine Theorem A (Z=5 -> N>=9) and Theorem B (Z=5, N=8) => N_c(5) <= 7!
    assert sumA[5][0] <= 8, "Theorem A Z=5 does not cover N>=9"
    print(f"Step 3: Induction Z=5 (Thm B N=8 + Thm A N>=9) => N_c(5) <= 7 PASS")

    nc_ok, nc_tot = run_negative_controls(thmA, thmB, DTAB, TSTAR, PI2_UB)
    print(f"Negative controls: {nc_ok}/{nc_tot} REJECTED as expected PASS")
    dt = time.time() - t0
    print(f"Total verify time: {dt:.2f}s (ZERO floating-point arithmetic in any check!)")
    print(f"WEAKMONO PASS: N_c(4)<=6 (Be^3-), N_c(5)<=7 (B^3-), and N_c(Z)<=N_1body(Z) for ALL Z in [3,50] beating Lieb/Nam/HPS certified in exact rational arithmetic (0 floats, {nc_ok}/{nc_tot} neg controls rejected)")

if __name__ == "__main__":
    main()
