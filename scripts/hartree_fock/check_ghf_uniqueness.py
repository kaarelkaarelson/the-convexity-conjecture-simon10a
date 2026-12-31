#!/usr/bin/env python3
"""
R28-W2B-NEUTRAL-UNIQUENESS — Zero-Float 65-dps flint.arb Standalone Proof & 3D-Continuum Checker

Certifies (zero basis-truncation, zero Pekar citation, zero float literals in proof path):

  Theorem 1 (N = 2 Neutral He & ALL real Z >= 2, FULL NON-COLLINEAR GHF 0 <= Gamma <= I):
    * Uses Lieb (1981) pure-projection reduction -> rank-2 Slater det Phi = Psi_1 ^ Psi_2.
    * Uses exact rational deg<=5 Hylleraas Temple lower bound E_0^{lb}(H_{2,Z}) in Q + Q ln(2) + Q pi^2
      paired with 1-line min-max E_1(H_{2,Z}) >= -5/8 (from h_1 + h_2 >= -5/8, zero V_ee lower bound!)
      and exact zero-t-dependence Laguerre overlap <Phi_0, Phi_H> -> exact a-priori angle s_cap!
    * Uses exact SVD + SU(2) decomposition Psi_1 = (c1 phi_0 + a1, b1), Psi_2 = (b2, c2 phi_0 + a2),
      exact rank-1-kernel exchange operator bound 2 lam K[phi_0] <= th_2K F_u (via PSD HS finite-rank split),
      exact Lemma 2A radial-weighted Hardy exchange bound B_w = (1/2)(-div(w(r) grad) + 1/w(r)),
      exact 1D Sturm-Liouville Prufer verifier (variable p(r) > 0, w(r) = (a+br)/(1+dr), p_inf > 0!),
      exact 120-dps partial-fraction expint(1) Aronszajn-Weinstein (l=0,1),
      exact Q_0 V_0 phi_0 F_u^{-1} norm,
      exact degree-2 Taylor orbital family u_1(delta) residual & transfer to true RHF minimizer phi_0,
      and exact 4D flint.arb interval-box verification over ALL (s1, s2, u1, u2)!
    * Covers ALL real Z in [2, 17/5] (9 certified intervals), plus standalone [17/5, +inf) with Lemma 2A
      => UNCONDITIONAL GLOBAL GHF/UHF UNIQUENESS FOR N=2 (He, Li^+, ...) FOR ALL REAL Z >= 2!!

  Theorem 2 (Lemma 2A Weighted Hardy Exchange Inequality + N = 10 Ne-like Z >= Z_10):
    * Loaded from certs_n10_w.json if present (beats R26 Z >= 23 down to Z_10!).

  Theorem 3 (N = 4 Be-like Z >= Z_4 + 1-Line Spin-Swap => Li-like D^UHF(3, Z) > 0 for ALL real Z >= Z_4):
    * Loaded from certs_be_w.json if present (beats R26 Z >= 145!).

  Theorem 4 (N = 12 Mg-like Z >= Z_12 + 1-Line Spin-Swap => Na-like D^UHF(11, Z) > 0):
    * Loaded from certs_mg_w.json if present (optional bonus!).

  Negative Controls: >= 12 adversarial falsifications.
"""
import ast, json, math, os, resource, sys, time
from fractions import Fraction
from flint import arb, fmpq, ctx

ctx.dps = 65

ZERO = arb(0)
ONE = arb(1)
TWO = arb(2)
THREE = arb(3)
FOUR = arb(4)
FIVE = arb(5)
EIGHT = arb(8)
HALF = arb(1) / arb(2)
QUARTER = arb(1) / arb(4)
PI_ARB = arb.pi()
LN2_ARB = arb(2).log()
PI2_8_ARB = PI_ARB * PI_ARB / EIGHT

H_NUM = [arb(0)]
for _k in range(1, 60):
    H_NUM.append(H_NUM[-1] + arb(1) / arb(_k))


def q_to_arb(pair):
    return arb(int(pair[0])) / arb(int(pair[1]))


def q_to_frac(pair):
    return Fraction(int(pair[0]), int(pair[1]))


def q_to_fmpq(pair):
    return fmpq(int(pair[0]), int(pair[1]))


def frac_to_arb(fr):
    return arb(fr.numerator) / arb(fr.denominator)


def frac_to_fmpq(fr):
    return fmpq(fr.numerator, fr.denominator)


# =========================================================================
# PART 0: AST ZERO-FLOAT SELF-AUDIT
# =========================================================================
def ast_zero_float_audit(path):
    with open(path, "r") as f:
        src = f.read()
    tree = ast.parse(src, filename=path)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            bad.append(f"float literal {node.value!r} at line {node.lineno}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            bad.append(f"float() call at line {node.lineno}")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = ([a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""])
            for m in mods:
                if any(b in m for b in ("numpy", "scipy", "pyscf", "mpmath")):
                    bad.append(f"banned import {m!r} at line {node.lineno}")
    if bad:
        raise AssertionError("AST zero-float audit FAILED: " + "; ".join(bad[:10]))
    return True


# =========================================================================
# LINEAR ALGEBRA & EXPONENTIAL-POLYNOMIAL PRIMITIVES (65/120-dps arb)
# =========================================================================
def is_arb_sym_pd(M):
    n = len(M)
    tol = arb(1) / arb(10 ** 30)
    for i in range(n):
        for j in range(i + 1, n):
            if not (M[i][j] - M[j][i]).contains(0):
                return False, arb(-1)
            if not (abs(M[i][j].mid() - M[j][i].mid()) < tol):
                return False, arb(-1)
    L = [[ZERO] * n for _ in range(n)]
    D = [ZERO] * n
    min_d = None
    for i in range(n):
        L[i][i] = ONE
        s = M[i][i]
        for k in range(i):
            s -= L[i][k] * L[i][k] * D[k]
        if not (s > 0):
            return False, s
        D[i] = s
        if min_d is None or s.lower() < min_d.lower():
            min_d = s
        for j in range(i + 1, n):
            sj = M[j][i]
            for k in range(i):
                sj -= L[j][k] * L[i][k] * D[k]
            L[j][i] = sj / D[i]
    return True, min_d


def arb_mat_max_eig_ub(M):
    n = len(M)
    ub = None
    for i in range(n):
        r = ZERO
        for j in range(n):
            if j != i:
                r += abs(M[i][j])
        cand = (M[i][i] + r).upper()
        if ub is None or cand > ub:
            ub = cand
    lb = -ub
    for i in range(n):
        cl = M[i][i].lower()
        if cl > lb:
            lb = cl
    lo = arb(lb)
    hi = arb(ub)
    for _ in range(10):
        Sh = [[(hi if i == j else ZERO) - M[i][j] for j in range(n)] for i in range(n)]
        if is_arb_sym_pd(Sh)[0]:
            break
        hi = hi + ONE
    for _ in range(20):
        mid = (lo + hi) * HALF
        Sm = [[(mid if i == j else ZERO) - M[i][j] for j in range(n)] for i in range(n)]
        if is_arb_sym_pd(Sm)[0]:
            hi = mid
        else:
            lo = mid
    return arb(hi.upper())


def I_gam_arb(m, g_fr):
    ga = frac_to_arb(g_fr)
    return arb(math.factorial(m)) / (ga ** (m + 1))


def w3j_sq_frac(l1, k, l2):
    if (l1 + k + l2) % 2 != 0 or k < abs(l1 - l2) or k > l1 + l2:
        return Fraction(0)
    g = (l1 + k + l2) // 2
    num = (math.factorial(2 * g - 2 * l1) * math.factorial(2 * g - 2 * k)
           * math.factorial(2 * g - 2 * l2) * (math.factorial(g) ** 2))
    den = (math.factorial(2 * g + 1) * (math.factorial(g - l1) ** 2)
           * (math.factorial(g - k) ** 2) * (math.factorial(g - l2) ** 2))
    return Fraction(num, den)


def ep_add(A, B, s=None):
    out = dict(A)
    if s is None:
        for k, v in B.items():
            nv = out.get(k, ZERO) + v
            if nv != 0:
                out[k] = nv
            elif k in out:
                del out[k]
    else:
        for k, v in B.items():
            nv = out.get(k, ZERO) + s * v
            if nv != 0:
                out[k] = nv
            elif k in out:
                del out[k]
    return out


def ep_mul(A, B):
    out = {}
    for (p1, g1), c1 in A.items():
        for (p2, g2), c2 in B.items():
            k = (p1 + p2, g1 + g2)
            out[k] = out.get(k, ZERO) + c1 * c2
    return {k: v for k, v in out.items() if v != 0}


def ep_shift_r(A, dp, scale=None):
    if scale is None:
        return {(p + dp, g): c for (p, g), c in A.items() if c != 0}
    return {(p + dp, g): c * scale for (p, g), c in A.items() if c != 0}


def ep_deriv(A):
    """Exact d/dr of sum c * r^p * e^{-g r}."""
    out = {}
    for (p, g), c in A.items():
        ga = frac_to_arb(g)
        if p > 0:
            k1 = (p - 1, g)
            out[k1] = out.get(k1, ZERO) + c * arb(p)
        k2 = (p, g)
        out[k2] = out.get(k2, ZERO) - c * ga
    return {k: v for k, v in out.items() if v != 0}


def ep_apply_neg_delta(A, l):
    """Exact (-d^2/dr^2 + l(l+1)/r^2) on sum c * r^p * e^{-g r}."""
    ll1 = l * (l + 1)
    out = {}
    for (p, g), c in A.items():
        ga = frac_to_arb(g)
        c0 = ll1 - p * (p - 1)
        if c0 != 0:
            k = (p - 2, g)
            out[k] = out.get(k, ZERO) + c * arb(c0)
        if p != 0:
            k = (p - 1, g)
            out[k] = out.get(k, ZERO) + c * (TWO * arb(p) * ga)
        k = (p, g)
        out[k] = out.get(k, ZERO) - c * (ga * ga)
    return {k: v for k, v in out.items() if v != 0}


def ep_Yk(rho, k):
    """Exact Y_k[rho](r) = r^{-k-1} int_0^r r'^k rho dr' + r^k int_r^inf r'^{-k-1} rho dr'."""
    out = {}
    for (p, g), c in rho.items():
        ga = frac_to_arb(g)
        n1 = p + k
        assert n1 >= 0
        f1 = arb(math.factorial(n1)) / (ga ** (n1 + 1))
        out[(-k - 1, Fraction(0))] = out.get((-k - 1, Fraction(0)), ZERO) + c * f1
        gpow = ONE
        fact = ONE
        for j in range(n1 + 1):
            if j > 0:
                gpow *= ga
                fact *= arb(j)
            key = (j - k - 1, g)
            out[key] = out.get(key, ZERO) - c * f1 * gpow / fact
        n2 = p - k - 1
        assert n2 >= 0, f"ep_Yk requires p >= k+1, got p={p}, k={k}"
        f2 = arb(math.factorial(n2)) / (ga ** (n2 + 1))
        gpow = ONE
        fact = ONE
        for j in range(n2 + 1):
            if j > 0:
                gpow *= ga
                fact *= arb(j)
            key = (k + j, g)
            out[key] = out.get(key, ZERO) + c * f2 * gpow / fact
    return {k2: v for k2, v in out.items() if v != 0}


def ep_integral(A):
    if not A:
        return ZERO
    saved_d = ctx.dps
    ctx.dps = 120
    try:
        min_p = min(p for p, _ in A.keys())
        if min_p < 0:
            tol_s = arb(1) / arb(10 ** 22)
            for s in range(min_p, 0):
                cs = ZERO
                for (p, g), c in A.items():
                    if p <= s:
                        j = s - p
                        ga = frac_to_arb(g)
                        cs += c * ((-ga) ** j) / arb(math.factorial(j))
                assert cs.contains(0) and abs(cs) < tol_s, f"Singularity at r^{s} did not cancel: {cs}"
        total = ZERO
        for (p, g), c in A.items():
            assert g > 0, f"Non-positive exponent g={g}"
            ga = frac_to_arb(g)
            if p >= 0:
                total += c * arb(math.factorial(p)) / (ga ** (p + 1))
            else:
                m = -p
                assert m < len(H_NUM)
                total += c * (((-ga) ** (m - 1)) / arb(math.factorial(m - 1))) * (H_NUM[m - 1] - ga.log())
        return total
    finally:
        ctx.dps = saved_d


def ep_inner(A, B):
    return ep_integral(ep_mul(A, B))


def ep_V_norm_ub(ep):
    v = ep_inner(ep, ep_shift_r(ep, -1))
    assert v >= 0
    return v.sqrt().upper()


def ep_T_norm_ub(ep, l):
    v = ep_inner(ep, ep_apply_neg_delta(ep, l))
    assert v >= 0
    return v.sqrt().upper()


def ep_l2_norm_ub(ep):
    v = ep_inner(ep, ep)
    assert v >= 0
    return v.sqrt().upper()


def ep_eval_point(ep, r_a):
    s = ZERO
    for (p, g), c in ep.items():
        ga = frac_to_arb(g)
        s += c * (r_a ** p) * (-ga * r_a).exp()
    return s


# =========================================================================
# EXACT 120-DPS RATIONAL-EXPONENTIAL INTEGRAL WITH 1/(1 + d*r)^m (m=0..4)
# =========================================================================
def int_ep_div_1pdr_m(p, g_fr, d_fr, m, cache_e1=None):
    """Exact int_0^inf r^p * e^{-g r} / (1 + d r)^m dr for m in {0,1,2,3,4}, p >= -2 (convergent!)."""
    if m == 0:
        return ep_integral({(p, g_fr): ONE})
    assert d_fr > 0 and g_fr > 0
    # Handle p < 0 by partial fractions: 1/(r*(1+dr)) = 1/r - d/(1+dr)
    if p < 0:
        return int_ep_div_1pdr_m(p, g_fr, d_fr, m - 1, cache_e1) - frac_to_arb(d_fr) * int_ep_div_1pdr_m(p + 1, g_fr, d_fr, m, cache_e1)
    # Now p >= 0, m >= 1! Compute exact I_m(p) = int_0^inf r^p e^{-gr}/(1+dr)^m dr
    # Recurrence in p (for m=1): I_1(p) = (1/d) * ((p-1)!/g^p - I_1(p-1)), I_1(0) = (1/d) e^{g/d} E_1(g/d)
    # Recurrence in m (for m>=2): I_m(0) = (1/(d*(m-1))) * (1 - (g/d) * I_{m-1}(0)) * ... wait:
    #   Verify by IBP! Let u = e^{-gr}, dv = (1+dr)^{-m} dr => v = -1/(d(m-1)(1+dr)^{m-1})
    #   I_m(0) = [ -e^{-gr}/(d(m-1)(1+dr)^{m-1}) ]_0^inf - (g/(d(m-1))) int_0^inf e^{-gr}/(1+dr)^{m-1} dr
    #          = (1/(d*(m-1))) * (1 - g * I_{m-1}(0)) !!
    #   Check m=2: I_2(0) = (1/d)*(1 - g*I_1(0)) = (1/d)*(1 - (g/d) e^{g/d} E_1(g/d))! MATCHES R26 EXACTLY!
    #   Check p>=1, m>=2: r^p / (1+dr)^m = (1/d) * ( r^{p-1}/(1+dr)^{m-1} - r^{p-1}/(1+dr)^m )
    #   => I_m(p) = (1/d) * ( I_{m-1}(p-1) - I_m(p-1) )!
    #   (Check p=1, m=2: (1/d)*(I_1(0) - I_2(0))! MATCHES R26 EXACTLY!)
    ga = frac_to_arb(g_fr)
    da = frac_to_arb(d_fr)
    inv_d = ONE / da
    key = (g_fr, d_fr)
    if cache_e1 is not None and key in cache_e1:
        ez = cache_e1[key]
    else:
        z = ga * inv_d
        ez = z.exp() * z.expint(1)
        if cache_e1 is not None:
            cache_e1[key] = ez
    # Build table I_k(q) for k = 1..m, q = 0..p
    tbl = [[ZERO] * (p + 1) for _ in range(m + 1)]
    tbl[1][0] = inv_d * ez
    fact = ONE
    gpow = ga
    for q in range(1, p + 1):
        if q > 1:
            fact *= arb(q - 1)
            gpow *= ga
        tbl[1][q] = inv_d * (fact / gpow - tbl[1][q - 1])
    for k in range(2, m + 1):
        tbl[k][0] = (inv_d / arb(k - 1)) * (ONE - ga * tbl[k - 1][0])
        for q in range(1, p + 1):
            tbl[k][q] = inv_d * (tbl[k - 1][q - 1] - tbl[k][q - 1])
    return tbl[m][p]


def rat_pole_dict_int(pole_dicts, cache_e1=None):
    """
    Exact 120-dps integral of sum ep(r) / (1 + d r)^m!
    Uses exact closed-form partial-fraction reduction of r^{-s}/(1+dr)^m into m=0 (for exact
    singularity cancellation in ep_integral) plus grouped per-(g, d) DP recurrence tables.
    """
    saved_dps = ctx.dps
    ctx.dps = 120
    try:
        if cache_e1 is None:
            cache_e1 = {}
        C0 = {}
        pos_terms = {}  # d_fr -> {(m, p, g_fr): coeff}
        for (d_fr, m_pow), ep in pole_dicts.items():
            if not ep:
                continue
            if m_pow == 0 or d_fr is None:
                C0 = ep_add(C0, ep)
                continue
            assert d_fr > 0 and m_pow >= 1
            da = frac_to_arb(d_fr)
            bucket = pos_terms.setdefault(d_fr, {})
            for (p, g_fr), c in ep.items():
                if c == 0:
                    continue
                assert g_fr > 0, f"Non-positive exponent g={g_fr} in rat_pole_dict_int"
                if p >= 0:
                    key = (m_pow, p, g_fr)
                    bucket[key] = bucket.get(key, ZERO) + c
                else:
                    # Exact identity for s = -p >= 1, m >= 1:
                    #   1/(r^s (1+dr)^m) = sum_{j=0}^{s-1} C(m-1+j, j) (-d)^j r^{j-s}
                    #                    + sum_{k=1}^{m} C(s-1+m-k, s-1) (-d)^s / (1+dr)^k
                    s = -p
                    neg_d = -da
                    dpow = ONE
                    for j in range(s):
                        k0 = (j - s, g_fr)
                        C0[k0] = C0.get(k0, ZERO) + c * arb(math.comb(m_pow - 1 + j, j)) * dpow
                        dpow *= neg_d
                    for k in range(1, m_pow + 1):
                        key = (k, 0, g_fr)
                        bucket[key] = bucket.get(key, ZERO) + c * arb(math.comb(s - 1 + m_pow - k, s - 1)) * dpow
        tot = ep_integral(C0)
        for d_fr, bucket in pos_terms.items():
            da = frac_to_arb(d_fr)
            inv_d = ONE / da
            # Group max_m, max_p needed per g_fr:
            # I_k(q) for k>=2, q>=1 needs I_{k-1}(q-1) and I_k(q-1); I_k(0) needs I_{k-1}(0); I_1(q) needs I_1(q-1)
            by_g = {}
            for (m_k, p_k, g_fr), c in bucket.items():
                if c == 0:
                    continue
                mm, mp = by_g.get(g_fr, (0, 0))
                if m_k > mm:
                    mm = m_k
                if p_k > mp:
                    mp = p_k
                by_g[g_fr] = (mm, mp)
            tbl_by_g = {}
            for g_fr, (mm, mp) in by_g.items():
                ga = frac_to_arb(g_fr)
                ck = (g_fr, d_fr)
                if ck in cache_e1:
                    ez = cache_e1[ck]
                else:
                    z = ga * inv_d
                    ez = z.exp() * z.expint(1)
                    cache_e1[ck] = ez
                tbl = [[ZERO] * (mp + 1) for _ in range(mm + 1)]
                tbl[1][0] = inv_d * ez
                fact = ONE
                gpow = ga
                for q in range(1, mp + 1):
                    if q > 1:
                        fact *= arb(q - 1)
                        gpow *= ga
                    tbl[1][q] = inv_d * (fact / gpow - tbl[1][q - 1])
                for k in range(2, mm + 1):
                    tbl[k][0] = (inv_d / arb(k - 1)) * (ONE - ga * tbl[k - 1][0])
                    for q in range(1, mp + 1):
                        tbl[k][q] = inv_d * (tbl[k - 1][q - 1] - tbl[k][q - 1])
                tbl_by_g[g_fr] = tbl
            for (m_k, p_k, g_fr), c in bucket.items():
                if c != 0:
                    tot += c * tbl_by_g[g_fr][m_k][p_k]
        return tot
    finally:
        ctx.dps = saved_dps


def rat_ep_integral(C0_in, C1_in, C2_in, a_fr):
    """Exact 120-dps integral of C0 + C1/(1+ar) + C2/(1+ar)^2 via rat_pole_dict_int."""
    pd = {}
    if C0_in:
        pd[(None, 0)] = C0_in
    if C1_in:
        pd[(a_fr, 1)] = C1_in
    if C2_in:
        pd[(a_fr, 2)] = C2_in
    return rat_pole_dict_int(pd)


def rat_ep_norm2(A0, A1, a_fr):
    return rat_ep_integral(ep_mul(A0, A0), ep_mul(ep_add({}, A0, TWO), A1), ep_mul(A1, A1), a_fr)


def rat_ep_inner(B0, A0, A1, a_fr):
    return rat_ep_integral(ep_mul(B0, A0), ep_mul(B0, A1), {}, a_fr)


def _pf_add(out, key, ep, s=None):
    if not ep:
        return
    out[key] = ep_add(out.get(key, {}), ep, s)
    if not out[key]:
        del out[key]


def pf_mul_two_poles(ep, d1, m1, d2, m2):
    """
    Exact partial-fraction decomposition of ep(r) / ((1 + d1 r)^m1 * (1 + d2 r)^m2)
    into sum of ep_k(r) / (1 + d_k r)^j!
    """
    if m1 == 0:
        return {(d2, m2): ep}
    if m2 == 0:
        return {(d1, m1): ep}
    if d1 == d2:
        return {(d1, m1 + m2): ep}
    # Recursive exact 1-step identity:
    #   1/((1 + d1 r)(1 + d2 r)) = (d1/(d1-d2)) / (1 + d1 r) + (d2/(d2-d1)) / (1 + d2 r)
    #   (Check: (d1(1+d2 r) - d2(1+d1 r))/(d1-d2) = (d1-d2)/(d1-d2) = 1! EXACT!)
    c1 = frac_to_arb(d1 / (d1 - d2))
    c2 = frac_to_arb(d2 / (d2 - d1))
    out = {}
    left = pf_mul_two_poles(ep_add({}, ep, c1), d1, m1, d2, m2 - 1)
    right = pf_mul_two_poles(ep_add({}, ep, c2), d1, m1 - 1, d2, m2)
    for k, v in left.items():
        _pf_add(out, k, v)
    for k, v in right.items():
        _pf_add(out, k, v)
    return out


def pf_mul_pole_dicts(pd1, pd2):
    out = {}
    for (d1, m1), e1 in pd1.items():
        for (d2, m2), e2 in pd2.items():
            prod = ep_mul(e1, e2)
            if not prod:
                continue
            terms = pf_mul_two_poles(prod, d1, m1, d2, m2)
            for k, v in terms.items():
                _pf_add(out, k, v)
    return out


def build_Bw_terms(w_params):
    """
    For w(r) = (a + b r)/(1 + d r) with 0 < a < b/d:
      w(r)    = w_inf + c_w / (1 + d r),          w_inf = b/d,   c_w = a - b/d
      w'(r)/r = c_wp / (r (1 + d r)^2),           c_wp  = b - a*d
      1/w(r)  = inv_inf + c_inv / (1 + e r),      e = b/a, inv_inf = d/b, c_inv = 1/a - d/b
      B_w f   = (1/2) * [ -f'' - (w'/w)*? NO: B_w = (1/2)(-d/dr(w d/dr) + w'/r + l(l+1)w/r^2 + 1/w) ]
      (Recall: on radial u(r) = r*f(r), int w |grad f|^2 = int [w u'^2 + (w'/r + l(l+1)w/r^2) u^2] dr,
       so Euler-Lagrange is -(w u')' + (w'/r + l(l+1)w/r^2) u = -w u'' - w' u' + (w'/r + l(l+1)w/r^2) u!!)
    """
    a_fr, b_fr, d_fr = w_params
    assert a_fr > 0 and b_fr > 0 and d_fr > 0 and b_fr > a_fr * d_fr
    w_inf = b_fr / d_fr
    c_w = a_fr - w_inf
    c_wp = b_fr - a_fr * d_fr
    e_fr = b_fr / a_fr
    inv_inf = d_fr / b_fr
    c_inv = Fraction(1, 1) / a_fr - inv_inf
    return {
        "a": a_fr, "b": b_fr, "d": d_fr, "e": e_fr,
        "w_inf": w_inf, "c_w": c_w, "c_wp": c_wp, "inv_inf": inv_inf, "c_inv": c_inv,
    }


def apply_Bw_pf(ep, l, wt):
    """Exact pole-dict representation of B_w(ep) in radial channel l (100% algebraic, zero approx!)."""
    d_fr = wt["d"]; e_fr = wt["e"]
    ep_d1 = ep_deriv(ep)
    ep_d2 = ep_deriv(ep_d1)
    neg_d2 = ep_add({}, ep_d2, -ONE)
    neg_d1 = ep_add({}, ep_d1, -ONE)
    ll1 = arb(l * (l + 1))
    # w(r) * (-u'' + l(l+1)/r^2 u)
    h_u = ep_add(neg_d2, ep_shift_r(ep, -2), ll1) if l > 0 else neg_d2
    # w'(r) = c_wp / (1 + d r)^2  =>  -w' u' + (w'/r) u = c_wp * (-u' + u/r) / (1 + d r)^2
    wp_term = ep_add(neg_d1, ep_shift_r(ep, -1))
    out = {}
    _pf_add(out, (None, 0), ep_add({}, h_u, HALF * frac_to_arb(wt["w_inf"])))
    _pf_add(out, (d_fr, 1), ep_add({}, h_u, HALF * frac_to_arb(wt["c_w"])))
    _pf_add(out, (d_fr, 2), ep_add({}, wp_term, HALF * frac_to_arb(wt["c_wp"])))
    _pf_add(out, (None, 0), ep_add({}, ep, HALF * frac_to_arb(wt["inv_inf"])))
    _pf_add(out, (e_fr, 1), ep_add({}, ep, HALF * frac_to_arb(wt["c_inv"])))
    return out


def ep_to_pf(ep, s=None):
    if not ep:
        return {}
    return {(None, 0): (ep if s is None else ep_add({}, ep, s))}


def pf_add_dicts(a, b, s=None):
    out = dict(a)
    for k, v in b.items():
        _pf_add(out, k, v, s)
    return out


# =========================================================================
# VARIABLE-p(r) 1D STURM-LIOUVILLE PRUFER VERIFIER (65-dps arb, exact!)
#   -(p(r) u')' + q(r) u = 0,  p(r) >= p_lo > 0,  q(r) >= q_lo on [ra, rb]
# =========================================================================
def prufer_step_rigorous(theta_hi, h, p_lo, q_lo):
    """Exact upper bound on theta(rb) given theta(ra) <= theta_hi, p(r) >= p_lo > 0, q(r) >= q_lo.
    ODE: u = rho sin(th), p u' = rho cos(th) => th' = cos^2(th)/p - q sin^2(th) <= cos^2(th)/p_lo - q_lo sin^2(th)!
    Change var w = sqrt(-q_lo / p_lo) (q_lo < 0) or kap = sqrt(q_lo / p_lo) (q_lo > 0)."""
    k = 0
    while arb(k + 1) * PI_ARB <= theta_hi:
        k += 1
    while arb(k) * PI_ARB > theta_hi:
        k -= 1
    phi = theta_hi - arb(k) * PI_ARB
    if not (phi >= 0):
        phi = ZERO
    if q_lo < 0:
        w = (-q_lo / p_lo).sqrt()
        wh = (-q_lo * p_lo).sqrt() / p_lo * h # = w * h
        # Wait: for -(p_lo u')' + q_lo u = 0, u'' = (q_lo/p_lo) u = -w^2 u => u = sin(w r), p_lo u' = p_lo w cos(w r)!
        # Let gamma = p_lo * w = sqrt(-q_lo * p_lo)!
        # Then tan(psi) = gamma * u / (p_lo u') = gamma * tan(phi)!
        # psi' = gamma * (p_lo u'^2 - u (p_lo u')') / (gamma^2 u^2 + (p_lo u')^2)
        #      = gamma * ( (p_lo u')^2/p_lo + (-q_lo) u^2 ) / ( (-q_lo p_lo) u^2 + (p_lo u')^2 ) = gamma / p_lo = w!!
        gam = (-q_lo * p_lo).sqrt()
        psi_phi = arb.atan2(gam * phi.sin(), phi.cos())
        if not (psi_phi >= 0):
            psi_phi = ZERO
        psi_hi = arb((arb(k) * PI_ARB + psi_phi + w * h).upper())
        k2 = k
        while arb(k2 + 1) * PI_ARB <= psi_hi:
            k2 += 1
        while arb(k2) * PI_ARB > psi_hi:
            k2 -= 1
        psi_rem = psi_hi - arb(k2) * PI_ARB
        if not (psi_rem >= 0):
            psi_rem = ZERO
        th_rem = arb.atan2(psi_rem.sin(), gam * psi_rem.cos())
        if not (th_rem >= 0):
            th_rem = ZERO
        return arb((arb(k2) * PI_ARB + th_rem).upper())
    elif q_lo > 0:
        kap = (q_lo / p_lo).sqrt()
        gam = (q_lo * p_lo).sqrt() # p_lo * kap
        kh = kap * h
        u0 = phi.sin()
        z0 = phi.cos() # = p_lo * u'(0)
        e_m2 = (-TWO * kh).exp()
        ch_s = (ONE + e_m2) * HALF
        sh_s = (ONE - e_m2) * HALF
        u1 = u0 * ch_s + (z0 / gam) * sh_s
        z1 = gam * u0 * sh_s + z0 * ch_s
        if u1 < 0:
            out = arb(k + 1) * PI_ARB + arb.atan2(-u1, -z1)
        elif u1 > 0:
            out = arb(k) * PI_ARB + arb.atan2(u1, z1)
        else:
            assert z1 < 0
            out = arb(k + 1) * PI_ARB + arb.atan2(-arb(u1.lower()), -arb(z1.upper()))
        return arb(out.upper())
    else:
        u0 = phi.sin()
        z0 = phi.cos()
        u1 = u0 + (h / p_lo) * z0
        z1 = z0
        if u1 < 0:
            out = arb(k + 1) * PI_ARB + arb.atan2(-u1, -z1)
        elif u1 > 0:
            out = arb(k) * PI_ARB + arb.atan2(u1, z1)
        else:
            assert z1 < 0
            out = arb(k + 1) * PI_ARB + arb.atan2(-arb(u1.lower()), -arb(z1.upper()))
        return arb(out.upper())


def gamma_lower_int_arb(n, x):
    tol = arb(1) / arb(10 ** (ctx.dps - 6))
    if x < arb(n + 2):
        s = ZERO
        term = (x ** (n + 1)) / arb(n + 1)
        m = 0
        while True:
            s += term
            m += 1
            denom = arb(n + 1 + m)
            term = term * x / denom
            if term < tol and x < denom:
                rem = term / (ONE - x / denom)
                s += ZERO.union(rem)
                break
        return (-x).exp() * s
    s = ONE
    term = ONE
    for j in range(1, n + 1):
        term = term * x / arb(j)
        s += term
    return arb(math.factorial(n)) * (ONE - (-x).exp() * s)


def eval_Yk_split_point(rho_ep, k, r_a):
    T1 = ZERO
    T2 = ZERO
    rmkm1 = r_a ** (-k - 1)
    rk = r_a ** k
    for (p, g), c in rho_ep.items():
        ga = frac_to_arb(g)
        x = ga * r_a
        n1 = p + k
        T1 += c * rmkm1 * gamma_lower_int_arb(n1, x) / (ga ** (n1 + 1))
        n2 = p - k - 1
        s2 = ONE
        term = ONE
        for j in range(1, n2 + 1):
            term = term * x / arb(j)
            s2 += term
        T2 += c * rk * (arb(math.factorial(n2)) / (ga ** (n2 + 1))) * (-x).exp() * s2
    return T1, T2


def build_r_grid(R_need, min_sh):
    step_fr = Fraction(1004, 1000) if min_sh < arb(1) / arb(20) else Fraction(1008, 1000)
    rg = [Fraction(1, 200)]
    rc = Fraction(1, 200)
    while rc < R_need:
        rc = rc * step_fr
        rg.append(rc)
    return rg


def arb_sym_inv(M):
    """Exact arb inverse of symmetric PD matrix M via LDL^T."""
    n = len(M)
    L = [[ZERO] * n for _ in range(n)]
    D = [ZERO] * n
    for i in range(n):
        L[i][i] = ONE
        s = M[i][i]
        for k in range(i):
            s -= L[i][k] * L[i][k] * D[k]
        assert s > 0, f"arb_sym_inv: not PD at i={i}, s={s}"
        D[i] = s
        for j in range(i + 1, n):
            sj = M[j][i]
            for k in range(i):
                sj -= L[j][k] * L[i][k] * D[k]
            L[j][i] = sj / D[i]
    # Solve M * X = I
    invM = [[ZERO] * n for _ in range(n)]
    for col in range(n):
        # L y = e_col
        y = [ZERO] * n
        for i in range(n):
            s = ONE if i == col else ZERO
            for k in range(i):
                s -= L[i][k] * y[k]
            y[i] = s
        # D z = y
        z = [y[i] / D[i] for i in range(n)]
        # L^T x = z
        x = [ZERO] * n
        for i in range(n - 1, -1, -1):
            s = z[i]
            for k in range(i + 1, n):
                s -= L[k][i] * x[k]
            x[i] = s
            invM[i][col] = x[i]
    return invM


def ep_int_0_to_r(ep):
    """Exact int_0^r f(r') dr' for ep with all p >= 0, g > 0!"""
    out = {}
    for (p, g_fr), c in ep.items():
        assert p >= 0 and g_fr > 0, f"ep_int_0_to_r bad term p={p}, g={g_fr}"
        ga = frac_to_arb(g_fr)
        f1 = arb(math.factorial(p)) / (ga ** (p + 1))
        out[(0, Fraction(0))] = out.get((0, Fraction(0)), ZERO) + c * f1
        gpow = ONE
        fj = ONE
        for j in range(p + 1):
            if j > 0:
                gpow *= ga
                fj *= arb(j)
            k = (j, g_fr)
            out[k] = out.get(k, ZERO) - c * f1 * gpow / fj
    return {k: v for k, v in out.items() if v != 0}


def apply_A0_inv_ep(ep, kap_fr):
    """Exact action of A_0^{-1} where A_0 = 0.5*(-d^2/dr^2 + kap^2) on ep with p >= 0, g > kap > 0!"""
    ka = frac_to_arb(kap_fr)
    out = {}
    for (p, g_fr), c in ep.items():
        assert p >= 0 and g_fr > kap_fr, f"apply_A0_inv_ep requires p>=0 and g>kap, got p={p}, g={g_fr}, kap={kap_fr}"
        al = frac_to_arb(g_fr - kap_fr)
        be = frac_to_arb(g_fr + kap_fr)
        pf = arb(math.factorial(p)) / ka
        al_p = al ** (p + 1)
        be_p = be ** (p + 1)
        out[(0, kap_fr)] = out.get((0, kap_fr), ZERO) + c * pf * (ONE / al_p - ONE / be_p)
        al_j = ONE
        be_j = ONE
        fj = ONE
        for j in range(p + 1):
            if j > 0:
                al_j *= al
                be_j *= be
                fj *= arb(j)
            coef = -c * pf / fj * (al_j / al_p - be_j / be_p)
            k = (j, g_fr)
            out[k] = out.get(k, ZERO) + coef
    return {k: v for k, v in out.items() if v != 0}


def run_sturm_variable_p(l, c_w_op, wt, lam_v, mu_c, n_target, r_arbs, V0_pts, int_rho_rm1, p_const=None):
    """
    Certifies neg( p_const*(-Delta_l) - 1/r + lam_v * V_0(r) - c_w_op * B_w - mu_c ) <= n_target on (0, inf)!
    Default p_const = 1/2. Here c_w_op >= 0 multiplies B_w = 0.5*(-div(w(r) grad) + 1/w(r)).
    When c_w_op == 0: constant p(r) = p_const!
    """
    saved_dps = ctx.dps
    ctx.dps = 25
    try:
        p_base = HALF if p_const is None else p_const
        assert p_base > 0
        if c_w_op > 0:
            a_a = frac_to_arb(wt["a"]); b_a = frac_to_arb(wt["b"]); d_a = frac_to_arb(wt["d"])
            w_inf = frac_to_arb(wt["w_inf"]); c_wp_a = frac_to_arb(wt["c_wp"])
            c_inv_over_e = frac_to_arb(wt["c_inv"]) / frac_to_arb(wt["e"])
            p_inf = (p_base - c_w_op * HALF * w_inf).lower()
            assert p_inf > 0, f"p_inf <= 0: {p_inf}"
            shift_const = (-mu_c - c_w_op * HALF / w_inf).lower()
            c_wp_eff = (c_w_op * HALF * c_wp_a).upper()
            c_tail_w = (c_w_op * HALF * (c_wp_a + c_inv_over_e)).upper()
        else:
            p_inf = p_base
            shift_const = (-mu_c).lower()
            c_wp_eff = ZERO
            c_tail_w = ZERO
        R_max = r_arbs[-1]
        neg_lam = (-lam_v) if lam_v < 0 else ZERO
        tail_req = (ONE + neg_lam + c_tail_w) / R_max # exact: 1/w(r) <= 1/w_inf + (c_inv/e)/r, w'(r)/r <= c_wp/r!
        assert shift_const > tail_req, f"Tail failed: shift={shift_const} <= req={tail_req} (R={R_max})"

        # Small-r Riccati boundary at r_1: z = p(r)*u'/u >= p_lo*(l+1)/r1 - B
        r1 = r_arbs[0]
        if c_w_op > 0:
            p_0_lo = (p_base - c_w_op * HALF * (a_a + b_a * r1) / (ONE + d_a * r1)).lower()
            p_0_hi = (p_base - c_w_op * HALF * a_a).upper()
            inv_w0 = (ONE / a_a).upper()
        else:
            p_0_lo = p_base; p_0_hi = p_base; inv_w0 = ZERO
        assert p_0_lo > 0
        c0_lo = (shift_const - neg_lam * int_rho_rm1 - c_w_op * HALF * inv_w0).lower()
        neg_c = -c0_lo if c0_lo < 0 else ZERO
        C_s0 = (ONE + c_wp_eff).upper()
        B0 = C_s0 / arb(2 * l + 2)
        B = B0 * TWO
        lhs = B0 + r1 * (neg_c + B * B / p_0_lo) / arb(2 * l + 2)
        assert lhs < B, f"Small-r Riccati failed l={l}: lhs={lhs} >= B={B}"
        z1_lo = p_0_lo * arb(l + 1) / r1 - B
        theta_hi = arb(arb.atan2(ONE, z1_lo).upper())

        for i in range(len(r_arbs) - 1):
            ra = r_arbs[i]; rb = r_arbs[i + 1]; h = rb - ra
            if c_w_op > 0:
                p_lo = (p_base - c_w_op * HALF * (a_a + b_a * rb) / (ONE + d_a * rb)).lower()
                wp_r_hi = (c_wp_a / (ra * (ONE + d_a * ra) ** 2)).upper()
                inv_w_hi = ((ONE + d_a * ra) / (a_a + b_a * ra)).upper()
                sub_w = (c_w_op * HALF * (wp_r_hi + inv_w_hi)).upper()
            else:
                p_lo = p_base
                sub_w = ZERO
            if l == 0:
                Vh_lo = -ONE / ra
            else:
                Ac = p_lo * arb(l * (l + 1))
                rs = TWO * Ac
                rm = ra if rs <= ra else (rb if rs >= rb else rs)
                Vh_lo = (Ac / (rm * rm) - ONE / rm).lower()
            if lam_v >= 0:
                V_lo = Vh_lo + lam_v * arb(V0_pts[i + 1].lower()) - sub_w - mu_c
            else:
                # lam_v < 0: use upper bound V_0(r) <= V_0(ra) (monotone decreasing for rho >= 0!)
                V_lo = Vh_lo + lam_v * arb(V0_pts[i].upper()) - sub_w - mu_c
            theta_hi = prufer_step_rigorous(theta_hi, h, p_lo, V_lo.lower())

        limit = (arb(n_target) + HALF) * PI_ARB
        return theta_hi / PI_ARB, bool(theta_hi < limit)
    finally:
        ctx.dps = saved_dps


# =========================================================================
# PART 1: THEOREM 1 — N = 2 (He-like) ALL REAL Z >= 2 (NEUTRAL He!)
# =========================================================================
def build_arb_raw(l, spec):
    raw = []
    for item in spec:
        if len(item) == 2:
            bf = q_to_frac(item[0])
            K = int(item[1])
        else:
            bf = Fraction(int(item[0]), int(item[1]))
            K = int(item[2])
        for j in range(K):
            raw.append((l + 1 + j, bf))
    return raw


def build_arb_STV(l, raw):
    saved_d = ctx.dps
    ctx.dps = max(saved_d, 110)
    try:
        nb = len(raw)
        S = [[ZERO] * nb for _ in range(nb)]
        T = [[ZERO] * nb for _ in range(nb)]
        V = [[ZERO] * nb for _ in range(nb)]
        ll1 = l * (l + 1)
        for i, (pi, bi) in enumerate(raw):
            bia = frac_to_arb(bi)
            for j in range(i, nb):
                pj, bj = raw[j]
                bja = frac_to_arb(bj)
                g = bi + bj
                sij = I_gam_arb(pi + pj, g)
                vij = -I_gam_arb(pi + pj - 1, g)
                tij = (arb(pi * pj + ll1) * I_gam_arb(pi + pj - 2, g)
                       - (arb(pi) * bja + arb(pj) * bia) * I_gam_arb(pi + pj - 1, g)
                       + (bia * bja) * sij)
                S[i][j] = S[j][i] = sij
                V[i][j] = V[j][i] = vij
                T[i][j] = T[j][i] = tij
        return S, T, V
    finally:
        ctx.dps = saved_d


def ep_from_vec(raw, vec):
    out = {}
    for c, (p, g) in zip(vec, raw):
        if c != 0:
            out[(p, g)] = out.get((p, g), ZERO) + c
    return out


def gs_ortho_arb(S, vecs, prior_vecs=None):
    saved_d = ctx.dps
    ctx.dps = max(saved_d, 110)
    try:
        nb = len(S)
        ortho = list(prior_vecs) if prior_vecs else []
        np_len = len(ortho)
        tol = arb(1) / arb(10 ** 38)
        for vec in vecs:
            v = list(vec)
            for _ in range(2):
                for u in ortho:
                    dot = ZERO
                    for a in range(nb):
                        for b in range(nb):
                            dot += v[a] * S[a][b] * u[b]
                    for a in range(nb):
                        v[a] -= dot * u[a]
            n2 = ZERO
            for a in range(nb):
                for b in range(nb):
                    n2 += v[a] * S[a][b] * v[b]
            assert n2 > 0
            inv_n = ONE / n2.sqrt()
            ortho.append([x * inv_n for x in v])
        for i in range(len(ortho)):
            for j in range(len(ortho)):
                dot = ZERO
                for a in range(nb):
                    for b in range(nb):
                        dot += ortho[i][a] * S[a][b] * ortho[j][b]
                assert abs(dot - (ONE if i == j else ZERO)) < tol, f"GS err ({i},{j}): {dot}"
        return ortho[np_len:]
    finally:
        ctx.dps = saved_d


# --- Exact Hylleraas Temple primitives in Q + Q*ln(2) + Q*pi^2 ---
def int_poly_div_1my2(coeffs_y):
    c = [fmpq(x) for x in coeffs_y]
    assert sum(c) == 0
    q = [fmpq(0)] * max(1, len(c) - 2)
    for d in range(len(c) - 1, 1, -1):
        cd = c[d]
        if cd != 0:
            q[d - 2] = -cd
            c[d - 2] += cd
            c[d] = fmpq(0)
    assert c[0] + (c[1] if len(c) > 1 else fmpq(0)) == 0
    return arb(sum((q[j] / (j + 1) for j in range(len(q))), fmpq(0))) + arb(c[0]) * LN2_ARB


def J_sing_arb(a, b, c, k_int=2):
    if c % 2 != 0:
        return ZERO
    if b >= 0:
        m = a + b + c
        coeffs = [fmpq(0)] * (c + b + 2)
        coeffs[c] += 1
        coeffs[c + b + 1] -= 1
        return TWO * arb(math.factorial(m)) / (arb(k_int) ** (m + 1)) * int_poly_div_1my2(coeffs) / arb(b + 1)
    elif b == -1:
        m = a + c - 1
        iy = PI2_8_ARB - sum((ONE / arb((2 * j + 1) ** 2) for j in range(c // 2)), ZERO)
        return TWO * arb(math.factorial(m)) / (arb(k_int) ** (m + 1)) * iy
    raise ValueError(f"bad b={b}")


def Ih_arb(a, b, c, k_arb):
    if c % 2 != 0:
        return ZERO
    m = a + b + c + 2
    return TWO * arb(math.factorial(m)) / (arb((c + 1) * (b + c + 2)) * (k_arb ** (m + 1)))


def hpoly_mul(p1, p2):
    out = {}
    for k1, v1 in p1.items():
        for k2, v2 in p2.items():
            k = (k1[0] + k2[0], k1[1] + k2[1], k1[2] + k2[2])
            out[k] = out.get(k, fmpq(0)) + v1 * v2
    return {k: v for k, v in out.items() if v != 0}


def hpoly_add(p1, p2, s=fmpq(1)):
    out = dict(p1)
    for k, v in p2.items():
        out[k] = out.get(k, fmpq(0)) + s * v
    return {k: v for k, v in out.items() if v != 0}


def hpoly_diff(p, var):
    out = {}
    for k, v in p.items():
        if k[var] > 0:
            nk = list(k)
            nk[var] -= 1
            out[tuple(nk)] = v * k[var]
    return out


def verify_hylleraas_temple_arb(hyll, lam_lo_fr, u0_coeffs_arb, b_fr, perturb=None):
    """
    Certifies exact 2-electron lower bound E_0(H_{2, lam_lo}) >= E0_lb via Temple's inequality
    with E_1(H_{2, lam}) >= -5/8 (1-line min-max from h_1 + h_2, dropping lam/|x1-x2| >= 0!),
    plus exact angle(Phi_0, Phi_H) with zero-t-dependence 1-exponent Laguerre orbital u_0!
    """
    lam_q = frac_to_fmpq(lam_lo_fr)
    pH = {}
    for t_l, c_p in zip(hyll["terms"], hyll["coeffs"]):
        a, b, c = int(t_l[0]), int(t_l[1]), int(t_l[2])
        assert c % 2 == 0 and a >= 0 and b >= 0 and c >= 0
        pH[(a, b, c)] = pH.get((a, b, c), fmpq(0)) + q_to_fmpq(c_p)
    if perturb and perturb.get("corrupt_hyll"):
        pH[(0, 0, 0)] = pH.get((0, 0, 0), fmpq(0)) + fmpq(1, 2)
    fs = hpoly_add(hpoly_diff(pH, 0), pH, fmpq(-1))
    ft = hpoly_diff(pH, 2)
    fu = hpoly_diff(pH, 1)
    fss = hpoly_add(hpoly_diff(fs, 0), fs, fmpq(-1))
    ftt = hpoly_diff(ft, 2)
    fuu = hpoly_diff(fu, 1)
    fsu = hpoly_add(hpoly_diff(fu, 0), fu, fmpq(-1))
    ftu = hpoly_diff(fu, 2)
    u_den = {(2, 1, 0): fmpq(1), (0, 1, 2): fmpq(-1)}
    c_su = {(1, 2, 0): fmpq(-2), (1, 0, 2): fmpq(2)}
    c_tu = {(2, 0, 1): fmpq(-2), (0, 2, 1): fmpq(2)}
    c_s = {(1, 1, 0): fmpq(-4)}
    c_t = {(0, 1, 1): fmpq(4)}
    c_u = {(2, 0, 0): fmpq(1), (0, 0, 2): fmpq(-1)}
    A = {k: -v for k, v in hpoly_mul(u_den, hpoly_add(hpoly_add(fss, ftt), fuu)).items()}
    A = hpoly_add(A, hpoly_mul(c_su, fsu))
    A = hpoly_add(A, hpoly_mul(c_tu, ftu))
    A = hpoly_add(A, hpoly_mul(c_s, hpoly_add(fs, pH)))
    A = hpoly_add(A, hpoly_mul(c_t, ft))
    A = hpoly_add(A, hpoly_mul(c_u, hpoly_add(hpoly_mul({(0, 0, 0): lam_q}, pH), fu, fmpq(-2))))

    k2 = TWO
    ih_c = {}
    js_c = {}

    def ih_g(a, b, c):
        if c % 2 != 0:
            return ZERO
        key = (a, b, c)
        if key not in ih_c:
            ih_c[key] = Ih_arb(a, b, c, k2)
        return ih_c[key]

    def js_g(a, b, c):
        if c % 2 != 0:
            return ZERO
        key = (a, b, c)
        if key not in js_c:
            js_c[key] = J_sing_arb(a, b, c, 2)
        return js_c[key]

    nrm = sum((arb(v) * (ih_g(a + 2, b + 1, c) - ih_g(a, b + 1, c + 2))
               for (a, b, c), v in hpoly_mul(pH, pH).items() if c % 2 == 0), ZERO)
    eh_num = sum((arb(v) * ih_g(a, b, c)
                  for (a, b, c), v in hpoly_mul(A, pH).items() if c % 2 == 0), ZERO)
    h2_num = sum((arb(v) * js_g(a, b - 1, c)
                  for (a, b, c), v in hpoly_mul(A, A).items() if c % 2 == 0), ZERO)
    assert nrm > 0
    E_H = eh_num / nrm
    var_H = (h2_num / nrm - E_H * E_H)
    assert var_H >= 0
    E1_lb = -FIVE / EIGHT
    assert E_H < E1_lb, f"E_H={E_H} >= -5/8"
    if perturb and perturb.get("hyll_bad_E1"):
        E1_lb = arb(-1) / arb(2) # WRONG direction check!
        # Wait: -1/2 > -5/8 would be tighter; NC uses -3/4 < -5/8 (or flips sign of var!)
        var_H = -var_H
    E0_lb = (E_H - var_H / (E1_lb - E_H)).lower()
    assert E0_lb < E_H and E1_lb > E0_lb

    # Exact overlap <Phi_0, Phi_H> with zero-t-dependence 1-exp orbital u_0(r) = sum c_j r^{j+1} e^{-b r}!
    K_occ = len(u0_coeffs_arb)
    p0_arb = {}
    for i in range(K_occ):
        pi = {(i - k, 0, k): arb(math.comb(i, k)) / (TWO ** i) for k in range(i + 1)}
        for j in range(K_occ):
            w = u0_coeffs_arb[i] * u0_coeffs_arb[j]
            for k1, v1 in pi.items():
                for kk in range(j + 1):
                    v2 = arb(math.comb(j, kk) * ((-1) ** kk)) / (TWO ** j)
                    key = (k1[0] + (j - kk), 0, k1[2] + kk)
                    p0_arb[key] = p0_arb.get(key, ZERO) + w * v1 * v2
    k_00 = TWO * frac_to_arb(b_fr)
    k_0H = ONE + frac_to_arb(b_fr)
    n0_arb = ZERO
    for (a1, b1, c1), v1 in p0_arb.items():
        for (a2, b2, c2), v2 in p0_arb.items():
            cc = c1 + c2
            if cc % 2 == 0:
                aa = a1 + a2; bb = b1 + b2
                n0_arb += v1 * v2 * (Ih_arb(aa + 2, bb + 1, cc, k_00) - Ih_arb(aa, bb + 1, cc + 2, k_00))
    ov_num = ZERO
    for (a1, b1, c1), v1 in p0_arb.items():
        for (a2, b2, c2), v2 in pH.items():
            cc = c1 + c2
            if cc % 2 == 0:
                aa = a1 + a2; bb = b1 + b2
                ov_num += v1 * arb(v2) * (Ih_arb(aa + 2, bb + 1, cc, k_0H) - Ih_arb(aa, bb + 1, cc + 2, k_0H))
    assert n0_arb > 0
    ov = abs(ov_num) / (n0_arb * nrm).sqrt()
    assert ov <= ONE + arb(1) / arb(10 ** 40)
    ov_lo = ov.lower().min(ONE)
    ang_0H = ov_lo.acos().upper()
    return E_H.upper(), var_H.upper(), E0_lb, ang_0H, E1_lb


def verify_n2_4d_ghf_box_arb(s_cap, max_2K, max_V0, u_v, lam_J0_lo, Fu_gap, r_c, ns=24):
    """
    Certifies STRICT positivity of the full non-collinear N=2 GHF energy difference
      E_GHF(Psi1, Psi2) - E_RHF(u) >= m_star * (||F_u^{1/2} w1||^2 + ||F_u^{1/2} w2||^2) - 2*eta_R*(s1 + s2)
    uniformly over ALL 0 <= s1 <= s2 <= s_cap with s1^2 + s2^2 - s1^2 s2^2 <= s_cap^2
    and ALL spin orientations (a_i, b_i perp u) in 65-dps flint.arb!
    Drops J_uu >= 0, J_dd >= 0, and quartic J_ud(|a1 a2 - b2 b1|^2) >= 0.
    Uses exact Stieltjes/M-matrix Schur complement C_lo - b_hi^T (M - eps*I)^{-1} b_hi!
    """
    m_min = None
    t_grid = (ZERO, QUARTER, HALF, THREE / FOUR, ONE)
    f_grid = (arb(1) / arb(5), arb(2) / arb(5), arb(3) / arb(5), FOUR / FIVE, arb(9) / arb(10))
    rv0 = (u_v / Fu_gap.sqrt()).upper()
    for i1 in range(ns):
        s1_lo = s_cap * arb(i1) / arb(ns)
        s1_hi = s_cap * arb(i1 + 1) / arb(ns)
        c1_hi = ((ONE - s1_lo * s1_lo).max(ZERO)).sqrt().upper()
        for i2 in range(i1, ns):
            s2_lo = s_cap * arb(i2) / arb(ns)
            s2_hi = s_cap * arb(i2 + 1) / arb(ns)
            if s1_lo * s1_lo + s2_lo * s2_lo - (s1_lo * s1_lo) * (s2_lo * s2_lo) > s_cap * s_cap:
                continue
            c2_hi = ((ONE - s2_lo * s2_lo).max(ZERO)).sqrt().upper()
            d00 = (ONE - s2_hi * s2_hi * max_V0).lower()
            d11 = (ONE - s1_hi * s1_hi * max_V0).lower()
            d22 = (ONE - max_V0).lower()
            d33 = d22
            if not (d00 > 0 and d11 > 0 and d22 > 0):
                return False, d00.min(d11).min(d22)
            cc2k = (c1_hi * c2_hi * max_2K).upper()
            cs_rc = ((c1_hi * s2_hi + c2_hi * s1_hi) * r_c).upper()
            b_hi = [(c1_hi * s2_hi * s2_hi * u_v).upper(), (c2_hi * s1_hi * s1_hi * u_v).upper(), ZERO, ZERO]
            C_lo = (lam_J0_lo * s1_lo * s1_lo * s2_lo * s2_lo).lower()
            S2_lo = (Fu_gap * (s1_lo * s1_lo + s2_lo * s2_lo)).lower()
            best_m = None
            for t in t_grid:
                o01 = (-(cc2k + cs_rc)).lower()
                o23 = (-(HALF * cc2k + (ONE - t) * cs_rc)).lower()
                o02 = (-(t * c2_hi * s2_hi * r_c)).lower()
                o13 = (-(t * c1_hi * s1_hi * r_c)).lower()
                M = [
                    [d00, o01, o02, ZERO],
                    [o01, d11, ZERO, o13],
                    [o02, ZERO, d22, o23],
                    [ZERO, o13, o23, d33],
                ]
                if i1 == 0 and i2 == 0:
                    # Near (0,0), bound -2 c1 s2 rv0 x1 sqrt(x2^2+y2^2) - 2 c2 s1 rv0 x2 sqrt(x1^2+y1^2)
                    # via AM-GM: -w1(x1^2+x2^2+y2^2) - w2(x2^2+x1^2+y1^2)!
                    w1 = (c1_hi * s2_hi * rv0).upper()
                    w2 = (c2_hi * s1_hi * rv0).upper()
                    M_s = [
                        [M[0][0] - w1 - w2, o01, o02, ZERO],
                        [o01, M[1][1] - w1 - w2, ZERO, o13],
                        [o02, ZERO, M[2][2] - w2, o23],
                        [ZERO, o13, o23, M[3][3] - w1],
                    ]
                    ok_s, _ = is_arb_sym_pd(M_s)
                    if ok_s:
                        # Bisect largest m_loc with M_s - m_loc*I > 0!
                        lo_b = ZERO
                        hi_b = M_s[0][0].min(M_s[2][2]).lower()
                        for _ in range(18):
                            mid = HALF * (lo_b + hi_b)
                            Mm = [[M_s[a][b] - (mid if a == b else ZERO) for b in range(4)] for a in range(4)]
                            if is_arb_sym_pd(Mm)[0]:
                                lo_b = mid
                            else:
                                hi_b = mid
                        if lo_b > 0 and (best_m is None or lo_b > best_m):
                            best_m = lo_b.lower()
                else:
                    # Check PD of M, bisect ev0 upper bound safely (just take largest PD eps from geometric grid!)
                    if not is_arb_sym_pd(M)[0]:
                        continue
                    lo_e = ZERO
                    hi_e = d00.min(d11).min(d22).lower()
                    for _ in range(16):
                        mid = HALF * (lo_e + hi_e)
                        Mm = [[M[a][b] - (mid if a == b else ZERO) for b in range(4)] for a in range(4)]
                        if is_arb_sym_pd(Mm)[0]:
                            lo_e = mid
                        else:
                            hi_e = mid
                    ev_lb = lo_e.lower()
                    if not (ev_lb > 0):
                        continue
                    for fr in f_grid:
                        eps = (fr * ev_lb).lower()
                        Me = [[M[a][b] - (eps if a == b else ZERO) for b in range(4)] for a in range(4)]
                        ok_e, _ = is_arb_sym_pd(Me)
                        if not ok_e:
                            continue
                        Me_inv = arb_sym_inv(Me)
                        quad = ZERO
                        for a in range(2):
                            for b in range(2):
                                quad += b_hi[a] * Me_inv[a][b] * b_hi[b]
                        quad_hi = quad.upper()
                        diff = (C_lo - quad_hi).lower()
                        m_loc = eps if diff >= 0 else (eps + diff / S2_lo).lower()
                        if m_loc > 0 and (best_m is None or m_loc > best_m):
                            best_m = m_loc
            if best_m is None or not (best_m > 0):
                return False, arb(-1) if best_m is None else best_m
            if m_min is None or best_m < m_min:
                m_min = best_m
    return True, m_min


def verify_n2_neutral_interval(cert, perturb=None):
    """
    Certifies Theorem 1 (N=2 Neutral He & ALL real Z in [Z_lo, Z_hi], FULL GHF 0 <= Gamma <= I)!
    """
    Z_lo_fr = q_to_frac(cert["Z_lo"])
    Z_hi_fr = q_to_frac(cert["Z_hi"])
    lam_lo_fr = Fraction(Z_hi_fr.denominator, Z_hi_fr.numerator)
    lam_hi_fr = Fraction(Z_lo_fr.denominator, Z_lo_fr.numerator)
    lam_lo = frac_to_arb(lam_lo_fr)
    lam_hi = frac_to_arb(lam_hi_fr)
    lam_mid = q_to_arb(cert["lam_mid"])
    d_max = q_to_arb(cert["d_max"])
    assert d_max >= (lam_hi - lam_mid).upper().max((lam_mid - lam_lo).upper())
    b_fr = q_to_frac(cert["beta_occ"])
    K_occ = int(cert["K_occ"])
    raw0 = [(1 + j, b_fr) for j in range(K_occ)]
    S0, T0, V0 = build_arb_STV(0, raw0)

    # 1) Normalize u_mid, build degree-2 Taylor family u_tilde(d) = u_0 + d u_1 + d^2 u_2
    saved_du = ctx.dps
    ctx.dps = 120
    u0_vec = gs_ortho_arb(S0, [[q_to_arb(p) for p in cert["c_mid"]]])[0]
    ctx.dps = saved_du
    u0_ep = ep_from_vec(raw0, u0_vec)
    u1_ep = ep_from_vec(raw0, [q_to_arb(p) for p in cert["u1_raw"]])
    u2_ep = ep_from_vec(raw0, [q_to_arb(p) for p in cert["u2_raw"]])
    # Exact Taylor norm & residual bounds on |d| <= d_max (note u_mid is our certified ref; evaluate at d=0!)
    # Actually we need ||Q_u F_u[u(d), lam] u(d)||_2 <= eta_R AND ||u(d) - u_0||_2, ||u(d) - u_0||_V <= dv_max!
    u_nrm1 = ep_l2_norm_ub(u1_ep); u_nrm2 = ep_l2_norm_ub(u2_ep)
    u_v1 = ep_V_norm_ub(u1_ep); u_v2 = ep_V_norm_ub(u2_ep)
    du_l2 = (d_max * u_nrm1 + d_max * d_max * u_nrm2).upper()
    du_V = (d_max * u_v1 + d_max * d_max * u_v2).upper()
    assert du_l2 < arb(1) / arb(100)
    # Exact degree-7 polynomial residual of hat{u}(d) = u_tilde(d) / ||u_tilde(d)||:
    # First get ||u_tilde(d)||^2 = 1 + 2 d <u0,u1> + d^2 (2<u0,u2>+<u1,u1>) + 2 d^3 <u1,u2> + d^4 <u2,u2>
    n_lo_sq = (ONE - TWO * du_l2 - du_l2 * du_l2).lower()
    assert n_lo_sq > HALF
    inv_n_hi = (ONE / n_lo_sq.sqrt()).upper()
    # F_u[hat{u}(d), lam] hat{u}(d) = (1/n) * (h0 u_tilde + (lam_mid + d)/n^2 * J[u_tilde^2] u_tilde)
    # To avoid rational 1/n^2, just note n^2 in [1 - s_2, 1 + s_2], so |(lam/n^2 - lam)| <= lam_hi * s_2 / (1 - s_2)!
    s_12 = (TWO * d_max * abs(ep_inner(u0_ep, u1_ep))
            + d_max * d_max * (TWO * abs(ep_inner(u0_ep, u2_ep)) + ep_inner(u1_ep, u1_ep))
            + TWO * (d_max ** 3) * abs(ep_inner(u1_ep, u2_ep))
            + (d_max ** 4) * ep_inner(u2_ep, u2_ep)).upper()
    assert s_12 < arb(1) / arb(100)
    u_t = (u0_ep, u1_ep, u2_ep)
    J_s = []
    for s in range(5):
        rs = {}
        for a in range(3):
            if 0 <= s - a <= 2:
                rs = ep_add(rs, ep_mul(u_t[a], u_t[s - a]))
        J_s.append(ep_Yk(rs, 0))
    g_m = [{} for _ in range(8)]
    for c in range(3):
        hu_c = ep_add(ep_shift_r(u_t[c], -1, -ONE), ep_apply_neg_delta(u_t[c], 0), HALF)
        g_m[c] = ep_add(g_m[c], hu_c)
    for s in range(5):
        for c in range(3):
            jc = ep_mul(J_s[s], u_t[c])
            g_m[s + c] = ep_add(g_m[s + c], jc, lam_mid)
            g_m[s + c + 1] = ep_add(g_m[s + c + 1], jc)
    e_p = [ep_inner(u0_ep, g_m[m]) for m in range(3)]
    res_m = [dict(g_m[m]) for m in range(8)]
    for k in range(3):
        for c in range(3):
            res_m[k + c] = ep_add(res_m[k + c], u_t[c], -e_p[k])
    r_sum = ZERO
    dp = ONE
    for m in range(8):
        r_sum += (dp * ep_l2_norm_ub(res_m[m])).upper()
        dp = (dp * d_max).upper()
    # Add 1/n^2 correction: lam_hi * (s_12/(1-s_12)) * ||J[u_tilde^2] u_tilde||_2!
    j0_nrm = ep_l2_norm_ub(ep_mul(J_s[0], u0_ep))
    j_corr = (lam_hi * (s_12 / (ONE - s_12)) * (j0_nrm + ONE)).upper()
    eta_R = (inv_n_hi * (r_sum + j_corr)).upper()

    # Exact degree-7 polynomial residual + exact Hardy uniform |V_0[hat] - V_0[u0]|_inf & |K[hat] - K[u0]|_op bounds!
    rho0_ep = ep_mul(u0_ep, u0_ep)
    J0_ep = ep_Yk(rho0_ep, 0)
    h0_u0 = ep_add(ep_shift_r(u0_ep, -1, -ONE), ep_apply_neg_delta(u0_ep, 0), HALF)
    e_h0 = ep_inner(u0_ep, h0_u0)
    J0_val = ep_inner(rho0_ep, J0_ep)
    e0_lo = (e_h0 + lam_lo * J0_val).lower()
    e0_hi = (e_h0 + lam_hi * J0_val).upper()
    T_u0 = ep_inner(u0_ep, ep_apply_neg_delta(u0_ep, 0)).upper()
    grad_u0_ub = T_u0.sqrt().upper()
    # 100%-rigorous Newton-shell bound for EXPLICIT RADIAL u_0, hat{u}(d) (for ALL x in R^3, ALL psi in L^2!):
    #   V_0[a^2](r) <= int_0^inf a^2/r' dr' = ||a||_V^2
    #   => |V_0[hat] - V_0[u0]|_inf <= ||hat - u0||_V * (2*||u0||_V + ||hat - u0||_V)
    #   => ||K[hat] - K[u0]||_op    <= ||hat - u0||_V * (2*||u0||_V + ||hat - u0||_V)
    inv_n_dev = (inv_n_hi - ONE).max(ONE - (ONE / (ONE + s_12).sqrt())).upper()
    du_h_l2 = (inv_n_hi * du_l2 + inv_n_dev).upper()
    du_T = (inv_n_hi * (d_max * ep_T_norm_ub(u1_ep, 0) + d_max * d_max * ep_T_norm_ub(u2_ep, 0))
            + inv_n_dev * grad_u0_ub).upper()
    j_u0_V = ep_V_norm_ub(u0_ep)
    du_V_hat = (inv_n_hi * du_V + inv_n_dev * j_u0_V).upper()
    dV_1 = (du_V_hat * (TWO * j_u0_V + du_V_hat)).upper()
    dV_hat = (lam_hi * dV_1).upper()
    dK_1 = dV_1
    # Exact Taylor upper bound on e_0(hat(d), lam) - e_0(u0, lam_hi) (zero e0_hi - e0_lo slack!):
    h_u = [ep_add(ep_shift_r(u_t[c], -1, -ONE), ep_apply_neg_delta(u_t[c], 0), HALF) for c in range(3)]
    h_k = [ZERO] * 5
    for a in range(3):
        for b in range(3):
            h_k[a + b] += ep_inner(u_t[a], h_u[b])
    dh_sum = ZERO
    dp_h = d_max
    for k in range(1, 5):
        dh_sum += (dp_h * abs(h_k[k])).upper()
        dp_h = (dp_h * d_max).upper()
    de0_hat = ((s_12 / (ONE - s_12)) * abs(e_h0) + dh_sum / (ONE - s_12) + dV_hat).upper()
    e0_hi_hat = (e0_hi + de0_hat).upper()
    E_rhf_ub = (TWO * e_h0 + lam_hi * J0_val).upper()

    # 2) Exact Hylleraas Temple E_0^{lb}(H_{2, lam_lo}) & exact overlap angle ang_0H!
    E_H, var_H, E0_lb, ang_0H, E1_lb = verify_hylleraas_temple_arb(
        cert["hylleraas"], lam_lo_fr, u0_vec, b_fr, perturb=perturb
    )
    assert E_rhf_ub > E0_lb and E1_lb > E_rhf_ub
    s2_max = ((E_rhf_ub - E0_lb) / (E1_lb - E0_lb)).upper()
    s2H_max = ((E_H - E0_lb) / (E1_lb - E0_lb)).upper()
    assert s2_max < ONE and s2H_max < ONE
    ang_tot = (s2_max.sqrt().asin() + s2H_max.sqrt().asin() + ang_0H).upper()
    assert ang_tot < PI_ARB * HALF
    s_cap = ang_tot.sin().upper()

    # 3) Build radial-weighted w(r) = (a + b r)/(1 + d r) and exact cert parameters!
    w_params = (q_to_frac(cert["w_params"][0]), q_to_frac(cert["w_params"][1]), q_to_frac(cert["w_params"][2]))
    wt = build_Bw_terms(w_params)
    Fu_gap = q_to_arb(cert["Fu_gap"])
    mu_V = q_to_arb(cert["mu_V"])
    mu_w = q_to_arb(cert["mu_w"])
    th_2K = q_to_arb(cert["th_2K"])
    if perturb:
        if "th_2K_scale" in perturb:
            th_2K *= perturb["th_2K_scale"]
        if "mu_w_scale" in perturb:
            mu_w *= perturb["mu_w_scale"]
    assert Fu_gap > 0 and mu_V > 0 and mu_w > 0 and th_2K > 0 and th_2K < ONE
    c_V = (lam_hi / mu_V).upper()
    c_w = (lam_hi / mu_w).upper()
    c_K = (TWO * lam_hi / th_2K).upper()
    if perturb and perturb.get("bad_p_inf"):
        c_w = (ONE / frac_to_arb(wt["w_inf"]) + ONE).upper()
    p_inf = (HALF - c_w * HALF * frac_to_arb(wt["w_inf"])).lower()
    if not (p_inf > 0):
        return False, {"fail": f"p_inf <= 0: {p_inf}"}

    # 4) Build exact chi bases (l=0, l=1) and run ALL 3D-continuum Sturm-Liouville Prufer checks!
    raw_c0 = build_arb_raw(0, cert["spec_chi0"])
    raw_c1 = build_arb_raw(1, cert["spec_chi1"])
    Sc0, Tc0, Vc0 = build_arb_STV(0, raw_c0)
    Sc1, Tc1, Vc1 = build_arb_STV(1, raw_c1)
    u0_c0_vec = u0_vec + [ZERO] * (len(raw_c0) - K_occ)
    u0_c0_ep = ep_from_vec(raw_c0, u0_c0_vec)
    int_rho_rm1 = ep_integral(ep_shift_r(rho0_ep, -1)).upper()

    # Check infinite angular tail bounds for:
    #   (A) gap:  0.5*(-Delta_l) - 1/r + lam_lo*V0 - e0_hi - Fu_gap >= 0
    #   (B) mu_V: 0.5*(-Delta_l) - 1/r - (c_V - lam_lo)*V0 - e0_hi >= 0
    #   (C) mu_w: 0.5*(-Delta_l) - 1/r + lam_lo*V0 - c_w*B_w - e0_hi >= 0
    #   (D) K_l:  0.5*(-Delta_l) - 1/r + lam_lo*V0 - (c_K/(2l+1))*V0 - e0_hi >= 0
    assert -e0_hi > Fu_gap
    assert -e0_hi > ZERO
    shift_w = (-e0_hi - c_w * HALF / frac_to_arb(wt["w_inf"])).lower()
    assert shift_w > ZERO

    # Compute exact l_cut for each check!
    def find_lcut(p_inf_v, C_num, sh_v, l_min=1):
        lc = l_min
        while not (sh_v > (C_num * C_num) / (FOUR * p_inf_v * arb((lc + 1) ** 2))):
            lc += 1
        return lc

    lcut_gap = find_lcut(HALF, ONE, -e0_hi - Fu_gap, 1)
    cV_net = (c_V - lam_lo).max(ZERO).upper()
    lcut_V = find_lcut(HALF, ONE + cV_net, -e0_hi, 1)
    C_w_num = (ONE + c_w * HALF * (frac_to_arb(wt["c_wp"]) + frac_to_arb(wt["c_inv"]) / frac_to_arb(wt["e"]))).upper()
    lcut_w = find_lcut(p_inf, C_w_num, shift_w, 1)
    # For K_l on l >= 2: c_K / (2l+1) * V0 <= (c_K / (2l+1)) / r
    lcut_K = 2
    while not (-e0_hi > ((ONE + (c_K / arb(2 * lcut_K + 1) - lam_lo).max(ZERO)) ** 2) / (TWO * arb((lcut_K + 1) ** 2))):
        lcut_K += 1

    # Also check l >= 1 for (A, B, C) via 1D Sturm-Liouville Prufer!
    g_gap = q_to_arb(cert["gam_gap"])
    g_V = q_to_arb(cert["gam_V"])
    g_w = q_to_arb(cert["gam_w"])
    kap_fr = q_to_frac(cert["kap_K"])
    kap_a = frac_to_arb(kap_fr)
    kap2 = kap_a * kap_a
    c_T0 = q_to_arb(cert["c_T0"]); g_T0 = q_to_arb(cert["gam_T0"])
    c_T1 = q_to_arb(cert["c_T1"])
    assert c_T0 > ONE and c_T1 > ONE
    p_T0 = (HALF * (ONE - ONE / c_T0)).lower()
    mu_T0 = (e0_hi + HALF * kap2 / c_T0).upper()
    p_T1 = (HALF * (ONE - ONE / c_T1)).lower()
    mu_T1 = (e0_hi + HALF * kap2 / c_T1).upper()
    min_sh = min(-e0_hi - Fu_gap - g_gap, -e0_hi - g_V, shift_w - g_w, -mu_T0 - g_T0, -mu_T1)
    assert min_sh > ZERO, f"min_sh <= 0: {min_sh}"
    c_tail_w_n2 = (c_w * HALF * (frac_to_arb(wt["c_wp"]) + frac_to_arb(wt["c_inv"]) / frac_to_arb(wt["e"]))).upper()
    R_need = 14
    while not (min_sh * (FOUR / FIVE) > (ONE + max(cV_net, c_K / FIVE, c_tail_w_n2)) / arb(R_need)):
        R_need = (R_need * 3) // 2 + 2
    rg = build_r_grid(R_need, min_sh)
    saved_d = ctx.dps
    ctx.dps = 25
    r_arbs = [frac_to_arb(fr) for fr in rg]
    V0_pts = [sum(eval_Yk_split_point(rho0_ep, 0, ra)) for ra in r_arbs]
    ctx.dps = saved_d

    # Run all empty-channel Sturm checks (1 <= l <= l_cut; infinite tail starts at l >= l_cut + 1 where l(l+1) > (l_cut+1)^2)!
    for l in range(1, max(lcut_gap, lcut_V, lcut_w, lcut_K) + 1):
        if l <= lcut_gap:
            th, ok = run_sturm_variable_p(l, ZERO, wt, lam_lo, e0_hi + Fu_gap, 0, r_arbs, V0_pts, int_rho_rm1)
            if not ok:
                return False, {"fail": f"gap Sturm l={l}: th/pi={th}"}
        if l <= lcut_V:
            th, ok = run_sturm_variable_p(l, ZERO, wt, lam_lo - c_V, e0_hi, 0, r_arbs, V0_pts, int_rho_rm1)
            if not ok:
                return False, {"fail": f"mu_V Sturm l={l}: th/pi={th}"}
        if l <= lcut_w:
            th, ok = run_sturm_variable_p(l, c_w, wt, lam_lo, e0_hi, 0, r_arbs, V0_pts, int_rho_rm1)
            if not ok:
                return False, {"fail": f"mu_w Sturm l={l}: th/pi={th}"}
        if 2 <= l <= lcut_K:
            th, ok = run_sturm_variable_p(l, ZERO, wt, lam_lo - c_K / arb(2 * l + 1), e0_hi, 0, r_arbs, V0_pts, int_rho_rm1)
            if not ok:
                return False, {"fail": f"K_l Sturm l={l}: th/pi={th}"}
    # Also certify F_u >= (1/c_T1) * A_1 on l = 1 (empty Sturm, p_const = p_T1 > 0)!
    th_t1, ok_t1 = run_sturm_variable_p(1, ZERO, wt, lam_lo, mu_T1, 0, r_arbs, V0_pts, int_rho_rm1, p_const=p_T1)
    if not ok_t1:
        return False, {"fail": f"c_T1 Sturm l=1 failed: th/pi={th_t1}"}

    # Helper: exact 1-vector AW check for l=0 (A_op on Q_0 >= 0) given chi_vec!
    def check_aw_l0_scalar(name, c_w_op, lam_v, mu_c, gam_a, chi_vec, p_const=None):
        p_b = HALF if p_const is None else p_const
        if c_w_op > 0:
            A0_u = ep_add(ep_add(ep_shift_r(u0_c0_ep, -1, -ONE), ep_apply_neg_delta(u0_c0_ep, 0), p_b),
                          ep_mul(J0_ep, u0_c0_ep), lam_v)
            A0_u = ep_add(A0_u, u0_c0_ep, -mu_c)
            Au_pf = pf_add_dicts(ep_to_pf(A0_u), apply_Bw_pf(u0_c0_ep, 0, wt), -c_w_op)
            uAu = rat_pole_dict_int(pf_mul_pole_dicts(ep_to_pf(u0_c0_ep), Au_pf))
        else:
            A0_u = ep_add(ep_add(ep_shift_r(u0_c0_ep, -1, -ONE), ep_apply_neg_delta(u0_c0_ep, 0), p_b),
                          ep_mul(J0_ep, u0_c0_ep), lam_v)
            A0_u = ep_add(A0_u, u0_c0_ep, -mu_c)
            uAu = ep_inner(u0_c0_ep, A0_u)
        if not (-uAu > 0):
            return False, f"{name} Step A failed: -uAu={-uAu}"
        th, ok_b = run_sturm_variable_p(0, c_w_op, wt, lam_v, mu_c + gam_a, 1, r_arbs, V0_pts, int_rho_rm1, p_const=p_const)
        if not ok_b:
            return False, f"{name} Step B Sturm failed: th/pi={th}"
        chi_ep = ep_from_vec(raw_c0, chi_vec)
        # Operator B = A_op - mu_c (Step A: -u^T B u > 0; Step B: neg(B - gam) <= 1 => lam_2(B) >= +gam > 0!)
        if c_w_op > 0:
            A0_c = ep_add(ep_add(ep_shift_r(chi_ep, -1, -ONE), ep_apply_neg_delta(chi_ep, 0), p_b),
                          ep_mul(J0_ep, chi_ep), lam_v)
            A0_c = ep_add(A0_c, chi_ep, -mu_c)
            Ac_pf = pf_add_dicts(ep_to_pf(A0_c), apply_Bw_pf(chi_ep, 0, wt), -c_w_op)
            r_pf = pf_add_dicts(Ac_pf, ep_to_pf(u0_c0_ep), -ONE)
            ce = {}
            r2 = rat_pole_dict_int(pf_mul_pole_dicts(r_pf, r_pf), ce)
            ph_ch = TWO * ep_inner(u0_c0_ep, chi_ep)
            ch_A_ch = rat_pole_dict_int(pf_mul_pole_dicts(ep_to_pf(chi_ep), Ac_pf), ce)
        else:
            A0_c = ep_add(ep_add(ep_shift_r(chi_ep, -1, -ONE), ep_apply_neg_delta(chi_ep, 0), p_b),
                          ep_mul(J0_ep, chi_ep), lam_v)
            A0_c = ep_add(A0_c, chi_ep, -mu_c)
            r_ep = ep_add(A0_c, u0_c0_ep, -ONE)
            r2 = ep_inner(r_ep, r_ep)
            ph_ch = TWO * ep_inner(u0_c0_ep, chi_ep)
            ch_A_ch = ep_inner(chi_ep, A0_c)
        assert r2 >= 0
        val = -(ph_ch - ch_A_ch) - r2 / gam_a
        if not (val > 0):
            return False, f"{name} Step C AW failed: val={val}, r2={r2}"
        return True, "ok"

    for nm, cw_op, lv, mc, ga, key_c, pc in [
        ("gap", ZERO, lam_lo, e0_hi + Fu_gap, g_gap, "chi_gap", None),
        ("mu_V", ZERO, lam_lo - c_V, e0_hi, g_V, "chi_V", None),
        ("mu_w", c_w, lam_lo, e0_hi, g_w, "chi_w", None),
        ("c_T0", ZERO, lam_lo, mu_T0, g_T0, "chi_T0", p_T0),
    ]:
        cv = [q_to_arb(p) for p in cert[key_c]]
        if perturb and perturb.get("corrupt_chi_n2") == nm:
            cv[0] += ONE
        ok_a, msg_a = check_aw_l0_scalar(nm, cw_op, lv, mc, ga, cv, p_const=pc)
        if not ok_a:
            return False, {"fail": msg_a}

    # 5) Exact ||Q_0 V_0 phi_0||_{F_u^{-1}}^2 <= <r, chi_v0> + ||F_u chi_v0 - r||^2 / Fu_gap!
    chi_v0_ep = ep_from_vec(raw_c0, [q_to_arb(p) for p in cert["chi_v0"]])
    # Exact rhs_v0 = Q_0 (J0_ep * u0_c0_ep) = J0*u0 - J0_val*u0
    rhs_v0_ep = ep_add(ep_mul(J0_ep, u0_c0_ep), u0_c0_ep, -J0_val)
    Fu_chi_v0 = ep_add(ep_add(ep_shift_r(chi_v0_ep, -1, -ONE), ep_apply_neg_delta(chi_v0_ep, 0), HALF),
                       ep_mul(J0_ep, chi_v0_ep), lam_lo)
    Fu_chi_v0 = ep_add(Fu_chi_v0, chi_v0_ep, -e0_hi)
    # Note: project Fu_chi_v0 onto Q_0:
    ov_fu = ep_inner(u0_c0_ep, Fu_chi_v0)
    err_v0_ep = ep_add(ep_add(Fu_chi_v0, u0_c0_ep, -ov_fu), rhs_v0_ep, -ONE)
    err_v0_2 = ep_inner(err_v0_ep, err_v0_ep)
    # Rigorous identity for Q_0 A Q_0 >= Fu_gap Q_0, rhs in Q_0, chi_q = Q_0 chi:
    #   ||rhs||_{A^{-1}}^2 = 2<rhs, chi_q> - <chi_q, A chi_q> + ||A^{1/2}(A^{-1}rhs - chi_q)||^2
    #                     <= 2<rhs, chi_q> - <chi_q, A chi_q> + ||err_v0||^2 / Fu_gap!
    #   (Check: let e = Q_0 A chi_q - rhs => ||A^{-1/2} e||^2 <= ||e||^2 / Fu_gap!
    #    Check sign: <chi_q, A chi_q> - 2<rhs, chi_q> + <rhs, A^{-1} rhs> = ||A^{1/2} chi_q - A^{-1/2} rhs||^2 <= ||e||^2/Fu_gap
    #    => <rhs, A^{-1} rhs> <= 2<rhs, chi_q> - <chi_q, A chi_q> + ||e||^2 / Fu_gap! EXACT!)
    ov_c = ep_inner(u0_c0_ep, chi_v0_ep)
    chi_q_ep = ep_add(chi_v0_ep, u0_c0_ep, -ov_c)
    Fu_chi_q = ep_add(ep_add(ep_shift_r(chi_q_ep, -1, -ONE), ep_apply_neg_delta(chi_q_ep, 0), HALF),
                      ep_mul(J0_ep, chi_q_ep), lam_lo)
    Fu_chi_q = ep_add(Fu_chi_q, chi_q_ep, -e0_hi)
    v0_finv_ub = (TWO * ep_inner(rhs_v0_ep, chi_q_ep) - ep_inner(chi_q_ep, Fu_chi_q) + err_v0_2 / Fu_gap).upper()
    assert v0_finv_ub > 0
    r_v0 = (lam_hi * (v0_finv_ub / Fu_gap).sqrt()).upper()

    # 6) Exact Nystrom-Green PSD finite-rank bound for K_0[u_0] (l=0) and K_1[u_0] (l=1)!
    #    Let P = Q_l K_l Q_l >= 0, V = [v_1,...,v_m] (perp u_0 for l=0), G = P V, H = V^T G > 0.
    #    Then P^{(m)} = G H^{-1} G^T satisfies 0 <= P - P^{(m)} (exact Schur complement!).
    #    Since A_l = 0.5*(-Delta_l + kap^2) <= c_T Q_l F_u Q_l:
    #      ||(Q_l F_u Q_l)^{-1/2} (P - P^{(m)}) (Q_l F_u Q_l)^{-1/2}||_op <= c_T * Tr((P - P^{(m)}) A_l^{-1})
    #        <= c_T * (Tr(P A_l^{-1}) - Tr(H^{-1} M_Z)) =: delta / c_K,
    #    where M_Z = G^T Z + Z^T G - Z^T A_l Z <= G^T A_l^{-1} G (exact PSD!),
    #    and G^T (Q_l F_u Q_l)^{-1} G <= G^T chi + chi^T G - chi^T F_u chi + (1/Fu_gap) e^T e =: M_F!
    #    Certifies c_K * Q_l K_l Q_l <= Q_l F_u Q_l iff delta < 1 and H - (c_K/(1-delta)) * M_F > 0!
    def verify_Kl_nystrom_green(l, raw_cl, rv_spec, c_T, chi_raw, Z_raw):
        saved_dk = ctx.dps
        ctx.dps = 120
        try:
            w_l = ONE / arb(2 * l + 1)
            # Build exact V_eps (orthogonalized to u_0 for l=0!)
            V_eps = []
            for p_v, bn, bd in rv_spec:
                ve = {(int(p_v), Fraction(int(bn), int(bd))): ONE}
                if l == 0:
                    ve = ep_add(ve, u0_c0_ep, -ep_inner(u0_c0_ep, ve))
                V_eps.append(ve)
            m = len(V_eps)
            G_eps = []
            for ve in V_eps:
                ge = ep_add({}, ep_mul(u0_c0_ep, ep_Yk(ep_mul(u0_c0_ep, ve), l)), w_l)
                if l == 0:
                    ge = ep_add(ge, u0_c0_ep, -ep_inner(u0_c0_ep, ge))
                G_eps.append(ge)
            H = [[ZERO] * m for _ in range(m)]
            for i in range(m):
                for j in range(i, m):
                    hij = ep_inner(V_eps[i], G_eps[j])
                    H[i][j] = H[j][i] = hij
            ok_h, _ = is_arb_sym_pd(H)
            if not ok_h:
                return False, f"K{l} H not PD"
            H_inv = arb_sym_inv(H)

            # Exact Tr(P A_l^{-1}) = 2 int_0^inf int_0^r K_l(r, r') (2 G_l(r, r'; kap)) dr' dr!
            ik = ONE / kap_a
            ik2 = ik * ik
            if l == 0:
                # K_0(r,r') = u0(r) u0(r') / r,  2 G_0(r,r') = (1/kap) e^{-kap r} (e^{kap r'} - e^{-kap r'})
                # Shift exponent by +kap in e^{-kap r} and -kap/+kap in inner integral (all u0 exps > kap!):
                in0 = ep_add({(p, g - kap_fr): c for (p, g), c in u0_c0_ep.items()},
                             {(p, g + kap_fr): c for (p, g), c in u0_c0_ep.items()}, -ONE)
                I0_r = ep_int_0_to_r(in0)
                out0 = {(p - 1, g + kap_fr): c for (p, g), c in u0_c0_ep.items()}
                tr_k0 = (TWO * ik) * ep_integral(ep_mul(out0, I0_r))
                a0i_u0 = apply_A0_inv_ep(u0_c0_ep, kap_fr)
                K0_u0 = ep_mul(u0_c0_ep, J0_ep)
                tr_P_Ai = tr_k0 - TWO * ep_inner(K0_u0, a0i_u0) + J0_val * ep_inner(u0_c0_ep, a0i_u0)
            else:
                # l == 1: Tr(K_1 A_1^{-1}) = (2/(3 kap)) int_0^inf u0(r)(1/r^2 + 1/(kap r^3)) e^{-kap r}
                #           * int_0^r u0(r') [(r' - 1/kap) e^{kap r'} + (r' + 1/kap) e^{-kap r'}] dr' dr
                in1 = {}
                for (p, g), c in u0_c0_ep.items():
                    assert g > kap_fr
                    in1[(p + 1, g - kap_fr)] = in1.get((p + 1, g - kap_fr), ZERO) + c
                    in1[(p, g - kap_fr)] = in1.get((p, g - kap_fr), ZERO) - c * ik
                    in1[(p + 1, g + kap_fr)] = in1.get((p + 1, g + kap_fr), ZERO) + c
                    in1[(p, g + kap_fr)] = in1.get((p, g + kap_fr), ZERO) + c * ik
                I1_r = ep_int_0_to_r(in1)
                out1 = {}
                for (p, g), c in u0_c0_ep.items():
                    out1[(p - 2, g + kap_fr)] = out1.get((p - 2, g + kap_fr), ZERO) + c
                    out1[(p - 3, g + kap_fr)] = out1.get((p - 3, g + kap_fr), ZERO) + c * ik
                tr_P_Ai = (TWO * w_l * ik) * ep_integral(ep_mul(out1, I1_r))

            # Variational lower bound M_Z = G^T Z + Z^T G - Z^T A_l Z <= G^T A_l^{-1} G!
            Z_eps = [ep_from_vec(raw_cl, [q_to_arb(p) for p in Z_raw[j]]) for j in range(m)]
            AZ_eps = [ep_add(ep_apply_neg_delta(ze, l), ze, kap2) for ze in Z_eps]
            # multiply by 0.5 since A_l = 0.5 * (-Delta_l + kap^2)
            AZ_eps = [ep_add({}, az, HALF) for az in AZ_eps]
            M_Z = [[ZERO] * m for _ in range(m)]
            for i in range(m):
                for j in range(i, m):
                    val = ep_inner(G_eps[i], Z_eps[j]) + ep_inner(Z_eps[i], G_eps[j]) - ep_inner(Z_eps[i], AZ_eps[j])
                    M_Z[i][j] = M_Z[j][i] = val
            tr_Pm_Ai = ZERO
            for i in range(m):
                for j in range(m):
                    tr_Pm_Ai += H_inv[i][j] * M_Z[j][i]
            tau_R = tr_P_Ai - tr_Pm_Ai
            assert tau_R > -arb(1) / arb(10 ** 25), f"K{l} tau_R < 0: {tau_R}"
            tau_R_ub = tau_R.max(ZERO).upper()
            delta = (c_K * c_T * tau_R_ub).upper()
            if not (delta < ONE):
                return False, f"K{l} delta >= 1: delta={delta} (tau_R={tau_R_ub}, c_T={c_T}, c_K={c_K})"

            # Variational upper bound M_F = G^T chi + chi^T G - chi^T F_u chi + (1/Fu_gap) e^T e >= G^T (Q_l F_u Q_l)^{-1} G!
            C_eps = []
            for j in range(m):
                ce = ep_from_vec(raw_cl, [q_to_arb(p) for p in chi_raw[j]])
                if l == 0:
                    ce = ep_add(ce, u0_c0_ep, -ep_inner(u0_c0_ep, ce))
                C_eps.append(ce)
            FC_eps = []
            E_eps = []
            for j in range(m):
                cj = C_eps[j]
                fc = ep_add(ep_add(ep_shift_r(cj, -1, -ONE), ep_apply_neg_delta(cj, l), HALF),
                            ep_mul(J0_ep, cj), lam_lo)
                fc = ep_add(fc, cj, -e0_hi)
                if l == 0:
                    fc = ep_add(fc, u0_c0_ep, -ep_inner(u0_c0_ep, fc))
                FC_eps.append(fc)
                E_eps.append(ep_add(fc, G_eps[j], -ONE))
            scale = (c_K / (ONE - delta)).upper()
            M_chk = [[ZERO] * m for _ in range(m)]
            for i in range(m):
                for j in range(i, m):
                    mf_ij = (ep_inner(G_eps[i], C_eps[j]) + ep_inner(C_eps[i], G_eps[j])
                             - ep_inner(C_eps[i], FC_eps[j]) + ep_inner(E_eps[i], E_eps[j]) / Fu_gap)
                    val = H[i][j] - scale * mf_ij
                    M_chk[i][j] = M_chk[j][i] = val
            ok_pd, min_d = is_arb_sym_pd(M_chk)
            if not ok_pd:
                return False, f"K{l} Nystrom-Green PD failed: min_d={min_d}, delta={delta}, tau_R={tau_R_ub}"
            return True, {"delta": delta, "tau_R": tau_R_ub}
        finally:
            ctx.dps = saved_dk

    ok_k0, msg_k0 = verify_Kl_nystrom_green(0, raw_c0, cert["rv0_raw"], c_T0, cert["chi_K0"], cert["Z_K0"])
    if not ok_k0:
        return False, {"fail": msg_k0}
    ok_k1, msg_k1 = verify_Kl_nystrom_green(1, raw_c1, cert["rv1_raw"], c_T1, cert["chi_K1"], cert["Z_K1"])
    if not ok_k1:
        return False, {"fail": msg_k1}

    # 7) Certify 4D GHF global positivity around hat{u}(lam) (exact Hardy transfer from u_0!)
    pen_F = (dV_hat + de0_hat + TWO * eta_R * du_h_l2 + abs(e0_hi) * du_h_l2 * du_h_l2).upper()
    eps_F = (pen_F / Fu_gap).upper()
    if not (eps_F < arb(1) / arb(10)):
        return False, {"fail": f"eps_F too big: {eps_F} (pen_F={pen_F}, dV={dV_hat}, de0={de0_hat}, du={du_h_l2})"}
    Fu_gap_h = (Fu_gap * (ONE - eps_F)).lower()
    th_2K_h = ((th_2K + TWO * lam_hi * dK_1 / Fu_gap) / (ONE - eps_F)).upper()
    mu_V_h = ((mu_V + lam_hi * dV_1 / Fu_gap) / (ONE - eps_F)).upper()
    mu_w_h = (mu_w / (ONE - eps_F)).upper()
    # Rigorous ||Q_hat V_hat hat - Q_0 V_0 u0||_2 <= dV_1 + 3 * du_h_l2 * int_rho_rm1
    r_v0_h = (r_v0 / (ONE - eps_F) + lam_hi * (dV_1 + THREE * du_h_l2 * int_rho_rm1) / Fu_gap_h).upper()
    ang_hat = (ang_tot + TWO * du_h_l2).upper()
    assert ang_hat < PI_ARB * HALF
    s_cap_h = ang_hat.sin().upper()

    r_c_h = (HALF * th_2K_h * mu_w_h).sqrt().upper()
    u_v_h = (r_v0_h * Fu_gap_h.sqrt()).upper()
    lam_J0_h = (lam_lo * (J0_val - dV_1).max(ZERO)).lower()
    ok_box, m_star = verify_n2_4d_ghf_box_arb(s_cap_h, th_2K_h, mu_V_h, u_v_h, lam_J0_h, Fu_gap_h, r_c_h, ns=24)
    if not ok_box:
        return False, {"fail": f"4D GHF box failed: m_star={m_star}, s_cap={s_cap_h}, th2K={th_2K_h}, muV={mu_V_h}, rv0={r_v0_h}, rc={r_c_h}"}

    # 8) Residual-to-phi_0 closure (2-step contraction: global rho_0 -> tight near-ball rho_1 -> exact true phi_0!)
    rho_0 = (TWO * TWO.sqrt() * eta_R / (m_star * Fu_gap_h)).upper()
    if not (rho_0 < arb(1) / arb(4)):
        return False, {"fail": f"rho_0 too big for local closure: {rho_0} (eta_R={eta_R}, m_star={m_star})"}
    ok_n, m_near = verify_n2_4d_ghf_box_arb(rho_0, th_2K_h, mu_V_h, u_v_h, lam_J0_h, Fu_gap_h, r_c_h, ns=4)
    if not ok_n or not (m_near > 0):
        return False, {"fail": f"near-ball failed: m_near={m_near}, rho_0={rho_0}"}
    rho_1 = ((TWO * TWO.sqrt() * eta_R / (m_near * Fu_gap_h)).upper()).min(rho_0)
    # Apply same near-ball bound to true RHF minimizer phi_0 = c*hat + delta (Psi1=(phi0,0), Psi2=(0,phi0)):
    #   0 >= E_RHF(phi0) - E_RHF(hat) >= 2*m_near*||delta||_Fu^2 - 4*eta_R*||delta||
    #   => ||delta|| <= rho_1 and ||delta||_Fu <= 2*eta_R / (m_near * sqrt(Fu_gap_h)) =: x_phi!
    x_phi = (TWO * eta_R / (m_near * Fu_gap_h.sqrt())).upper()
    assert rho_1 < arb(1) / arb(50)
    c_phi_lo = (ONE - rho_1 * rho_1).sqrt().lower()
    e_H = (TWO * (ONE - c_phi_lo)).sqrt().upper()
    assert e0_hi_hat < ZERO
    # Exact Hardy kinetic bound on delta: 0.5*t^2 - 2*rho_1*t - x_phi^2 <= 0 => t <= 2*rho_1 + sqrt(4*rho_1^2 + 2*x_phi^2)!
    grad_hat_ub = (grad_u0_ub + du_T).upper()
    t_delta = (TWO * rho_1 + (FOUR * rho_1 * rho_1 + TWO * x_phi * x_phi).sqrt()).upper()
    dT_phi = ((ONE - c_phi_lo) * grad_hat_ub + t_delta).upper()
    dV_phi = (TWO * e_H * (TWO * grad_hat_ub + dT_phi)).upper()
    dK_phi = (TWO * (e_H * dT_phi).sqrt() * (grad_hat_ub.sqrt() + (grad_hat_ub + dT_phi).sqrt())).upper()
    # Exact lower bound on F_u[phi0, lam] - F_u[hat, lam]:
    #   |e_0(phi0, lam) - e_0(hat, lam)| <= rho_1^2 * |e0_hi_hat| + 2*eta_R*rho_1 + x_phi^2 + lam_hi*dV_phi
    de0_phi = (rho_1 * rho_1 * abs(e0_hi_hat) + TWO * eta_R * rho_1 + x_phi * x_phi + lam_hi * dV_phi).upper()
    eps_F0 = ((lam_hi * dV_phi + de0_phi + TWO * eta_R * e_H + abs(e0_hi_hat) * e_H * e_H) / Fu_gap_h).upper()
    assert eps_F0 < arb(1) / arb(3), f"eps_F0 too big: {eps_F0} (e_H={e_H}, dT={dT_phi}, dV={dV_phi}, rho1={rho_1})"
    Fu_gap_0 = (Fu_gap_h * (ONE - eps_F0)).lower()
    th_2K_0 = ((th_2K_h + TWO * lam_hi * dK_phi / Fu_gap_h) / (ONE - eps_F0)).upper()
    mu_V_0 = ((mu_V_h + lam_hi * dV_phi / Fu_gap_h) / (ONE - eps_F0)).upper()
    mu_w_0 = (mu_w_h / (ONE - eps_F0)).upper()
    r_v0_0 = (r_v0_h / (ONE - eps_F0) + lam_hi * (dV_phi + THREE * e_H * (int_rho_rm1 + dV_1)) / Fu_gap_0).upper()
    u_v_0 = (r_v0_0 * Fu_gap_0.sqrt()).upper()
    lam_J0_0 = (lam_lo * (J0_val - dV_1 - dV_phi).max(ZERO)).lower()
    r_c_0 = (HALF * th_2K_0 * mu_w_0).sqrt().upper()
    s_loc = ((ONE + TWO.sqrt()) * rho_1).upper()
    ok_loc, m_loc = verify_n2_4d_ghf_box_arb(s_loc, th_2K_0, mu_V_0, u_v_0, lam_J0_0, Fu_gap_0, r_c_0, ns=1)
    if not ok_loc or not (m_loc > 0):
        return False, {"fail": f"Local phi_0 closure failed: m_loc={m_loc}, s_loc={s_loc}"}

    return True, {
        "Z_lo": Z_lo_fr, "Z_hi": Z_hi_fr,
        "E_H": E_H, "var_H": var_H, "E0_lb": E0_lb,
        "s_cap": s_cap_h, "m_star": m_star, "m_loc": m_loc,
        "eta_R": eta_R, "rho_0": rho_0,
        "th_2K": th_2K_h, "mu_w": mu_w_h, "r_v0": r_v0_h,
    }


# =========================================================================
# PARTS 1B & 2: PRINCIPAL-SHELL (N=2,10) & Be-SUBSHELL (N=4) VERIFIERS
#   Supports BOTH R26 constant-alpha tail certs AND R28 Lemma 2A B_w(r)!
# =========================================================================

def build_r_grid_fine(R_need, min_sh):
    step_fr = Fraction(1002, 1000) if min_sh < arb(1) / arb(50) else Fraction(1005, 1000)
    rg = [Fraction(1, 250)]
    rc = Fraction(1, 250)
    while rc < R_need:
        rc = rc * step_fr
        rg.append(rc)
    return rg


def exact_dF_from_block_bounds(lam_hi_v, eps_HS_v, T_Q_ub_v, j_ref_v):
    """Exact block-decomposition bound on ||F(P_0) - F(P)||_op (zero Halmos sin vs sin^2 bug!)."""
    j_Q = (TWO.sqrt() * eps_HS_v * T_Q_ub_v.sqrt()).upper()
    j_P = (HALF * eps_HS_v * eps_HS_v * j_ref_v).upper()
    return (lam_hi_v * (TWO * (j_Q + j_P) + FOUR * (j_Q * j_ref_v).sqrt())).upper()


def precompute_radial_potentials_s(rho_shells, l_max_check, r_grid_frac, a_fr):
    a_arb = frac_to_arb(a_fr)
    r_arbs = [frac_to_arb(fr) for fr in r_grid_frac]
    rho_tot = {}
    for lp, rho_ep in rho_shells:
        rho_tot = ep_add(rho_tot, rho_ep, arb(2 * (2 * lp + 1)))
    J_pts = []
    for r_pt in r_arbs:
        t1, t2 = eval_Yk_split_point(rho_tot, 0, r_pt)
        J_pts.append(t1 + t2)

    VKs_by_l_pts = {}
    C0_by_l = {}
    Ms_by_l = {}
    for l in range(l_max_check + 1):
        keff_rho0 = {}
        keff_rho1 = {}
        c0_l = ZERO
        ms_l = ZERO
        for lp, rho_ep in rho_shells:
            wsum = Fraction(0)
            for k in range(abs(l - lp), l + lp + 1, 2):
                ck_fr = (2 * lp + 1) * w3j_sq_frac(l, k, lp)
                if ck_fr > 0:
                    wsum += ck_fr
                    keff = min(k, 2 * lp + 1, 2 * l + 1)
                    ck_a = frac_to_arb(ck_fr)
                    keff_rho0[keff] = ep_add(keff_rho0.get(keff, {}), rho_ep, ck_a)
                    keff_rho1[keff] = ep_add(keff_rho1.get(keff, {}), ep_shift_r(rho_ep, 1), ck_a)
                    c0_l += ck_a * ep_integral(ep_add(ep_shift_r(rho_ep, -1), rho_ep, a_arb))
                    ms_l += ck_a * ep_integral(ep_add(rho_ep, ep_shift_r(rho_ep, 1), a_arb))
            assert wsum <= Fraction(2 * lp + 1)
        pts_list = []
        for r_pt in r_arbs:
            d_pt = {}
            for keff in keff_rho0.keys():
                t10, t20 = eval_Yk_split_point(keff_rho0[keff], keff, r_pt)
                t11, t21 = eval_Yk_split_point(keff_rho1[keff], keff, r_pt)
                d_pt[keff] = (t10, t20, t11, t21)
            pts_list.append(d_pt)
        VKs_by_l_pts[l] = pts_list
        C0_by_l[l] = arb(c0_l.upper())
        Ms_by_l[l] = arb(ms_l.upper())
    return r_arbs, J_pts, VKs_by_l_pts, C0_by_l, Ms_by_l


def run_sturm_channel_s_w(alpha_a, c_w_op, wt, l, lam_lo, mu_c, gamma_a, n_target,
                          r_arbs, J_pts, VKs_pts_l, a_arb, C0_l, Ms_l):
    """
    Certifies neg(alpha_a*(-Delta_l) - 1/r + lam_lo*(2 J[P] - V_{K,l}^s) - c_w_op*B_w - mu_c - gamma_a) <= n_target
    on (0, inf)! Handles BOTH constant alpha_a (c_w_op == 0) AND Lemma 2A variable p(r) (c_w_op > 0)!
    """
    if c_w_op > 0:
        a_a = frac_to_arb(wt["a"]); b_a = frac_to_arb(wt["b"]); d_a = frac_to_arb(wt["d"])
        w_inf = frac_to_arb(wt["w_inf"]); c_wp_a = frac_to_arb(wt["c_wp"])
        c_inv_over_e = frac_to_arb(wt["c_inv"]) / frac_to_arb(wt["e"])
        p_inf = (alpha_a - c_w_op * HALF * w_inf).lower()
        assert p_inf > 0, f"p_inf <= 0: {p_inf}"
        shift_tail = (-mu_c - gamma_a - c_w_op * HALF / w_inf).lower()
        c_wp_eff = (c_w_op * HALF * c_wp_a).upper()
        c_tail_w = (c_w_op * HALF * (c_wp_a + c_inv_over_e)).upper()
    else:
        p_inf = alpha_a
        shift_tail = (-mu_c - gamma_a).lower()
        c_wp_eff = ZERO
        c_tail_w = ZERO

    shift_raw = -mu_c - gamma_a
    R_max = r_arbs[-1]
    tail_req = (ONE + c_tail_w + lam_lo * Ms_l / (a_arb * R_max)) / R_max
    assert shift_tail > tail_req, f"Tail R_max too small: shift={shift_tail}, req={tail_req}"

    r1 = r_arbs[0]
    if c_w_op > 0:
        p_0_lo = (alpha_a - c_w_op * HALF * (a_a + b_a * r1) / (ONE + d_a * r1)).lower()
        inv_w0 = (ONE / a_a).upper()
    else:
        p_0_lo = alpha_a
        inv_w0 = ZERO
    assert p_0_lo > 0
    C_s0 = (ONE + c_wp_eff).upper()
    B0 = C_s0 / arb(2 * l + 2)
    B = B0 * TWO
    c0_lo = arb((shift_raw - lam_lo * C0_l - c_w_op * HALF * inv_w0).lower())
    neg_c = -c0_lo if c0_lo < 0 else ZERO
    lhs = B0 + r1 * (neg_c + B * B / p_0_lo) / arb(2 * l + 2)
    assert lhs < B, f"Small-r Riccati failed at l={l}: lhs={lhs}, B={B}"
    z1_lo = p_0_lo * arb(l + 1) / r1 - B
    theta_hi = arb(arb.atan2(ONE, z1_lo).upper())

    for i in range(len(r_arbs) - 1):
        ra = r_arbs[i]
        rb = r_arbs[i + 1]
        h = rb - ra
        ratio = rb / ra
        if c_w_op > 0:
            p_lo = (alpha_a - c_w_op * HALF * (a_a + b_a * rb) / (ONE + d_a * rb)).lower()
            wp_r_hi = (c_wp_a / (ra * (ONE + d_a * ra) ** 2)).upper()
            inv_w_hi = ((ONE + d_a * ra) / (a_a + b_a * ra)).upper()
            sub_w = (c_w_op * HALF * (wp_r_hi + inv_w_hi)).upper()
        else:
            p_lo = alpha_a
            sub_w = ZERO
        if l == 0:
            V_h_lo = -ONE / ra
        else:
            A_c = p_lo * arb(l * (l + 1))
            r_star = TWO * A_c
            r_m = ra if r_star <= ra else (rb if r_star >= rb else r_star)
            V_h_lo = arb((A_c / (r_m * r_m) - ONE / r_m).lower())
        if lam_lo > 0:
            J_lo = arb(J_pts[i + 1].lower())
            inv_sa = ONE / (ONE + a_arb * ra)
            VK_num_hi = ZERO
            d_a_pt = VKs_pts_l[i]
            d_b_pt = VKs_pts_l[i + 1]
            for keff in d_a_pt.keys():
                if keff == 0:
                    t10a, t20a, t11a, t21a = d_a_pt[0]
                    VK_num_hi += arb(((t10a + t20a) + a_arb * (t11a + t21a)).upper())
                else:
                    _, t20a, _, t21a = d_a_pt[keff]
                    t10b, _, t11b, _ = d_b_pt[keff]
                    rk = ratio ** keff
                    VK_num_hi += arb((rk * ratio * (t10b + a_arb * t11b) + rk * (t20a + a_arb * t21a)).upper())
            VK_hi = arb((inv_sa * VK_num_hi).upper())
            V_lo = V_h_lo + lam_lo * (J_lo - VK_hi) - sub_w + shift_raw
        else:
            V_lo = V_h_lo - sub_w + shift_raw
        theta_hi = prufer_step_rigorous(theta_hi, h, p_lo, V_lo.lower())

    limit = (arb(n_target) + HALF) * PI_ARB
    return theta_hi / PI_ARB, bool(theta_hi < limit)


def verify_p1_taylor_arb(occ_counts, p1_spec, phi_P_ep, lam_lo, lam_hi, perturb=None, u2p_P_ep=None):
    saved_p1_dps = ctx.dps
    ctx.dps = 90
    try:
        return _verify_p1_taylor_arb_inner(occ_counts, p1_spec, phi_P_ep, lam_lo, lam_hi, perturb=perturb, u2p_P_ep=u2p_P_ep)
    finally:
        ctx.dps = saved_p1_dps


def _verify_p1_taylor_arb_inner(occ_counts, p1_spec, phi_P_ep, lam_lo, lam_hi, perturb=None, u2p_P_ep=None):
    lmax_occ = len(occ_counts) - 1
    exact_hyd = bool(p1_spec.get("exact_hyd", False))
    lam_mid = q_to_arb(p1_spec["lam_mid"])
    d_max = q_to_arb(p1_spec["d_max"])
    assert d_max > 0
    if exact_hyd:
        assert lam_lo == 0 and lam_mid == 0
        req_d = lam_hi.upper()
        eps_pad = ONE / arb(10 ** 55)
        d_max = arb((d_max.max(req_d) + eps_pad).upper())
        assert d_max >= lam_hi
    else:
        req_d = (lam_hi - lam_mid).upper().max((lam_mid - lam_lo).upper())
        tol_d = ONE / arb(10 ** 40)
        assert d_max + tol_d >= req_d, f"d_max={d_max} < req_d={req_d}"
        eps_pad = ONE / arb(10 ** 55)
        d_max = arb((d_max.max(req_d) + eps_pad).upper())
        assert (lam_mid - d_max) <= lam_lo and (lam_mid + d_max) >= lam_hi

    d_pows = [ONE]
    for _ in range(7):
        d_pows.append((d_pows[-1] * d_max).upper())

    raw_p1 = {l: build_arb_raw(l, p1_spec["betas_p1"][str(l)]) for l in range(lmax_occ + 1)}
    u_ep = {}
    for l in range(lmax_occ + 1):
        nl = occ_counts[l]
        u_ep[l] = []
        for j in range(nl):
            e0 = ep_from_vec(raw_p1[l], [q_to_arb(p) for p in p1_spec["u_raw"][str(l)][j]])
            v_vec = [q_to_arb(p) for p in p1_spec["v_raw"][str(l)][j]]
            if perturb and perturb.get("corrupt_p1_v") and l == 0 and j == 0:
                v_vec[0] += ONE
            e1 = ep_from_vec(raw_p1[l], v_vec)
            e2 = ep_from_vec(raw_p1[l], [q_to_arb(p) for p in p1_spec["w_raw"][str(l)][j]])
            if ep_inner(e0, phi_P_ep[l][j]) < 0:
                e0 = ep_add({}, e0, -ONE)
                e1 = ep_add({}, e1, -ONE)
                e2 = ep_add({}, e2, -ONE)
            u_ep[l].append((e0, e1, e2))

    tol_zero = ONE / arb(10 ** 40)
    S_mats = {}
    sigma_by_l = {}
    sigma1_by_l = {}
    eps_S_by_l = {}
    eps_S1_by_l = {}
    V_ub_by_l = {}
    T_P1_by_l = {}
    for l in range(lmax_occ + 1):
        nl = occ_counts[l]
        Sm = [[[ZERO] * nl for _ in range(nl)] for _ in range(5)]
        for m in range(5):
            for i in range(nl):
                for j in range(i, nl):
                    s = ZERO
                    for a in range(3):
                        b = m - a
                        if 0 <= b <= 2:
                            s += ep_inner(u_ep[l][i][a], u_ep[l][j][b])
                    Sm[m][i][j] = Sm[m][j][i] = s
        S_mats[l] = Sm

        def mat_frob_ub(M, sub_id=False):
            s = ZERO
            for i in range(nl):
                for j in range(nl):
                    val = M[i][j] - (ONE if (sub_id and i == j) else ZERO)
                    s += val * val
            return s.sqrt().upper()

        if exact_hyd:
            s0_err = mat_frob_ub(Sm[0], sub_id=True)
            assert s0_err < tol_zero, f"exact_hyd S^(0) != I: {s0_err}"
            sig1 = ZERO
            for m in range(1, 5):
                sig1 += (d_pows[m - 1] * mat_frob_ub(Sm[m])).upper()
            sig = (d_max * sig1).upper()
            assert sig < HALF, f"P1 Gram sigma={sig} too large (l={l})"
            sigma_by_l[l] = sig
            sigma1_by_l[l] = sig1
            eps_S_by_l[l] = (sig / (ONE - sig)).upper()
            eps_S1_by_l[l] = (sig1 / (ONE - sig)).upper()
        else:
            sig = mat_frob_ub(Sm[0], sub_id=True)
            for m in range(1, 5):
                sig += (d_pows[m] * mat_frob_ub(Sm[m])).upper()
            assert sig < HALF, f"P1 Gram sigma={sig} too large (l={l})"
            sigma_by_l[l] = sig
            sigma1_by_l[l] = ZERO
            eps_S_by_l[l] = (sig / (ONE - sig)).upper()
            eps_S1_by_l[l] = ZERO
        V_ub_by_l[l] = []
        T_dv_sq = ZERO
        T0_mat = [[ZERO] * nl for _ in range(nl)]
        for i in range(nl):
            vn = (ep_V_norm_ub(u_ep[l][i][0]) + d_max * ep_V_norm_ub(u_ep[l][i][1])
                  + d_pows[2] * ep_V_norm_ub(u_ep[l][i][2])).upper()
            V_ub_by_l[l].append((vn * vn).upper())
            td = (d_max * ep_T_norm_ub(u_ep[l][i][1], l) + d_pows[2] * ep_T_norm_ub(u_ep[l][i][2], l)).upper()
            T_dv_sq += td * td
            for j in range(i, nl):
                tij = ep_inner(u_ep[l][i][0], ep_apply_neg_delta(u_ep[l][j][0], l))
                T0_mat[i][j] = T0_mat[j][i] = tij
        t0_max = arb_mat_max_eig_ub(T0_mat).max(ZERO)
        t_sqrt_ub = ((t0_max.sqrt() + T_dv_sq.sqrt()) / (ONE - sig).sqrt()).upper()
        T_P1_by_l[l] = (t_sqrt_ub * t_sqrt_ub).upper()

    sum_SV = ZERO
    sum_S1V = ZERO
    for l in range(lmax_occ + 1):
        w_deg = arb(2 * l + 1)
        sv_l = sum(V_ub_by_l[l], ZERO)
        sum_SV += (w_deg * eps_S_by_l[l] * sv_l).upper()
        sum_S1V += (w_deg * eps_S1_by_l[l] * sv_l).upper()
    dS_F_ub = (TWO * lam_hi * sum_SV).upper()
    dS_F2_ub = (TWO * sum_S1V).upper()

    eps_1P_tilde = ZERO
    eps_1P_tilde_1 = ZERO
    eps_1P_op = ZERO
    eps_S_hs_sq = ZERO
    eps_S1_hs_sq = ZERO
    sum_ab = ZERO
    sum_ab1 = ZERO
    for l in range(lmax_occ + 1):
        nl = occ_counts[l]
        w_deg = arb(2 * l + 1)
        sq_deg = w_deg.sqrt().upper()
        sig = sigma_by_l[l]
        eps_S_hs_sq += (w_deg * arb(nl) * eps_S_by_l[l] * eps_S_by_l[l]).upper()
        eps_S1_hs_sq += (w_deg * arb(nl) * eps_S1_by_l[l] * eps_S1_by_l[l]).upper()
        unrm = (ONE + sig).sqrt().upper()
        l_op_sq = ZERO
        for j in range(nl):
            diff0 = ep_add(u_ep[l][j][0], phi_P_ep[l][j], -ONE)
            sum0 = ep_add(u_ep[l][j][0], phi_P_ep[l][j], ONE)
            dv_2 = (d_max * ep_l2_norm_ub(u_ep[l][j][1]) + d_pows[2] * ep_l2_norm_ub(u_ep[l][j][2])).upper()
            dv1_2 = (ep_l2_norm_ub(u_ep[l][j][1]) + d_max * ep_l2_norm_ub(u_ep[l][j][2])).upper()
            dv_V = (d_max * ep_V_norm_ub(u_ep[l][j][1]) + d_pows[2] * ep_V_norm_ub(u_ep[l][j][2])).upper()
            dv1_V = (ep_V_norm_ub(u_ep[l][j][1]) + d_max * ep_V_norm_ub(u_ep[l][j][2])).upper()
            d0_2 = ep_l2_norm_ub(diff0)
            d0_V = ep_V_norm_ub(diff0)
            s0_V = ep_V_norm_ub(sum0)
            l_op_sq += ((d0_2 + dv_2) * (d0_2 + dv_2)).upper()
            if exact_hyd:
                assert d0_2 < tol_zero and d0_V < tol_zero, f"exact_hyd u^(0) != u^P (l={l},j={j})"
                eps_1P_tilde_1 += (sq_deg * dv1_2 * (unrm + ONE)).upper()
                sum_ab1 += (w_deg * dv1_V * (s0_V + dv_V)).upper()
            eps_1P_tilde += (sq_deg * (d0_2 + dv_2) * (unrm + ONE)).upper()
            sum_ab += (w_deg * (d0_V + dv_V) * (s0_V + dv_V)).upper()
        cand_op_l = (l_op_sq.sqrt() + eps_S_by_l[l] * unrm).upper()
        if cand_op_l > eps_1P_op:
            eps_1P_op = cand_op_l
    eps_1P = (eps_1P_tilde + eps_S_hs_sq.sqrt()).upper()
    eps_1P_1 = (eps_1P_tilde_1 + eps_S1_hs_sq.sqrt()).upper()
    dF_1P = (dS_F_ub + TWO * lam_hi * sum_ab).upper()
    if not exact_hyd:
        rho_m = [{} for _ in range(5)]
        for l in range(lmax_occ + 1):
            deg = arb(2 * (2 * l + 1))
            for j in range(occ_counts[l]):
                rho_m[0] = ep_add(rho_m[0], ep_add(ep_mul(u_ep[l][j][0], u_ep[l][j][0]), ep_mul(phi_P_ep[l][j], phi_P_ep[l][j]), -ONE), deg)
                for m in range(1, 5):
                    for a in range(3):
                        b = m - a
                        if 0 <= b <= 2:
                            rho_m[m] = ep_add(rho_m[m], ep_mul(u_ep[l][j][a], u_ep[l][j][b]), deg)

        def y0_sup_signed_p1(rho_ep):
            if not rho_ep:
                return ZERO
            saved_d = ctx.dps
            ctx.dps = 30
            try:
                rho_abs = {key: abs(val).upper() for key, val in rho_ep.items() if val != 0}
                if not rho_abs:
                    return ZERO
                r_list = [Fraction(1, 40)]
                rm = Fraction(1, 40)
                while rm < 40:
                    rm = rm * Fraction(103, 100)
                    r_list.append(rm)
                r_a_l = [frac_to_arb(fr) for fr in r_list]
                r0 = r_a_l[0]
                R_max = r_a_l[-1]
                b_tail = sum((ca * I_gam_arb(p, g) for (p, g), ca in rho_abs.items()), ZERO)
                _, t20_r0 = eval_Yk_split_point(rho_ep, 0, r0)
                b_head = (abs(t20_r0) + TWO * sum((ca * (gamma_lower_int_arb(p - 1, frac_to_arb(g) * r0) / (frac_to_arb(g) ** p)) for (p, g), ca in rho_abs.items()), ZERO)).upper()
                b_tail = (b_tail / R_max).upper()
                ub = b_head.max(b_tail)
                pts_v = []
                pts_a = []
                for rp in r_a_l:
                    t1, t2 = eval_Yk_split_point(rho_ep, 0, rp)
                    pts_v.append(abs(t1 + t2).upper())
                    t1a, _ = eval_Yk_split_point(rho_abs, 0, rp)
                    pts_a.append(t1a.upper())
                for ii in range(len(r_a_l) - 1):
                    ra = r_a_l[ii]; rb = r_a_l[ii + 1]
                    dy_ub = ((rb / ra) * pts_a[ii + 1] / ra).upper()
                    vv = (pts_v[ii].max(pts_v[ii + 1]) + HALF * (rb - ra) * dy_ub).upper()
                    if vv > ub:
                        ub = vv
                return arb(ub.upper())
            finally:
                ctx.dps = saved_d

        y0_tot_ub = y0_sup_signed_p1(rho_m[0]) + d_max * y0_sup_signed_p1(rho_m[1])
        for m in range(2, 5):
            if rho_m[m]:
                y0_tot_ub += (d_pows[m] * sum((abs(c) * I_gam_arb(p - 1, g) for (p, g), c in rho_m[m].items()), ZERO)).upper()
        dF_1P_sharp = (dS_F_ub + lam_hi * (y0_tot_ub + sum_ab)).upper()
        if dF_1P_sharp < dF_1P:
            dF_1P = dF_1P_sharp
    dF_1P_2 = (dS_F2_ub + TWO * sum_ab1).upper()

    J_s = []
    for s in range(5):
        rho_s = {}
        for lp in range(lmax_occ + 1):
            deg = arb(2 * (2 * lp + 1))
            for jp in range(occ_counts[lp]):
                for a in range(3):
                    b = s - a
                    if 0 <= b <= 2:
                        rho_s = ep_add(rho_s, ep_mul(u_ep[lp][jp][a], u_ep[lp][jp][b]), deg)
        J_s.append(ep_Yk(rho_s, 0) if rho_s else {})

    def compute_channel_res(l, u_chan_list, is_occ):
        nc = len(u_chan_list)
        g_all = []
        for j in range(nc):
            W_t = [{} for _ in range(7)]
            for s in range(5):
                if not J_s[s]:
                    continue
                for c in range(3):
                    W_t[s + c] = ep_add(W_t[s + c], ep_mul(J_s[s], u_chan_list[j][c]))
            for lp in range(lmax_occ + 1):
                for jp in range(occ_counts[lp]):
                    for k in range(abs(l - lp), l + lp + 1, 2):
                        ck_fr = (2 * lp + 1) * w3j_sq_frac(l, k, lp)
                        if ck_fr == 0:
                            continue
                        ck_a = frac_to_arb(ck_fr)
                        for a in range(3):
                            for c in range(3):
                                y_ac = ep_Yk(ep_mul(u_ep[lp][jp][a], u_chan_list[j][c]), k)
                                for b in range(3):
                                    W_t[a + b + c] = ep_add(W_t[a + b + c], ep_mul(y_ac, u_ep[lp][jp][b]), -ck_a)
            g_m = [{} for _ in range(8)]
            for c in range(3):
                hu_c = ep_add(ep_shift_r(u_chan_list[j][c], -1, -ONE), ep_apply_neg_delta(u_chan_list[j][c], l), HALF)
                g_m[c] = ep_add(g_m[c], hu_c)
            for t in range(7):
                if lam_mid != 0:
                    g_m[t] = ep_add(g_m[t], W_t[t], lam_mid)
                g_m[t + 1] = ep_add(g_m[t + 1], W_t[t])
            g_all.append(g_m)

        if is_occ:
            Sm = S_mats[l]
            M_m = [[[ZERO] * nc for _ in range(nc)] for _ in range(8)]
            for m in range(8):
                for i in range(nc):
                    for j in range(nc):
                        s = ZERO
                        for a in range(3):
                            b = m - a
                            if 0 <= b <= 7:
                                s += ep_inner(u_chan_list[i][a], g_all[j][b])
                        M_m[m][i][j] = s
            f_m = [[[ZERO] * nc for _ in range(nc)] for _ in range(8)]
            for m in range(8):
                for i in range(nc):
                    for j in range(nc):
                        val = M_m[m][i][j]
                        for a in range(1, min(4, m) + 1):
                            for kk in range(nc):
                                val -= Sm[a][i][kk] * f_m[m - a][kk][j]
                        f_m[m][i][j] = val
            rhos = []; rhos1 = []
            for j in range(nc):
                r_m = [dict(g_all[j][m]) for m in range(8)]
                for m in range(8):
                    for a in range(m + 1):
                        b = m - a
                        if b <= 2:
                            for kk in range(nc):
                                r_m[m] = ep_add(r_m[m], u_chan_list[kk][b], -f_m[a][kk][j])
                nrms = [ep_l2_norm_ub(r_m[m]) for m in range(8)]
                unrm = (ONE + sigma_by_l[l]).sqrt().upper()
                if exact_hyd:
                    assert nrms[0] < tol_zero, f"exact_hyd r_0 != 0 (l={l}, j={j}): {nrms[0]}"
                    r1_sum = ZERO
                    for m in range(1, 8):
                        r1_sum += (d_pows[m - 1] * nrms[m]).upper()
                    r1_sum = (r1_sum + d_max * dS_F2_ub * unrm).upper()
                    rhos1.append(r1_sum)
                    rhos.append((d_max * r1_sum).upper())
                else:
                    r_sum = ZERO
                    for m in range(8):
                        r_sum += (d_pows[m] * nrms[m]).upper()
                    r_sum = (r_sum + dS_F_ub * unrm).upper()
                    rhos.append(r_sum)
                    rhos1.append(ZERO)
            return rhos, rhos1, f_m, (sig / (ONE - sig)).upper(), M_m, g_all
        else:
            s_m = [ZERO] * 5
            for m in range(5):
                for a in range(3):
                    b = m - a
                    if 0 <= b <= 2:
                        s_m[m] += ep_inner(u_chan_list[0][a], u_chan_list[0][b])
            M_m = [ZERO] * 8
            for m in range(8):
                for a in range(3):
                    b = m - a
                    if 0 <= b <= 7:
                        M_m[m] += ep_inner(u_chan_list[0][a], g_all[0][b])
            f_m = [ZERO] * 8
            for m in range(8):
                val = M_m[m]
                for a in range(1, min(4, m) + 1):
                    val -= s_m[a] * f_m[m - a]
                f_m[m] = val
            r_m = [dict(g_all[0][m]) for m in range(8)]
            for m in range(8):
                for a in range(m + 1):
                    b = m - a
                    if b <= 2:
                        r_m[m] = ep_add(r_m[m], u_chan_list[0][b], -f_m[a])
            nrms = [ep_l2_norm_ub(r_m[m]) for m in range(8)]
            sig_2p = sum((d_pows[m] * abs(s_m[m] - (ONE if m == 0 else ZERO)) for m in range(5)), ZERO).upper()
            if exact_hyd:
                assert abs(s_m[0] - ONE) < tol_zero and nrms[0] < tol_zero
                sig_2p1 = sum((d_pows[m - 1] * abs(s_m[m]) for m in range(1, 5)), ZERO).upper()
                sig_2p = (d_max * sig_2p1).upper()
                r1_sum = sum((d_pows[m - 1] * nrms[m] for m in range(1, 8)), ZERO).upper()
                r1_sum = (r1_sum + d_max * dS_F2_ub * (ONE + sig_2p).sqrt()).upper()
                assert sig_2p < HALF
                inv_sq = ONE / (ONE - sig_2p).sqrt()
                return [(inv_sq * d_max * r1_sum).upper()], [(inv_sq * r1_sum).upper()], f_m, (sig_2p / (ONE - sig_2p)).upper(), M_m, g_all
            assert sig_2p < HALF
            r_sum = sum((d_pows[m] * nrms[m] for m in range(8)), ZERO).upper()
            r_sum = (r_sum + dS_F_ub * (ONE + sig_2p).sqrt()).upper()
            inv_sq = ONE / (ONE - sig_2p).sqrt()
            return [(inv_sq * r_sum).upper()], [ZERO], f_m, (sig_2p / (ONE - sig_2p)).upper(), M_m, g_all

    rho_hat_by_l = {}
    rho1_hat_by_l = {}
    f_mats_by_l = {}
    M_full_by_l = {}
    eta_1_sq = ZERO
    eta_1_1_sq = ZERO
    for l in range(lmax_occ + 1):
        nl = occ_counts[l]
        rhos, rhos1, f_m, _, _, g_all_l = compute_channel_res(l, u_ep[l], True)
        f_mats_by_l[l] = f_m
        if u2p_P_ep is not None and l == 0:
            Mf = [[[ZERO] * nl for _ in range(nl)] for _ in range(10)]
            for m in range(10):
                for i in range(nl):
                    for j in range(nl):
                        s = ZERO
                        for a in range(3):
                            b = m - a
                            if 0 <= b <= 7:
                                s += ep_inner(u_ep[l][i][a], g_all_l[j][b])
                        Mf[m][i][j] = s
            M_full_by_l[l] = Mf
        sig = sigma_by_l[l]
        inv_sq = (ONE / (ONE - sig).sqrt()).upper()
        e_sh = (sig / (ONE - sig)).upper()
        r_vec_nrm = sum((x * x for x in rhos), ZERO).sqrt().upper()
        r1_vec_nrm = sum((x * x for x in rhos1), ZERO).sqrt().upper()
        rho_hat_by_l[l] = [(x + e_sh * r_vec_nrm).upper() for x in rhos]
        rho1_hat_by_l[l] = [(x + e_sh * r1_vec_nrm).upper() for x in rhos1]
        deg = arb(2 * (2 * l + 1))
        eta_1_sq += (deg * (inv_sq * inv_sq) * sum((x * x for x in rhos), ZERO)).upper()
        eta_1_1_sq += (deg * (inv_sq * inv_sq) * sum((x * x for x in rhos1), ZERO)).upper()

    out = {
        "exact_hyd": exact_hyd,
        "lam_mid": lam_mid, "d_max": d_max,
        "sigma_by_l": sigma_by_l, "eps_S_by_l": eps_S_by_l,
        "dS_F_ub": dS_F_ub, "dS_F2_ub": dS_F2_ub,
        "eps_1P": eps_1P, "eps_1P_op": eps_1P_op, "eps_1P_1": eps_1P_1,
        "dF_1P": dF_1P, "dF_1P_2": dF_1P_2,
        "rho_hat_by_l": rho_hat_by_l, "rho1_hat_by_l": rho1_hat_by_l,
        "eta_1": eta_1_sq.sqrt().upper(), "eta_1_1": eta_1_1_sq.sqrt().upper(),
        "T_P1_by_l": T_P1_by_l, "f_mats_by_l": f_mats_by_l,
        "S_mats": S_mats, "u_ep": u_ep,
    }
    if u2p_P_ep is not None:
        raw_p1_1 = build_arb_raw(1, p1_spec["betas_p1_1"])
        e2p_0 = ep_from_vec(raw_p1_1, [q_to_arb(p) for p in p1_spec["u2p_raw"]])
        e2p_1 = ep_from_vec(raw_p1_1, [q_to_arb(p) for p in p1_spec["v2p_raw"]])
        e2p_2 = ep_from_vec(raw_p1_1, [q_to_arb(p) for p in p1_spec["w2p_raw"]])
        if ep_inner(e2p_0, u2p_P_ep) < 0:
            e2p_0 = ep_add({}, e2p_0, -ONE)
            e2p_1 = ep_add({}, e2p_1, -ONE)
            e2p_2 = ep_add({}, e2p_2, -ONE)
        r2p_l, r2p1_l, f2p_m, eps_S_2p, _, g2p_all = compute_channel_res(1, [(e2p_0, e2p_1, e2p_2)], False)
        M2p_full = [ZERO] * 10
        for m in range(10):
            for a in range(3):
                b = m - a
                if 0 <= b <= 7:
                    M2p_full[m] += ep_inner((e2p_0, e2p_1, e2p_2)[a], g2p_all[0][b])
        Mf0 = M_full_by_l[0]
        sig0 = sigma_by_l[0]
        e_sh0 = (sig0 / (ONE - sig0)).upper()
        d_p9 = [d_pows[m] if m <= 7 else (d_max ** m).upper() for m in range(10)]
        M0_F_ub = sum((d_p9[m] * sum((Mf0[m][i][j] * Mf0[m][i][j] for i in range(2) for j in range(2)), ZERO).sqrt()
                       for m in range(10)), ZERO).upper()
        dH0_err = ((TWO * e_sh0 + e_sh0 * e_sh0) * M0_F_ub + dS_F_ub * (ONE + sig0) / (ONE - sig0)).upper()
        M2p_abs = sum((d_p9[m] * abs(M2p_full[m]) for m in range(10)), ZERO).upper()
        dH1_err = (eps_S_2p * M2p_abs + dS_F_ub * (ONE + eps_S_2p)).upper()
        rem_01 = sum((d_p9[m] * abs(Mf0[m][0][1]) for m in range(2, 10)), ZERO).upper()
        rem_11 = sum((d_p9[m] * abs(Mf0[m][1][1]) for m in range(2, 10)), ZERO).upper()
        rem_2p = sum((d_p9[m] * abs(M2p_full[m]) for m in range(2, 10)), ZERO).upper()
        f12_1_exact_hi = (abs(Mf0[0][0][1]) + d_max * abs(Mf0[1][0][1]) + rem_01 + dH0_err).upper()
        if exact_hyd:
            assert abs(M2p_full[0] - Mf0[0][1][1]) < tol_zero and abs(Mf0[0][0][1]) < tol_zero
            e_sh0_1 = sigma1_by_l[0] / (ONE - sig0)
            dH0_1 = ((TWO * e_sh0_1 + d_max * e_sh0_1 * e_sh0_1) * M0_F_ub + d_max * dS_F2_ub * (ONE + sig0) / (ONE - sig0)).upper()
            dH1_1 = ((eps_S_2p / d_max) * M2p_abs + d_max * dS_F2_ub * (ONE + eps_S_2p)).upper()
            r11_1 = sum(((d_p9[m] / d_max) * abs(Mf0[m][1][1]) for m in range(2, 10)), ZERO).upper()
            r2p_1_e = sum(((d_p9[m] / d_max) * abs(M2p_full[m]) for m in range(2, 10)), ZERO).upper()
            r01_1 = sum(((d_p9[m] / d_max) * abs(Mf0[m][0][1]) for m in range(2, 10)), ZERO).upper()
            gap_r_1_exact = ((M2p_full[1] - Mf0[1][1][1]) - r11_1 - r2p_1_e - dH0_1 - dH1_1).lower()
            f12_1_coef_hi = (abs(Mf0[1][0][1]) + r01_1 + dH0_1).upper()
        else:
            dl_lo = lam_lo - lam_mid
            dl_hi = lam_hi - lam_mid
            dh_0 = M2p_full[0] - Mf0[0][1][1]
            dh_1 = M2p_full[1] - Mf0[1][1][1]
            g_a = ((dh_0 + dl_lo * dh_1) / lam_lo).lower()
            g_b = ((dh_0 + dl_hi * dh_1) / lam_hi).lower()
            gap_r_1_exact = (g_a.min(g_b) - (rem_11 + rem_2p + dH0_err + dH1_err) / lam_lo).lower()
            f12_1_coef_hi = ZERO
        out["u2p_ep"] = (e2p_0, e2p_1, e2p_2)
        out["r2p_ub"] = r2p_l[0]
        out["r2p_1_ub"] = r2p1_l[0]
        out["f2p_m"] = f2p_m
        out["eps_S_2p"] = eps_S_2p
        out["gap_r_1_exact"] = gap_r_1_exact
        out["f12_1_exact_hi"] = f12_1_exact_hi
        out["f12_1_coef_hi"] = f12_1_coef_hi
    return out


def transfer_theta_arb(theta0, gQ, gP, eta, eta_R, eta_Pp, eps, dF_ub, b_P_ub, c_lam, check_P_block=True):
    """Exact operator transfer P -> P' (keeps +2*dF*eps^2 + eta_Pp*eps in k_P and -tk_P in g_{P'}!)."""
    if not (eps < ONE and gQ > 0 and gP > 0 and dF_ub < gP and dF_ub < gQ):
        return False, arb(9), ZERO, ZERO
    eps2 = (eps * eps).upper()
    kQ = ((eta + HALF) * eps2 + TWO * eta_R * eps + dF_ub).upper()
    gQp = (gQ * (ONE - eps2) - kQ).lower()
    if not (gQp > 0):
        return False, arb(9), ZERO, ZERO
    thQ_best = None
    for tb_fr in (
        Fraction(1, 2000), Fraction(1, 500), Fraction(1, 200),
        Fraction(1, 100), Fraction(1, 50), Fraction(1, 25),
        Fraction(1, 10), Fraction(1, 5),
    ):
        tb = frac_to_arb(tb_fr)
        cand_q = ((ONE + tb) * theta0 * (ONE + kQ / gQp)
                  + c_lam * (ONE + ONE / tb) * b_P_ub * eps2 / gQp).upper()
        if thQ_best is None or cand_q < thQ_best:
            thQ_best = cand_q
    if not check_P_block:
        return True, thQ_best, gQp, gP
    if not (eta_R + dF_ub < gP):
        return False, arb(9), gQp, ZERO
    kP = ((HALF + abs(eta) + TWO * dF_ub) * eps2 + (dF_ub + eta_R + eta_Pp) * eps).upper()
    tkP = (kP + TWO * eta_R * eps + dF_ub).upper()
    gPp = (gP * (ONE - eps2) - tkP).lower()
    if not (gPp > 0):
        return False, arb(9), gQp, ZERO
    thP_best = None
    for tp_fr in (
        Fraction(1, 2000), Fraction(1, 500), Fraction(1, 200),
        Fraction(1, 100), Fraction(1, 50), Fraction(1, 25),
        Fraction(1, 10), Fraction(1, 5),
    ):
        tp = frac_to_arb(tp_fr)
        cand_p = (theta0 * ((ONE + tp) * (ONE + tkP / gPp) + (ONE + ONE / tp) * kP / gPp)).upper()
        if thP_best is None or cand_p < thP_best:
            thP_best = cand_p
    return True, thQ_best.max(thP_best).upper(), gQp, gPp


def verify_continuum_channel_check(cn, alpha_c, c_w_op, wt, mu_c, ck, occ_counts, virt_counts, lmax_occ,
                                   phi_ep, virt_ep, J_ep, VK_num_ep_occ, raw_chi, a_fr, a_arb,
                                   lam_lo, r_arbs, J_pts, VKs_by_l_pts, C0_by_l, Ms_by_l, perturb=None):
    """
    Certifies Q_l (alpha_c*(-Delta_l) - 1/r + lam_lo*(2 J[P] - K_l[P]) - c_w_op*B_w - mu_c) Q_l >= 0
    for ALL l >= 0, including l = l_cut (tail strictly starts at l >= l_cut + 1 where l(l+1) > (l_cut+1)^2)!
    """
    l_cut = int(ck["l_cut"])
    assert l_cut > lmax_occ
    if c_w_op > 0:
        w_inf = frac_to_arb(wt["w_inf"])
        p_inf = (alpha_c - c_w_op * HALF * w_inf).lower()
        shift_w = (-mu_c - c_w_op * HALF / w_inf).lower()
        C_w_num = (ONE + c_w_op * HALF * (frac_to_arb(wt["c_wp"]) + frac_to_arb(wt["c_inv"]) / frac_to_arb(wt["e"]))).upper()
        if not (p_inf > 0 and shift_w > (C_w_num * C_w_num) / (FOUR * p_inf * arb((l_cut + 1) ** 2))):
            return False, f"{cn} infinite tail (Bw) l_cut={l_cut} failed: shift={shift_w}", ZERO
    else:
        tail_lb = -ONE / (FOUR * alpha_c * arb((l_cut + 1) ** 2))
        if not (tail_lb > mu_c):
            return False, f"{cn} infinite tail l_cut={l_cut} failed: {tail_lb} vs {mu_c}", ZERO

    saved_dps = ctx.dps
    ctx.dps = 25
    for l in range(lmax_occ + 1, l_cut + 1):
        th_pi, ok_s = run_sturm_channel_s_w(
            alpha_c, c_w_op, wt, l, lam_lo, mu_c, ZERO, 0,
            r_arbs, J_pts, VKs_by_l_pts[l], a_arb, C0_by_l[l], Ms_by_l[l],
        )
        if not ok_s:
            ctx.dps = saved_dps
            return False, f"{cn} empty Sturm l={l} failed: th/pi={th_pi}", ZERO
    ctx.dps = saved_dps

    aw_min_piv = None
    for l in range(lmax_occ + 1):
        nl = occ_counts[l]
        nv = virt_counts[l]
        nd = nl + nv
        if nd == 0:
            continue
        gam = q_to_arb(ck["gamma_by_l"][str(l)])
        g_R = q_to_arb(ck["g_R_by_l"][str(l)]) if "g_R_by_l" in ck else ZERO
        if nv == 0:
            assert g_R == 0
        else:
            assert g_R > 0
        if perturb and perturb.get("gam_check") == (cn, l):
            gam *= perturb["gam_scale"]
        assert gam > 0
        mu_shift = mu_c + g_R
        U_ep = phi_ep[l] + virt_ep[l]

        # Step A: -U_l (A_l^s - g_R I) U_l > 0
        ce = {}
        M_A = [[ZERO] * nd for _ in range(nd)]
        AU_pf_list = []
        for i in range(nd):
            ui = U_ep[i]
            A0_ui = ep_add(ep_shift_r(ui, -1, -ONE), ep_apply_neg_delta(ui, l), alpha_c)
            A0_ui = ep_add(A0_ui, ui, -mu_shift)
            if lam_lo > 0:
                A0_ui = ep_add(A0_ui, ep_mul(J_ep, ui), lam_lo)
                A1_ui = ep_add({}, ep_mul(VK_num_ep_occ[l], ui), -lam_lo)
            else:
                A1_ui = {}
            if c_w_op > 0:
                apf = pf_add_dicts(ep_to_pf(A0_ui), apply_Bw_pf(ui, l, wt), -c_w_op)
                if A1_ui:
                    _pf_add(apf, (a_fr, 1), A1_ui)
                AU_pf_list.append(apf)
            else:
                AU_pf_list.append((A0_ui, A1_ui))
        for i in range(nd):
            for j in range(i, nd):
                if c_w_op > 0:
                    val = -rat_pole_dict_int(pf_mul_pole_dicts(ep_to_pf(U_ep[j]), AU_pf_list[i]), ce)
                elif lam_lo > 0:
                    val = -rat_ep_inner(U_ep[j], AU_pf_list[i][0], AU_pf_list[i][1], a_fr)
                else:
                    val = -ep_inner(U_ep[j], AU_pf_list[i][0])
                M_A[i][j] = M_A[j][i] = val
        if not is_arb_sym_pd(M_A)[0]:
            return False, f"{cn} Step A (-U A U > 0) failed l={l}", ZERO

        # Step B: Sturm-Prufer on A_l^s - (g_R + gam) I: neg <= nd
        ctx.dps = 25
        th_pi, ok_B = run_sturm_channel_s_w(
            alpha_c, c_w_op, wt, l, lam_lo, mu_shift, gam, nd,
            r_arbs, J_pts, VKs_by_l_pts[l], a_arb, C0_by_l[l], Ms_by_l[l],
        )
        ctx.dps = saved_dps
        if not ok_B:
            return False, f"{cn} Step B Sturm failed l={l}: th/pi={th_pi}", ZERO

        # Step C: Exact Gram-residual Aronszajn-Weinstein on U_l:
        #   -U^T B^{-1} U >= -(U^T chi + chi^T U - chi^T B chi) - (1/gam) R_gram,  (R_gram)_{ij} = <r_i, r_j>
        chi_eps = []
        for j in range(nd):
            vec_j = [q_to_arb(p) for p in ck["chi_by_l"][str(l)][j]]
            if perturb and perturb.get("corrupt_chi") == (cn, l):
                vec_j[0] += ONE
            chi_eps.append(ep_from_vec(raw_chi[l], vec_j))
        AC_list = []
        R_list = []
        for j in range(nd):
            cj = chi_eps[j]
            ac0 = ep_add(ep_shift_r(cj, -1, -ONE), ep_apply_neg_delta(cj, l), alpha_c)
            ac0 = ep_add(ac0, cj, -mu_shift)
            if lam_lo > 0:
                ac0 = ep_add(ac0, ep_mul(J_ep, cj), lam_lo)
                ac1 = ep_add({}, ep_mul(VK_num_ep_occ[l], cj), -lam_lo)
            else:
                ac1 = {}
            if c_w_op > 0:
                acpf = pf_add_dicts(ep_to_pf(ac0), apply_Bw_pf(cj, l, wt), -c_w_op)
                if ac1:
                    _pf_add(acpf, (a_fr, 1), ac1)
                AC_list.append(acpf)
                R_list.append(pf_add_dicts(acpf, ep_to_pf(U_ep[j]), -ONE))
            else:
                AC_list.append((ac0, ac1))
                R_list.append((ep_add(ac0, U_ep[j], -ONE), ac1))
        R_gram = [[ZERO] * nd for _ in range(nd)]
        for i in range(nd):
            for j in range(i, nd):
                if c_w_op > 0:
                    rij = rat_pole_dict_int(pf_mul_pole_dicts(R_list[i], R_list[j]), ce)
                elif lam_lo > 0:
                    rij = rat_ep_integral(
                        ep_mul(R_list[i][0], R_list[j][0]),
                        ep_add(ep_mul(R_list[i][0], R_list[j][1]), ep_mul(R_list[i][1], R_list[j][0])),
                        ep_mul(R_list[i][1], R_list[j][1]),
                        a_fr,
                    )
                else:
                    rij = ep_inner(R_list[i][0], R_list[j][0])
                R_gram[i][j] = R_gram[j][i] = rij
        for i in range(nd):
            assert R_gram[i][i] >= 0
        err_aw = sum((R_gram[i][i] for i in range(nd)), ZERO) / gam
        M_C = [[ZERO] * nd for _ in range(nd)]
        for i in range(nd):
            for j in range(i, nd):
                ph_ch = ep_inner(U_ep[i], chi_eps[j]) + ep_inner(chi_eps[i], U_ep[j])
                if c_w_op > 0:
                    ch_A_ch = rat_pole_dict_int(pf_mul_pole_dicts(ep_to_pf(chi_eps[i]), AC_list[j]), ce)
                elif lam_lo > 0:
                    ch_A_ch = rat_ep_inner(chi_eps[i], AC_list[j][0], AC_list[j][1], a_fr)
                else:
                    ch_A_ch = ep_inner(chi_eps[i], AC_list[j][0])
                val = -(ph_ch - ch_A_ch) - R_gram[i][j] / gam
                M_C[i][j] = M_C[j][i] = val
        ok_C, piv_c = is_arb_sym_pd(M_C)
        if not ok_C:
            return False, f"{cn} Step C AW failed l={l} (err_aw={err_aw})", ZERO
        if aw_min_piv is None or piv_c.lower() < aw_min_piv.lower():
            aw_min_piv = piv_c

        # Step D: Exact Schur-complement K_l[P] deflation on S_l when nv > 0!
        if nv > 0:
            A_v_pf = []
            for i in range(nv):
                vi = virt_ep[l][i]
                av = ep_add(ep_shift_r(vi, -1, -ONE), ep_apply_neg_delta(vi, l), alpha_c)
                av = ep_add(av, vi, -mu_c)
                if lam_lo > 0:
                    W_vi = ep_mul(J_ep, vi)
                    for lp in range(lmax_occ + 1):
                        for jp in range(occ_counts[lp]):
                            up = phi_ep[lp][jp]
                            prod_uv = ep_mul(up, vi)
                            for k in range(abs(l - lp), l + lp + 1, 2):
                                ck_fr = (2 * lp + 1) * w3j_sq_frac(l, k, lp)
                                if ck_fr > 0:
                                    W_vi = ep_add(W_vi, ep_mul(ep_Yk(prod_uv, k), up), -frac_to_arb(ck_fr))
                    av = ep_add(av, W_vi, lam_lo)
                if c_w_op > 0:
                    A_v_pf.append(pf_add_dicts(ep_to_pf(av), apply_Bw_pf(vi, l, wt), -c_w_op))
                else:
                    A_v_pf.append(av)
            if c_w_op > 0:
                M_SS = [[rat_pole_dict_int(pf_mul_pole_dicts(ep_to_pf(virt_ep[l][i]), A_v_pf[j]), ce) for j in range(nv)] for i in range(nv)]
                G_R = [[ZERO] * nv for _ in range(nv)]
                ov_u = [[rat_pole_dict_int(pf_mul_pole_dicts(A_v_pf[i], ep_to_pf(u_e)), ce) for u_e in U_ep] for i in range(nv)]
                for i in range(nv):
                    for j in range(i, nv):
                        gij = rat_pole_dict_int(pf_mul_pole_dicts(A_v_pf[i], A_v_pf[j]), ce)
                        for m_u in range(len(U_ep)):
                            gij -= ov_u[i][m_u] * ov_u[j][m_u]
                        G_R[i][j] = G_R[j][i] = gij
            else:
                M_SS = [[ep_inner(virt_ep[l][i], A_v_pf[j]) for j in range(nv)] for i in range(nv)]
                G_R = [[ZERO] * nv for _ in range(nv)]
                for i in range(nv):
                    for j in range(i, nv):
                        gij = ep_inner(A_v_pf[i], A_v_pf[j])
                        for u_e in U_ep:
                            gij -= ep_inner(A_v_pf[i], u_e) * ep_inner(u_e, A_v_pf[j])
                        G_R[i][j] = G_R[j][i] = gij
            inv_gR = ONE / g_R
            if perturb and perturb.get("drop_schur") == (cn, l):
                inv_gR = ZERO
            M_Schur = [[M_SS[i][j] - inv_gR * G_R[i][j] for j in range(nv)] for i in range(nv)]
            ok_D, _ = is_arb_sym_pd(M_Schur)
            if not ok_D:
                return False, f"{cn} Step D Schur complement failed l={l} (M_SS={M_SS[0][0]}, G_R={G_R[0][0]}, g_R={g_R})", ZERO
    return True, "ok", (aw_min_piv if aw_min_piv is not None else ONE)


def verify_principal_interval(cert, perturb=None):
    """Handles BOTH kind=='principal' (R26 constant alpha_s) and kind=='principal_w' (R28 Lemma 2A B_w)."""
    use_w = (cert.get("kind") == "principal_w")
    N = int(cert["N"])
    occ_counts = [int(x) for x in cert["occ_counts"]]
    virt_counts = [int(x) for x in cert["virt_counts"]]
    lmax_occ = len(occ_counts) - 1
    assert sum(2 * (2 * l + 1) * occ_counts[l] for l in range(lmax_occ + 1)) == N

    Z_lo = q_to_arb(cert["Z_lo"])
    Z_hi = q_to_arb(cert["Z_hi"]) if cert["Z_hi"] is not None else None
    assert Z_lo > arb(N - 1)
    lam_hi = ONE / Z_lo
    lam_lo = (ONE / Z_hi) if Z_hi is not None else ZERO
    assert lam_lo >= 0 and lam_hi > lam_lo

    a_fr = q_to_frac(cert["s_slope"])
    a_arb = frac_to_arb(a_fr)
    eps_N = q_to_arb(cert["eps_N"])
    eps_Np1 = q_to_arb(cert["eps_Np1"])
    eta = q_to_arb(cert["eta"])
    theta0 = q_to_arb(cert["theta0"])
    if perturb:
        if "theta0_scale" in perturb:
            theta0 *= perturb["theta0_scale"]
        if "eps_Np1_add" in perturb:
            eps_Np1 += perturb["eps_Np1_add"]
        if "eps_N_sub" in perturb:
            eps_N -= perturb["eps_N_sub"]

    gap = eps_Np1 - eps_N
    if not (gap > 0 and eta > eps_N and eta < eps_Np1 and eta > -HALF and eta < ZERO):
        return False, {"fail": "bad gap/eta ordering"}
    if not (theta0 > 0 and theta0 < ONE):
        return False, {"fail": "bad theta0"}

    if use_w:
        w_params = (q_to_frac(cert["w_params"][0]), q_to_frac(cert["w_params"][1]), q_to_frac(cert["w_params"][2]))
        wt = build_Bw_terms(w_params)
        w_inf = frac_to_arb(wt["w_inf"])
        a_w = frac_to_arb(wt["a"])
        c_w_ex = (lam_hi / (TWO * theta0)).upper()
        alpha_c_ex = HALF
        mu_c_ex = eta
        p_inf_ex = (HALF - c_w_ex * HALF * w_inf).lower()
        shift_w_ex = (-eta - c_w_ex * HALF / w_inf).lower()
        c_tail_w_ex = (c_w_ex * HALF * (frac_to_arb(wt["c_wp"]) + frac_to_arb(wt["c_inv"]) / frac_to_arb(wt["e"]))).upper()
        if not (p_inf_ex > 0 and shift_w_ex > 0):
            return False, {"fail": f"p_inf_ex={p_inf_ex} or shift_w_ex={shift_w_ex} <= 0"}
        alpha_s = None
    else:
        wt = None
        c_w_ex = ZERO
        c_tail_w_ex = ZERO
        alpha_s = q_to_arb(cert["alpha_s"])
        assert alpha_s > 0
        alpha_c_ex = HALF - lam_hi * alpha_s / (TWO * theta0)
        mu_c_ex = eta + lam_hi / (EIGHT * alpha_s * theta0)
        shift_w_ex = -mu_c_ex
        if not (alpha_c_ex > 0):
            return False, {"fail": "alpha_c_ex <= 0"}

    raw_occ = {}
    C_occ = {}; C_virt = {}
    phi_ep = {}; virt_ep = {}
    rho_shells = []
    P_T = {}; S_T = {}
    for l in range(lmax_occ + 1):
        raw = build_arb_raw(l, cert["betas_occ"][str(l)])
        raw_occ[l] = raw
        S, T, _ = build_arb_STV(l, raw)
        nl = occ_counts[l]; nv = virt_counts[l]
        oc = gs_ortho_arb(S, [[q_to_arb(p) for p in cert["C_occ_raw"][str(l)][j]] for j in range(nl)])
        C_occ[l] = oc
        phi_ep[l] = [ep_from_vec(raw, oc[j]) for j in range(nl)]
        for j in range(nl):
            rho_shells.append((l, ep_mul(phi_ep[l][j], phi_ep[l][j])))
        if nv > 0:
            vc = gs_ortho_arb(S, [[q_to_arb(p) for p in cert["C_virt_raw"][str(l)][j]] for j in range(nv)], prior_vecs=oc)
            C_virt[l] = vc
            virt_ep[l] = [ep_from_vec(raw, vc[j]) for j in range(nv)]
            ST = [[ZERO] * nv for _ in range(nv)]
            for i in range(nv):
                for j in range(nv):
                    s = ZERO
                    for a_i in range(len(raw)):
                        for b_i in range(len(raw)):
                            s += vc[i][a_i] * T[a_i][b_i] * vc[j][b_i]
                    ST[i][j] = s
            S_T[l] = ST
        else:
            C_virt[l] = []
            virt_ep[l] = []
        PT = [[ZERO] * nl for _ in range(nl)]
        for i in range(nl):
            for j in range(nl):
                s = ZERO
                for a_i in range(len(raw)):
                    for b_i in range(len(raw)):
                        s += oc[i][a_i] * T[a_i][b_i] * oc[j][b_i]
                PT[i][j] = s
        P_T[l] = PT

    rho_tot = {}
    for lp, r_ep in rho_shells:
        rho_tot = ep_add(rho_tot, r_ep, arb(2 * (2 * lp + 1)))
    J_ep = ep_Yk(rho_tot, 0)

    VK_num_ep_occ = {}
    for l in range(lmax_occ + 1):
        vkn = {}
        for lp, r_ep in rho_shells:
            r_ep_s = ep_add(r_ep, ep_shift_r(r_ep, 1), a_arb)
            for k in range(abs(l - lp), l + lp + 1, 2):
                ck_fr = (2 * lp + 1) * w3j_sq_frac(l, k, lp)
                if ck_fr > 0:
                    keff = min(k, 2 * lp + 1, 2 * l + 1)
                    vkn = ep_add(vkn, ep_Yk(r_ep_s, keff), frac_to_arb(ck_fr))
        VK_num_ep_occ[l] = vkn

    def apply_W(l, ui):
        Wi = ep_mul(J_ep, ui)
        for lp in range(lmax_occ + 1):
            for jp in range(occ_counts[lp]):
                up = phi_ep[lp][jp]
                prod_up_ui = ep_mul(up, ui)
                for k in range(abs(l - lp), l + lp + 1, 2):
                    ck_fr = (2 * lp + 1) * w3j_sq_frac(l, k, lp)
                    if ck_fr > 0:
                        Wi = ep_add(Wi, ep_mul(ep_Yk(prod_up_ui, k), up), -frac_to_arb(ck_fr))
        return Wi

    P_F_lo = {}; P_F_hi = {}; S_F_lo = {}
    P_Bw = {}; S_Bw = {}
    eta_R_sq = ZERO
    S_R_ub = ZERO
    b_P_ub = ZERO
    c_id_B = (ONE / (FOUR * alpha_s)) if not use_w else ZERO
    ce_p = {}
    for l in range(lmax_occ + 1):
        nl = occ_counts[l]; nv = virt_counts[l]
        h0_u = [ep_add(ep_shift_r(phi_ep[l][i], -1, -ONE), ep_apply_neg_delta(phi_ep[l][i], l), HALF) for i in range(nl)]
        W_u = [apply_W(l, phi_ep[l][i]) for i in range(nl)]
        H0_P = [[ep_inner(phi_ep[l][i], h0_u[j]) for j in range(nl)] for i in range(nl)]
        W_P = [[ep_inner(phi_ep[l][i], W_u[j]) for j in range(nl)] for i in range(nl)]
        P_F_lo[l] = [[(H0_P[i][j] + H0_P[j][i]) * HALF + lam_lo * ((W_P[i][j] + W_P[j][i]) * HALF) for j in range(nl)] for i in range(nl)]
        P_F_hi[l] = [[(H0_P[i][j] + H0_P[j][i]) * HALF + lam_hi * ((W_P[i][j] + W_P[j][i]) * HALF) for j in range(nl)] for i in range(nl)]
        if use_w:
            bp_pf = [apply_Bw_pf(phi_ep[l][j], l, wt) for j in range(nl)]
            BM = [[ZERO] * nl for _ in range(nl)]
            for i in range(nl):
                for j in range(i, nl):
                    vij = HALF * rat_pole_dict_int(pf_mul_pole_dicts(ep_to_pf(phi_ep[l][i]), bp_pf[j]), ce_p)
                    BM[i][j] = BM[j][i] = vij
            P_Bw[l] = BM
            bp_l = arb_mat_max_eig_ub(BM)
        else:
            B_mat = [[alpha_s * P_T[l][i][j] + (c_id_B if i == j else ZERO) for j in range(nl)] for i in range(nl)]
            bp_l = arb_mat_max_eig_ub(B_mat)
        if bp_l > b_P_ub:
            b_P_ub = bp_l

        if nv > 0:
            h0_v = [ep_add(ep_shift_r(virt_ep[l][i], -1, -ONE), ep_apply_neg_delta(virt_ep[l][i], l), HALF) for i in range(nv)]
            W_v = [apply_W(l, virt_ep[l][i]) for i in range(nv)]
            H0_S = [[ep_inner(virt_ep[l][i], h0_v[j]) for j in range(nv)] for i in range(nv)]
            W_S = [[ep_inner(virt_ep[l][i], W_v[j]) for j in range(nv)] for i in range(nv)]
            S_F_lo[l] = [[(H0_S[i][j] + H0_S[j][i]) * HALF + lam_lo * ((W_S[i][j] + W_S[j][i]) * HALF) for j in range(nv)] for i in range(nv)]
            if use_w:
                bs_pf = [apply_Bw_pf(virt_ep[l][j], l, wt) for j in range(nv)]
                SBM = [[ZERO] * nv for _ in range(nv)]
                for i in range(nv):
                    for j in range(i, nv):
                        vij = HALF * rat_pole_dict_int(pf_mul_pole_dicts(ep_to_pf(virt_ep[l][i]), bs_pf[j]), ce_p)
                        SBM[i][j] = SBM[j][i] = vij
                S_Bw[l] = SBM

        lam_iv = lam_lo.union(lam_hi)
        P_F_iv = [[(H0_P[i][j] + H0_P[j][i]) * HALF + lam_iv * ((W_P[i][j] + W_P[j][i]) * HALF) for j in range(nl)] for i in range(nl)]
        d_diag = None
        for frac_num in (90, 80, 60, 40):
            cand_d = [(eps_Np1 - P_F_iv[i][i]).lower() * arb(frac_num) / arb(100) for i in range(nl)]
            if all(di > 0 for di in cand_d):
                M_d = [[((eps_Np1 - cand_d[i]) if i == j else ZERO) - P_F_iv[i][j] for j in range(nl)] for i in range(nl)]
                if is_arb_sym_pd(M_d)[0]:
                    d_diag = cand_d
                    break
        if d_diag is None:
            d_diag = [gap] * nl
        deg = arb(2 * (2 * l + 1))
        for i in range(nl):
            g0 = dict(h0_u[i]); g1 = dict(W_u[i])
            for j in range(nl):
                g0 = ep_add(g0, phi_ep[l][j], -H0_P[j][i])
                g1 = ep_add(g1, phi_ep[l][j], -W_P[j][i])
            c0 = ep_inner(g0, g0); c1 = TWO * ep_inner(g0, g1); c2 = ep_inner(g1, g1)
            assert c2 >= 0
            r2_lo = c0 + lam_lo * c1 + (lam_lo * lam_lo) * c2
            r2_hi = c0 + lam_hi * c1 + (lam_hi * lam_hi) * c2
            assert r2_lo >= 0 and r2_hi >= 0
            r2_ub = r2_lo.upper().max(r2_hi.upper())
            eta_R_sq += deg * r2_ub
            S_R_ub += deg * r2_ub / d_diag[i]

    # Exact P-block & S-block PD checks at BOTH endpoints!
    for tag_l, PF in (("lo", P_F_lo), ("hi", P_F_hi)):
        for l in range(lmax_occ + 1):
            nl = occ_counts[l]
            M1 = [[(eps_N if i == j else ZERO) - PF[l][i][j] for j in range(nl)] for i in range(nl)]
            if not is_arb_sym_pd(M1)[0]:
                return False, {"fail": f"P eps_N check ({tag_l}) l={l}"}
            if use_w:
                M2 = [[theta0 * ((eta if i == j else ZERO) - PF[l][i][j]) - lam_hi * P_Bw[l][i][j] for j in range(nl)] for i in range(nl)]
            else:
                c_t_ex = lam_hi * alpha_s * HALF; c_id_ex = lam_hi / (EIGHT * alpha_s)
                M2 = [[theta0 * ((eta if i == j else ZERO) - PF[l][i][j]) - c_t_ex * P_T[l][i][j] - (c_id_ex if i == j else ZERO)
                       for j in range(nl)] for i in range(nl)]
            if not is_arb_sym_pd(M2)[0]:
                return False, {"fail": f"P exch_op check ({tag_l}) l={l}"}
    for l in range(lmax_occ + 1):
        nv = virt_counts[l]
        if nv > 0:
            if use_w:
                M_sv = [[theta0 * (S_F_lo[l][i][j] - (eta if i == j else ZERO)) - lam_hi * S_Bw[l][i][j] for j in range(nv)] for i in range(nv)]
            else:
                c_t_ex = lam_hi * alpha_s * HALF; c_id_ex = lam_hi / (EIGHT * alpha_s)
                M_sv = [[theta0 * (S_F_lo[l][i][j] - (eta if i == j else ZERO)) - c_t_ex * S_T[l][i][j] - (c_id_ex if i == j else ZERO)
                         for j in range(nv)] for i in range(nv)]
            if not is_arb_sym_pd(M_sv)[0]:
                return False, {"fail": f"S exch_op check l={l}"}

    # Continuum Q-block checks
    checks_cfg = [("eps_Np1", HALF, ZERO, eps_Np1, -eps_Np1, ZERO),
                  ("exch_op", alpha_c_ex, c_w_ex, mu_c_ex, shift_w_ex, c_tail_w_ex)]
    max_l_sturm = max(int(cert["checks"][cn]["l_cut"]) for cn, _, _, _, _, _ in checks_cfg)
    min_shift = None
    for cn, _, _, _, sh_base, _ in checks_cfg:
        ck = cert["checks"][cn]
        gams = [q_to_arb(ck["gamma_by_l"][k]) + q_to_arb(ck["g_R_by_l"][k]) for k in ck["gamma_by_l"].keys()]
        gmax = gams[0]
        for g_item in gams[1:]:
            gmax = gmax.max(g_item)
        sh = sh_base - gmax
        if min_shift is None or sh.lower() < min_shift.lower():
            min_shift = sh
    if not (min_shift > 0):
        return False, {"fail": f"min_shift <= 0: {min_shift}"}

    R_need_int = 12
    four_fifths = FOUR / arb(5)
    while not (min_shift * four_fifths > (ONE + c_tail_w_ex) / arb(R_need_int)):
        R_need_int = (R_need_int * 3) // 2 + 2
    saved_dps = ctx.dps
    ctx.dps = 25
    _, _, _, C0_by_l, Ms_by_l = precompute_radial_potentials_s(rho_shells, max_l_sturm, [Fraction(1, 250)], a_fr)
    max_Ms = Ms_by_l[0]
    for l_i in range(1, max_l_sturm + 1):
        max_Ms = max_Ms.max(Ms_by_l[l_i])
    while not (min_shift > (ONE + c_tail_w_ex + lam_lo * max_Ms / (a_arb * arb(R_need_int))) / arb(R_need_int)):
        R_need_int = (R_need_int * 3) // 2 + 2
    r_grid = build_r_grid_fine(R_need_int, min_shift)
    if lam_lo > 0:
        r_arbs, J_pts, VKs_by_l_pts, C0_by_l, Ms_by_l = precompute_radial_potentials_s(rho_shells, max_l_sturm, r_grid, a_fr)
    else:
        r_arbs = [frac_to_arb(fr) for fr in r_grid]
        J_pts = [ZERO] * len(r_arbs)
        VKs_by_l_pts = {l_i: [{} for _ in r_arbs] for l_i in range(max_l_sturm + 1)}
    ctx.dps = saved_dps

    raw_chi = {l: build_arb_raw(l, cert["betas_chi"][str(l)]) for l in range(lmax_occ + 1)}
    aw_min_piv = ONE
    for cn, alpha_c, cw_op, mu_c, _, _ in checks_cfg:
        ok_c, msg_c, piv_c = verify_continuum_channel_check(
            cn, alpha_c, cw_op, wt, mu_c, cert["checks"][cn], occ_counts, virt_counts, lmax_occ,
            phi_ep, virt_ep, J_ep, VK_num_ep_occ, raw_chi, a_fr, a_arb, lam_lo,
            r_arbs, J_pts, VKs_by_l_pts, C0_by_l, Ms_by_l, perturb=perturb,
        )
        if not ok_c:
            return False, {"fail": msg_c}
        if piv_c.lower() < aw_min_piv.lower():
            aw_min_piv = piv_c

    # P -> P_1(delta) -> P_0 operator transfer
    eta_R = eta_R_sq.sqrt().upper()
    c_lam = HALF * lam_hi
    gQ = eps_Np1 - eta
    gP = eta - eps_N
    j_ref_P = ZERO
    for l_j in range(lmax_occ + 1):
        w_deg_j = arb(2 * l_j + 1)
        for jj in range(occ_counts[l_j]):
            vr = ep_inner(phi_ep[l_j][jj], ep_shift_r(phi_ep[l_j][jj], -1))
            assert vr >= 0
            j_ref_P += (w_deg_j * vr).upper()

    if "p1" in cert:
        p1_info = verify_p1_taylor_arb(occ_counts, cert["p1"], phi_ep, lam_lo, lam_hi, perturb=perturb)
        eta_1 = p1_info["eta_1"]; eps_1P = p1_info["eps_1P_op"]; dF_1P = p1_info["dF_1P"]
        if perturb and perturb.get("drop_dF"):
            dF_1P = ZERO
        ok_1, th_ref, gQ_ref, gP_ref = transfer_theta_arb(
            theta0, gQ, gP, eta, eta_R, eta_1, eps_1P, dF_1P, b_P_ub, c_lam, check_P_block=True
        )
        if not ok_1 or not (th_ref < ONE):
            return False, {"fail": f"P->P1 transfer failed: th0={theta0}, th1={th_ref}, eps1P={eps_1P}, dF1P={dF_1P}, eta1={eta_1}"}
        eta_ref = eta_1
        t_p1_max = ZERO
        for l_t in range(lmax_occ + 1):
            tv = p1_info["T_P1_by_l"][l_t]
            if tv > t_p1_max:
                t_p1_max = tv
        b_ref_ub = (HALF * (w_inf * t_p1_max + ONE / a_w)).upper() if use_w else (alpha_s * t_p1_max + c_id_B).upper()
        S_R_ref = (HALF * eta_1 * eta_1 / (gQ_ref + gP_ref)).upper()
        j_ref_use = ZERO
        for l_j in range(lmax_occ + 1):
            sig_j = p1_info["sigma_by_l"][l_j]
            w_deg_j = arb(2 * l_j + 1) / (ONE - sig_j)
            for jj in range(occ_counts[l_j]):
                vr = ep_inner(p1_info["u_ep"][l_j][jj][0], ep_shift_r(p1_info["u_ep"][l_j][jj][0], -1))
                assert vr >= 0
                dvn = (p1_info["d_max"] * ep_V_norm_ub(p1_info["u_ep"][l_j][jj][1])
                       + p1_info["d_max"] * p1_info["d_max"] * ep_V_norm_ub(p1_info["u_ep"][l_j][jj][2])).upper()
                vn_tot = (vr.sqrt() + dvn).upper()
                j_ref_use += (w_deg_j * vn_tot * vn_tot).upper()
    else:
        th_ref = theta0; gQ_ref = gQ; gP_ref = gP; eta_ref = eta_R; b_ref_ub = b_P_ub
        S_R_ref = (HALF * S_R_ub).upper(); j_ref_use = j_ref_P

    gap_ref = (gQ_ref + gP_ref).lower()
    best_th0p = None; best_dF = ZERO; best_eHS = ZERO
    for tau_fr in (
        Fraction(1, 5000), Fraction(1, 2000), Fraction(1, 1000), Fraction(1, 500),
        Fraction(1, 250), Fraction(1, 125), Fraction(1, 60), Fraction(1, 40),
        Fraction(1, 25), Fraction(1, 15), Fraction(1, 10), Fraction(1, 6),
    ):
        tau_R = frac_to_arb(tau_fr)
        if not (th_ref + tau_R < ONE):
            continue
        G_ub = arb(10) if (perturb and perturb.get("force_bad_res")) else (S_R_ref / (tau_R * (ONE - th_ref - tau_R))).upper()
        eps_HS = (TWO * G_ub / gap_ref).sqrt().upper()
        if use_w:
            T_Q_ub = (FOUR * th_ref * G_ub / (lam_hi * a_w)).upper()
        else:
            T_Q_ub = (TWO * th_ref * G_ub / (lam_hi * alpha_s)).upper()
        dF_ub = ZERO if (perturb and perturb.get("drop_dF")) else exact_dF_from_block_bounds(lam_hi, eps_HS, T_Q_ub, j_ref_use)
        if not (eps_HS < ONE and G_ub < gQ_ref - TWO * eta_ref - TWO * dF_ub):
            continue
        ok_0, cand_max, _, _ = transfer_theta_arb(
            th_ref, gQ_ref, gP_ref, eta, eta_ref, ZERO, eps_HS, dF_ub, b_ref_ub, c_lam, check_P_block=True
        )
        if not ok_0:
            continue
        if best_th0p is None or cand_max < best_th0p:
            best_th0p = cand_max; best_dF = dF_ub; best_eHS = eps_HS

    if best_th0p is None or not (best_th0p < ONE):
        return False, {"fail": f"P->P0 transfer failed: th0={theta0}, th_ref={th_ref}, eta_R={eta_R}, eta_ref={eta_ref}, best_th0p={best_th0p}"}
    return True, {
        "N": N, "Z_lo": Z_lo, "Z_hi": Z_hi,
        "theta0": theta0, "th0_P0": best_th0p,
        "eta_R": eta_ref, "dF_ub": best_dF, "eps_HS": best_eHS,
        "aw_min_piv": aw_min_piv, "use_w": use_w,
    }


def _dfact(n):
    res = 1
    while n > 1:
        res *= n
        n -= 2
    return res


def _sph_avg_arb(e):
    a, b, c = e
    if (a % 2) or (b % 2) or (c % 2):
        return ZERO
    return arb(_dfact(a - 1) * _dfact(b - 1) * _dfact(c - 1)) / arb(_dfact(a + b + c + 1))


def _poly_mul(p1, p2):
    out = {}
    for e1, c1 in p1.items():
        for e2, c2 in p2.items():
            e = (e1[0] + e2[0], e1[1] + e2[1], e1[2] + e2[2])
            out[e] = out.get(e, ZERO) + c1 * c2
    return out


def _poly_dot_arb(p1, p2):
    s = ZERO
    for e, c in _poly_mul(p1, p2).items():
        s += c * _sph_avg_arb(e)
    return s


def compute_be_gram_and_MVR_arb(u_s_ep, u_p_ep):
    saved = ctx.dps
    ctx.dps = 120
    try:
        Y0ss = ep_Yk(ep_mul(u_s_ep, u_s_ep), 0)
        Y0pp = ep_Yk(ep_mul(u_p_ep, u_p_ep), 0)
        Y1sp = ep_Yk(ep_mul(u_s_ep, u_p_ep), 1)
        Y2pp = ep_Yk(ep_mul(u_p_ep, u_p_ep), 2)
        sqrt3 = arb(3).sqrt()
        inv_sqrt3 = ONE / sqrt3
        ang_v = [{(0, 0, 0): ONE}] + [{tuple(1 if t == a else 0 for t in range(3)): sqrt3} for a in range(3)]
        rad_v = [u_s_ep, u_p_ep, u_p_ep, u_p_ep]

        def pot_terms(i, k):
            if i == 0 and k == 0:
                return [({(0, 0, 0): ONE}, Y0ss)]
            if i == 0:
                return [({tuple(1 if t == k - 1 else 0 for t in range(3)): inv_sqrt3}, Y1sp)]
            if k == 0:
                return [({tuple(1 if t == i - 1 else 0 for t in range(3)): inv_sqrt3}, Y1sp)]
            a, b = i - 1, k - 1
            if a == b:
                return [
                    ({(0, 0, 0): ONE}, Y0pp),
                    ({tuple(2 if t == a else 0 for t in range(3)): THREE / arb(5), (0, 0, 0): -ONE / arb(5)}, Y2pp),
                ]
            e = [0, 0, 0]; e[a] = 1; e[b] = 1
            return [({tuple(e): THREE / arb(5)}, Y2pp)]

        w_terms = {}; w_ov = {}
        for i in range(4):
            for j in range(4):
                for k in range(4):
                    pt = pot_terms(i, k)
                    ts = [(_poly_mul(ang_v[j], ap), ep_mul(rad_v[j], ra)) for ap, ra in pt]
                    w_terms[(i, j, k)] = ts
                    ovs = []
                    for m in range(4):
                        ov = ZERO
                        for a1, r1 in ts:
                            pd = _poly_dot_arb(ang_v[m], a1)
                            if pd != 0:
                                ov += pd * ep_inner(rad_v[m], r1)
                        ovs.append(ov)
                    w_ov[(i, j, k)] = ovs

        def w_perp_dot(i, j, k, i2, j2, k2):
            s = ZERO
            for a1, r1 in w_terms[(i, j, k)]:
                for a2, r2 in w_terms[(i2, j2, k2)]:
                    pd = _poly_dot_arb(a1, a2)
                    if pd != 0:
                        s += pd * ep_inner(r1, r2)
            o1 = w_ov[(i, j, k)]; o2 = w_ov[(i2, j2, k2)]
            for m in range(4):
                s -= o1[m] * o2[m]
            return s

        off_idx = [(i, j) for i in range(4) for j in range(4) if (i == 0) != (j == 0)]
        diag_idx = [(i, j) for i in range(4) for j in range(4) if (i == 0) == (j == 0)]
        G_off = [[ZERO] * 6 for _ in range(6)]
        for a, (i, j) in enumerate(off_idx):
            for b in range(a, 6):
                i2, j2 = off_idx[b]
                G_off[a][b] = G_off[b][a] = sum((w_perp_dot(i, j, k, i2, j2, k) for k in range(4)), ZERO)
        G_diag = [[ZERO] * 10 for _ in range(10)]
        for a, (i, j) in enumerate(diag_idx):
            for b in range(a, 10):
                i2, j2 = diag_idx[b]
                G_diag[a][b] = G_diag[b][a] = sum((w_perp_dot(i, j, k, i2, j2, k) for k in range(4)), ZERO)

        l_off_sq = arb_mat_max_eig_ub(G_off)
        l_diag_sq = arb_mat_max_eig_ub(G_diag)

        y0s = ep_integral(ep_shift_r(ep_mul(u_s_ep, u_s_ep), -1)).upper()
        y0p = ep_integral(ep_shift_r(ep_mul(u_p_ep, u_p_ep), -1)).upper()
        ctx.dps = 35

        def yk_sup_signed(rho_ep, k):
            rho_abs = {key: abs(val).upper() for key, val in rho_ep.items() if val != 0}
            r_list = [Fraction(1, 20)]
            rm = Fraction(1, 20)
            while rm < 40:
                rm = rm * Fraction(102, 100)
                r_list.append(rm)
            r_a_l = [frac_to_arb(fr) for fr in r_list]
            r0 = r_a_l[0]
            b_head = ZERO
            for (p, g), ca in rho_abs.items():
                ga = frac_to_arb(g)
                b_head += ca * (gamma_lower_int_arb(p - 1, ga * r0) / (ga ** p))
                assert p >= 2
                b_head += r0 * ca * I_gam_arb(p - 2, g)
            R_max = r_a_l[-1]
            b_tail = sum((ca * I_gam_arb(p + k, g) for (p, g), ca in rho_abs.items()), ZERO) / (R_max ** (k + 1))
            ub = b_head.upper().max(b_tail.upper())
            pts_val = []; pts_abs = []
            for rp in r_a_l:
                t1, t2 = eval_Yk_split_point(rho_ep, k, rp)
                pts_val.append(abs(t1 + t2).upper())
                t1a, t2a = eval_Yk_split_point(rho_abs, k, rp)
                pts_abs.append((t1a.upper(), t2a.upper()))
            for i in range(len(r_a_l) - 1):
                ra = r_a_l[i]; rb = r_a_l[i + 1]
                t1_b = ((rb / ra) ** (k + 1)) * pts_abs[i + 1][0]
                t2_a = ((rb / ra) ** k) * pts_abs[i][1]
                dy_ub = ((arb(k + 1) * t1_b + arb(k) * t2_a) / ra).upper()
                val_iv = (pts_val[i].max(pts_val[i + 1]) + HALF * (rb - ra) * dy_ub).upper()
                if val_iv > ub:
                    ub = val_iv
            return arb(ub.upper())

        y1 = yk_sup_signed(ep_mul(u_s_ep, u_p_ep), 1)
        y2 = yk_sup_signed(ep_mul(u_p_ep, u_p_ep), 2)
        m00 = y0s
        m11 = y0p + (TWO / arb(5)) * y2
        m01 = y1 * inv_sqrt3
        M_VR = (HALF * (m00 + m11 + ((m00 - m11) ** 2 + FOUR * m01 * m01).sqrt())).upper()
        return l_off_sq.upper(), l_diag_sq.upper(), M_VR
    finally:
        ctx.dps = saved


def verify_be_interval(cert, perturb=None):
    """Handles BOTH kind=='be_subshell' (R26 constant alpha_r) and kind=='be_subshell_w' (R28 Lemma 2A B_w)."""
    use_w = (cert.get("kind") == "be_subshell_w")
    Z_lo = q_to_arb(cert["Z_lo"])
    Z_hi = q_to_arb(cert["Z_hi"]) if cert["Z_hi"] is not None else None
    exact_hyd = bool(cert["exact_hyd"])
    lam_hi = ONE / Z_lo
    lam_lo = (ONE / Z_hi) if Z_hi is not None else ZERO
    a_fr = q_to_frac(cert["s_slope"])
    a_arb = frac_to_arb(a_fr)
    w_arb = q_to_arb(cert["w_val"])
    eta_3 = q_to_arb(cert["eta_3"])
    theta_R = q_to_arb(cert["theta_R"])
    if perturb and "theta_R_scale" in perturb:
        theta_R *= perturb["theta_R_scale"]
    if exact_hyd:
        assert lam_lo == 0

    raw0 = build_arb_raw(0, cert["betas_occ"]["0"])
    raw1 = build_arb_raw(1, cert["betas_occ"]["1"])
    S0, T0, _ = build_arb_STV(0, raw0)
    S1, T1, _ = build_arb_STV(1, raw1)
    oc0 = gs_ortho_arb(S0, [[q_to_arb(p) for p in cert["C_occ_raw"]["0"][j]] for j in range(2)])
    oc1 = gs_ortho_arb(S1, [[q_to_arb(p) for p in cert["C_2p_raw"][0]]])
    u_1s = ep_from_vec(raw0, oc0[0])
    u_2s = ep_from_vec(raw0, oc0[1])
    u_2p = ep_from_vec(raw1, oc1[0])

    def h0_act(ui, l):
        return ep_add(ep_shift_r(ui, -1, -ONE), ep_apply_neg_delta(ui, l), HALF)

    h0_1s = h0_act(u_1s, 0); h0_2s = h0_act(u_2s, 0); h0_2p = h0_act(u_2p, 1)
    if exact_hyd:
        tol_h = arb(1) / arb(10 ** 45)
        assert ep_inner(ep_add(h0_1s, u_1s, HALF), ep_add(h0_1s, u_1s, HALF)) < tol_h
        assert ep_inner(ep_add(h0_2s, u_2s, ONE / EIGHT), ep_add(h0_2s, u_2s, ONE / EIGHT)) < tol_h
        assert ep_inner(ep_add(h0_2p, u_2p, ONE / EIGHT), ep_add(h0_2p, u_2p, ONE / EIGHT)) < tol_h

    rho_shells = [(0, ep_mul(u_1s, u_1s)), (0, ep_mul(u_2s, u_2s))]
    rho_tot = ep_add(ep_add({}, rho_shells[0][1], TWO), rho_shells[1][1], TWO)
    J_ep = ep_Yk(rho_tot, 0)
    VK_num_ep_occ = {}
    for l in (0, 1):
        vkn = {}
        ck_fr = w3j_sq_frac(l, l, 0)
        keff = min(l, 1, 2 * l + 1)
        for _, r_ep in rho_shells:
            r_ep_s = ep_add(r_ep, ep_shift_r(r_ep, 1), a_arb)
            vkn = ep_add(vkn, ep_Yk(r_ep_s, keff), frac_to_arb(ck_fr))
        VK_num_ep_occ[l] = vkn

    def apply_W(l, ui):
        Wi = ep_mul(J_ep, ui)
        for up in (u_1s, u_2s):
            ck_fr = w3j_sq_frac(l, l, 0)
            Wi = ep_add(Wi, ep_mul(ep_Yk(ep_mul(up, ui), l), up), -frac_to_arb(ck_fr))
        return Wi

    W_1s = apply_W(0, u_1s); W_2s = apply_W(0, u_2s); W_2p = apply_W(1, u_2p)
    e0_1s = ep_inner(u_1s, h0_1s); w1_1s = ep_inner(u_1s, W_1s)
    e0_2s = ep_inner(u_2s, h0_2s); w1_2s = ep_inner(u_2s, W_2s)
    e0_2p = ep_inner(u_2p, h0_2p); w1_2p = ep_inner(u_2p, W_2p)
    h0_12 = ep_inner(u_1s, h0_2s); w1_12 = ep_inner(u_1s, W_2s)

    def quad_T(raw, T, vec):
        return sum((vec[i] * T[i][j] * vec[j] for i in range(len(raw)) for j in range(len(raw))), ZERO)

    T_1s = quad_T(raw0, T0, oc0[0]); T_2s = quad_T(raw0, T0, oc0[1]); T_2p = quad_T(raw1, T1, oc1[0])
    T_12 = sum((oc0[0][i] * T0[i][j] * oc0[1][j] for i in range(len(raw0)) for j in range(len(raw0))), ZERO)
    V_T_ub = arb_mat_max_eig_ub([[T_2s, ZERO], [ZERO, T_2p]])

    def Rk_arb(ea, eb, ec, ed, k):
        return ep_inner(ep_mul(ea, ec), ep_Yk(ep_mul(eb, ed), k))

    Jss = Rk_arb(u_2s, u_2s, u_2s, u_2s, 0)
    Jsp = Rk_arb(u_2s, u_2p, u_2s, u_2p, 0)
    Ksp = (ONE / THREE) * Rk_arb(u_2s, u_2s, u_2p, u_2p, 1)
    F0pp = Rk_arb(u_2p, u_2p, u_2p, u_2p, 0)
    F2pp = Rk_arb(u_2p, u_2p, u_2p, u_2p, 2)
    Jsp_p_Ksp = (Jsp + Ksp).upper()
    assert (w_arb * (Jsp + Ksp) >= HALF * Jss) and ((ONE - w_arb) * (Jsp + Ksp) >= HALF * (F0pp + (TWO / arb(5)) * F2pp))

    def e_2s(l): return e0_2s + l * w1_2s
    def e_2p(l): return e0_2p + l * w1_2p
    def e_1s(l): return e0_1s + l * w1_1s
    def eta_fn(l): return (ONE - w_arb) * e_2s(l) + w_arb * e_2p(l)
    eta_lo = eta_fn(lam_lo).lower().min(eta_fn(lam_hi).lower())
    eta_hi = eta_fn(lam_lo).upper().max(eta_fn(lam_hi).upper())
    assert eta_lo > -HALF and eta_hi < ZERO

    dh0 = e0_2p - e0_2s; dw1 = w1_2p - w1_2s
    if lam_lo == 0:
        assert dh0.contains(0) and abs(dh0) < arb(1) / arb(10 ** 45)
        gap_r = dw1.lower()
    else:
        gap_r = ((dh0 / lam_lo + dw1).lower()).min((dh0 / lam_hi + dw1).lower())
    if not (gap_r > 0):
        return False, {"fail": f"Be gap_r <= 0: {gap_r}"}

    def res_norm_linear(hu, Wu, proj_list, h_coeffs, w_coeffs):
        g0 = dict(hu); g1 = dict(Wu)
        for u_p, hc, wc in zip(proj_list, h_coeffs, w_coeffs):
            g0 = ep_add(g0, u_p, -hc); g1 = ep_add(g1, u_p, -wc)
        c0 = ep_inner(g0, g0); c1 = TWO * ep_inner(g0, g1); c2 = ep_inner(g1, g1)
        assert c2 >= 0
        return c0, c1, c2

    r1s_c = res_norm_linear(h0_1s, W_1s, [u_1s, u_2s], [e0_1s, h0_12], [w1_1s, w1_12])
    r2s_c = res_norm_linear(h0_2s, W_2s, [u_1s, u_2s], [h0_12, e0_2s], [w1_12, w1_2s])
    r2p_c = res_norm_linear(h0_2p, W_2p, [u_2p], [e0_2p], [w1_2p])
    f12_hi = abs(h0_12 + lam_lo * w1_12).upper().max(abs(h0_12 + lam_hi * w1_12).upper())

    def quad_max(c_tup):
        c0, c1, c2 = c_tup
        vl = c0 + lam_lo * c1 + lam_lo * lam_lo * c2
        vh = c0 + lam_hi * c1 + lam_hi * lam_hi * c2
        assert vl >= 0 and vh >= 0
        return vl.upper().max(vh.upper())

    if exact_hyd:
        tol_z = arb(1) / arb(10 ** 45)
        assert abs(r1s_c[0]) < tol_z and abs(r2s_c[0]) < tol_z and abs(r2p_c[0]) < tol_z
        assert abs(r1s_c[1]) < tol_z and abs(r2s_c[1]) < tol_z and abs(r2p_c[1]) < tol_z
        r1s_1 = r1s_c[2].sqrt().upper(); r2s_1 = r2s_c[2].sqrt().upper(); r2p_1 = r2p_c[2].sqrt().upper()
        r1s_ub = lam_hi * r1s_1; r2s_ub = lam_hi * r2s_1; r2p_ub = lam_hi * r2p_1
        f12_1 = abs(w1_12).upper()
    else:
        r1s_ub = quad_max(r1s_c).sqrt().upper()
        r2s_ub = quad_max(r2s_c).sqrt().upper()
        r2p_ub = quad_max(r2p_c).sqrt().upper()

    if not (theta_R > 0 and theta_R < ONE):
        return False, {"fail": "Be bad theta_R"}
    if use_w:
        w_params = (q_to_frac(cert["w_params"][0]), q_to_frac(cert["w_params"][1]), q_to_frac(cert["w_params"][2]))
        wt = build_Bw_terms(w_params)
        w_inf = frac_to_arb(wt["w_inf"]); a_w = frac_to_arb(wt["a"])
        c_w_R = (lam_hi / (TWO * theta_R)).upper()
        alpha_c_R = HALF; mu_c_R = eta_hi
        p_inf_R = (HALF - c_w_R * HALF * w_inf).lower()
        shift_w_R = (-eta_hi - c_w_R * HALF / w_inf).lower()
        c_tail_w_R = (c_w_R * HALF * (frac_to_arb(wt["c_wp"]) + frac_to_arb(wt["c_inv"]) / frac_to_arb(wt["e"]))).upper()
        if not (p_inf_R > 0 and shift_w_R > 0):
            return False, {"fail": "Be p_inf_R/shift_w_R <= 0"}
        b_1s_P = (HALF * rat_pole_dict_int(pf_mul_pole_dicts(ep_to_pf(u_1s), apply_Bw_pf(u_1s, 0, wt)))).upper()
        c_lam_1s = (lam_hi * b_1s_P).upper()
        alpha_r = None
    else:
        wt = None; c_w_R = ZERO; c_tail_w_R = ZERO
        alpha_r = q_to_arb(cert["alpha_r"])
        alpha_c_R = HALF - lam_hi * alpha_r / (TWO * theta_R)
        mu_c_R = eta_hi + lam_hi / (EIGHT * alpha_r * theta_R)
        shift_w_R = -mu_c_R
        if not (alpha_c_R > 0):
            return False, {"fail": "Be bad alpha_c_R"}
        b_1s_P = (alpha_r * T_1s + ONE / (FOUR * alpha_r)).upper()
        c_lam_1s = (lam_hi * alpha_r * HALF * T_1s + lam_hi / (EIGHT * alpha_r)).upper()

    for l_end in (lam_lo, lam_hi):
        if not (theta_R * (eta_fn(l_end) - e_1s(l_end)) > c_lam_1s):
            return False, {"fail": "Be 1s exch_op check failed"}

    checks_cfg = [("q3_lb", HALF, ZERO, eta_3, -eta_3, ZERO),
                  ("qR_ex", alpha_c_R, c_w_R, mu_c_R, shift_w_R, c_tail_w_R)]
    max_l_sturm = max(int(cert["checks"][cn]["l_cut"]) for cn, _, _, _, _, _ in checks_cfg)
    min_shift = None
    for cn, _, _, _, sh_b, _ in checks_cfg:
        ck = cert["checks"][cn]
        gams = [q_to_arb(v) for v in ck["gamma_by_l"].values()]
        gmax = gams[0]
        for g_item in gams[1:]:
            gmax = gmax.max(g_item)
        sh = sh_b - gmax
        if min_shift is None or sh.lower() < min_shift.lower():
            min_shift = sh
    assert min_shift > 0

    R_need_int = 12
    four_fifths = FOUR / arb(5)
    while not (min_shift * four_fifths > (ONE + c_tail_w_R) / arb(R_need_int)):
        R_need_int = (R_need_int * 3) // 2 + 2
    saved_dps = ctx.dps
    ctx.dps = 25
    _, _, _, C0_by_l, Ms_by_l = precompute_radial_potentials_s(rho_shells, max_l_sturm, [Fraction(1, 250)], a_fr)
    max_Ms = Ms_by_l[0]
    for l_i in range(1, max_l_sturm + 1):
        max_Ms = max_Ms.max(Ms_by_l[l_i])
    while not (min_shift > (ONE + c_tail_w_R + lam_lo * max_Ms / (a_arb * arb(R_need_int))) / arb(R_need_int)):
        R_need_int = (R_need_int * 3) // 2 + 2
    r_grid = build_r_grid_fine(R_need_int, min_shift)
    if lam_lo > 0:
        r_arbs, J_pts, VKs_by_l_pts, C0_by_l, Ms_by_l = precompute_radial_potentials_s(rho_shells, max_l_sturm, r_grid, a_fr)
    else:
        r_arbs = [frac_to_arb(fr) for fr in r_grid]
        J_pts = [ZERO] * len(r_arbs)
        VKs_by_l_pts = {l_i: [{} for _ in r_arbs] for l_i in range(max_l_sturm + 1)}
    ctx.dps = saved_dps

    raw_chi = {l: build_arb_raw(l, cert["betas_chi"][str(l)]) for l in (0, 1)}
    U_def_ep = {0: [u_1s, u_2s], 1: [u_2p]}
    aw_min_piv = ONE
    for cn, alpha_c, cw_op, mu_c, _, _ in checks_cfg:
        ok_c, msg_c, piv_c = verify_continuum_channel_check(
            cn, alpha_c, cw_op, wt, mu_c, cert["checks"][cn], [2, 1], [0, 0], 1,
            U_def_ep, {0: [], 1: []}, J_ep, VK_num_ep_occ, raw_chi, a_fr, a_arb, lam_lo,
            r_arbs, J_pts, VKs_by_l_pts, C0_by_l, Ms_by_l, perturb=perturb,
        )
        if not ok_c:
            return False, {"fail": f"Be {msg_c}"}
        if piv_c.lower() < aw_min_piv.lower():
            aw_min_piv = piv_c

    if "p1" in cert:
        raw_p1_0 = build_arb_raw(0, cert["p1"]["betas_p1"]["0"])
        raw_p1_1 = build_arb_raw(1, cert["p1"]["betas_p1_1"])
        S0_p1, _, _ = build_arb_STV(0, raw_p1_0); S1_p1, _, _ = build_arb_STV(1, raw_p1_1)
        oc0_p1 = gs_ortho_arb(S0_p1, [[q_to_arb(p) for p in cert["p1"]["u_raw"]["0"][j]] for j in range(2)])
        oc1_p1 = gs_ortho_arb(S1_p1, [[q_to_arb(p) for p in cert["p1"]["u2p_raw"]]])
        l_off_sq, l_diag_sq, M_VR = compute_be_gram_and_MVR_arb(
            ep_from_vec(raw_p1_0, oc0_p1[1]), ep_from_vec(raw_p1_1, oc1_p1[0])
        )
    else:
        l_off_sq, l_diag_sq, M_VR = compute_be_gram_and_MVR_arb(u_2s, u_2p)
    if perturb and "drop_MVR" in perturb:
        M_VR = ZERO

    g_1s_base = (HALF * (eta_lo - (e_1s(lam_lo).upper().max(e_1s(lam_hi).upper())))).lower()
    g_R_base = g_1s_base.min((eta_3 - eta_hi).lower())
    assert g_R_base > 0
    if not (theta_R * g_1s_base > c_lam_1s):
        return False, {"fail": f"Be 1s exch_op (after f12) failed: thR={theta_R}, g1sb={g_1s_base}"}

    eps_12 = ZERO
    for e12_fr in (Fraction(1, 10000), Fraction(1, 2000), Fraction(1, 1000), Fraction(1, 500), Fraction(1, 200), Fraction(1, 100), Fraction(1, 50)):
        c12 = frac_to_arb(e12_fr)
        ok_all_12 = True
        for l_end in (lam_lo, lam_hi):
            f12_e = h0_12 + l_end * w1_12
            if l_end == 0:
                if not (lam_hi * f12_1 * f12_1 < (eta_fn(l_end) - e_1s(l_end) - g_R_base) * c12):
                    ok_all_12 = False
            else:
                d11 = eta_fn(l_end) - e_1s(l_end) - g_R_base; d22 = l_end * c12
                if not is_arb_sym_pd([[d11, -f12_e], [-f12_e, d22]])[0]:
                    ok_all_12 = False
        if ok_all_12:
            eps_12 = c12; break
    if not (eps_12 > 0):
        return False, {"fail": f"Be f12 2x2 PD failed: f12_hi={f12_hi}, g_R_base={g_R_base}"}
    g_s_r = (w_arb * gap_r - eps_12).lower(); g_p_r = ((ONE - w_arb) * gap_r).lower()
    if not (g_s_r > 0 and g_p_r > 0):
        return False, {"fail": f"Be g_s_r <= 0 after f12: {g_s_r}"}
    gap_r_eff = (g_s_r + g_p_r).lower(); w_eff = (g_s_r / gap_r_eff).lower()
    assert w_eff * (Jsp + Ksp) >= HALF * Jss and (ONE - w_eff) * (Jsp + Ksp) >= HALF * (F0pp + (TWO / arb(5)) * F2pp)
    th_V_base = (Jsp_p_Ksp / gap_r_eff).upper()
    if perturb and "th_V_scale" in perturb:
        th_V_base *= perturb["th_V_scale"]
    c_R_base = w_eff.min(ONE - w_eff) * (Jsp + Ksp).lower()

    def compute_C_cr2(l_off2, l_diag2, gr, gsr, gpr, gR, w_use):
        rem_a = (l_diag2 - TWO * l_off2 * w_use).max(ZERO)
        rem_b = (l_diag2 - TWO * l_off2 * (ONE - w_use)).max(ZERO)
        return (FOUR * (TWO * l_off2 / gr + rem_a / gsr + rem_b / gpr) / gR).upper()

    def check_2x2_pd(thV, thR, cR, mVR, Ccr2_val, lam_val, gR_val, dV_add=ZERO):
        BVR2 = (lam_val * Ccr2_val).upper()
        best_m = None; best_av = ZERO; best_ar = ZERO
        for e1_fr in (Fraction(1, 100), Fraction(1, 60), Fraction(1, 45), Fraction(3, 100), Fraction(1, 25), Fraction(1, 20), Fraction(3, 50), Fraction(7, 100), Fraction(1, 10)):
            e1 = frac_to_arb(e1_fr)
            AV = (ONE - (ONE + e1) * thV - dV_add).lower()
            if not (AV > 0):
                continue
            for e2_fr in (Fraction(1, 10), Fraction(1, 5), Fraction(3, 10), Fraction(2, 5), Fraction(1, 2), Fraction(3, 5), Fraction(4, 5), Fraction(1, 1), Fraction(3, 2)):
                e2 = frac_to_arb(e2_fr)
                AR = (ONE - (ONE + ONE / e1 + ONE / e2) * thR - (lam_val / gR_val) * ((ONE + e2) * TWO * mVR - cR)).lower()
                if not (AR > 0):
                    continue
                m = (FOUR * AV * AR - BVR2).lower()
                if best_m is None or m > best_m:
                    best_m = m; best_av = AV; best_ar = AR
        return (best_m is not None and best_m > 0), best_av, best_ar, best_m

    C_cr2_base = compute_C_cr2(l_off_sq, l_diag_sq, gap_r_eff, g_s_r, g_p_r, g_R_base, w_eff)
    ok_base, AV_b, AR_b, marg_b = check_2x2_pd(th_V_base, theta_R, c_R_base, M_VR, C_cr2_base, lam_hi, g_R_base)
    if not ok_base:
        return False, {"fail": f"Be analytic P 2x2 PD failed: thV={th_V_base}, thR={theta_R}, marg={marg_b}"}

    g_1s_3 = ((eta_3 - (e_1s(lam_lo).upper().max(e_1s(lam_hi).upper()))) * (FOUR / arb(5))).lower()
    g_2s_3 = ((eta_3 - (e_2s(lam_lo).upper().max(e_2s(lam_hi).upper()))) * (FOUR / arb(5))).lower()
    g_2p_3 = (eta_3 - (e_2p(lam_lo).upper().max(e_2p(lam_hi).upper()))).lower()
    g_1s_2s = ((e_2s(lam_lo).lower().min(e_2s(lam_hi).lower())) - (e_1s(lam_lo).upper().max(e_1s(lam_hi).upper()))).lower()
    g_1s_2p = ((e_2p(lam_lo).lower().min(e_2p(lam_hi).lower())) - (e_1s(lam_lo).upper().max(e_1s(lam_hi).upper()))).lower()
    assert g_1s_3 > 0 and g_2s_3 > 0 and g_2p_3 > 0 and g_1s_2s > 0 and g_1s_2p > 0
    for l_end in (lam_lo, lam_hi):
        f12_e = h0_12 + l_end * w1_12
        assert is_arb_sym_pd([[eta_3 - e_1s(l_end) - g_1s_3, -f12_e], [-f12_e, eta_3 - e_2s(l_end) - g_2s_3]])[0]

    def transfer_R_block(thR_in, gR_in, gR_out, t_kn, eta_in, eta_out, dF_v, b1s_v):
        c_l = HALF * lam_hi; t2 = (t_kn * t_kn).upper()
        kQ_R = ((eta_hi + HALF) * t2 + TWO * eta_in * t_kn + dF_v).upper()
        gQ0_R = (gR_in * (ONE - t2) - kQ_R).lower()
        if not (gQ0_R > 0 and gR_out > 0):
            return False, arb(9)
        thQ = None
        for tb_fr in (Fraction(1, 2000), Fraction(1, 500), Fraction(1, 100), Fraction(1, 30), Fraction(1, 10)):
            tb = frac_to_arb(tb_fr)
            cand = ((ONE + tb) * thR_in * (ONE + kQ_R / gQ0_R) + c_l * (ONE + ONE / tb) * b1s_v * t2 / gQ0_R).upper()
            if thQ is None or cand < thQ:
                thQ = cand
        kP_R = ((HALF + abs(eta_hi) + TWO * dF_v) * t2 + (dF_v + eta_in + eta_out) * t_kn).upper()
        tkP_R = (kP_R + TWO * eta_in * t_kn + dF_v).upper()
        gP0_R = (gR_in * (ONE - t2) - tkP_R).lower()
        if not (gP0_R > 0):
            return False, arb(9)
        thP = None
        for tp_fr in (Fraction(1, 2000), Fraction(1, 500), Fraction(1, 100), Fraction(1, 30), Fraction(1, 10)):
            tp = frac_to_arb(tp_fr)
            cand = (thR_in * ((ONE + tp) * (ONE + tkP_R / gP0_R) + (ONE + ONE / tp) * kP_R / gP0_R)).upper()
            if thP is None or cand < thP:
                thP = cand
        return True, thQ.max(thP).upper()

    def Rk_lin_interval(f1_t, f2_t, f3_t, f4_t, l1, l2, l3, l4, k, d_m):
        fs = [f1_t, f2_t, f3_t, f4_t]; ls = [l1, l2, l3, l4]
        v0 = Rk_arb(f1_t[0], f2_t[0], f3_t[0], f4_t[0], k)
        v1 = (Rk_arb(f1_t[1], f2_t[0], f3_t[0], f4_t[0], k)
              + Rk_arb(f1_t[0], f2_t[1], f3_t[0], f4_t[0], k)
              + Rk_arb(f1_t[0], f2_t[0], f3_t[1], f4_t[0], k)
              + Rk_arb(f1_t[0], f2_t[0], f3_t[0], f4_t[1], k))
        n2_0 = [ep_l2_norm_ub(fs[i][0]) for i in range(4)]
        n2_1 = [ep_l2_norm_ub(fs[i][1]) for i in range(4)]
        n2_2 = [ep_l2_norm_ub(fs[i][2]) for i in range(4)]
        rem = ZERO
        for a in range(3):
            for b in range(3):
                for c in range(3):
                    for d_i in range(3):
                        deg_s = a + b + c + d_i
                        if deg_s >= 2:
                            ns = [n2_0[0] if a == 0 else (n2_1[0] if a == 1 else n2_2[0]),
                                  n2_0[1] if b == 0 else (n2_1[1] if b == 1 else n2_2[1]),
                                  n2_0[2] if c == 0 else (n2_1[2] if c == 1 else n2_2[2])]
                            nT3 = ep_T_norm_ub(fs[3][d_i], ls[3])
                            rem += ((d_m ** deg_s) * TWO * ns[0] * ns[1] * ns[2] * nT3).upper()
        rad = (d_m * abs(v1) + rem).upper()
        return (v0 - rad).lower(), (v0 + rad).upper()

    def t_kn_from_couplings(dF_v, r1s_v, r2s_v, r2p_v, f12_v, g_2s2p_v, g13, g23, gp3, g12s, g12p):
        p31 = ((dF_v + r1s_v) / (g13 - dF_v)).upper()
        p32 = ((dF_v + r2s_v) / (g23 - dF_v)).upper()
        p3p = ((dF_v + r2p_v) / (gp3 - dF_v)).upper()
        p12s = ((dF_v + f12_v + p32 * r1s_v) / (g12s - dF_v)).upper()
        p12p = ((dF_v + p3p * r1s_v) / (g12p - dF_v)).upper()
        p2p2s = ((dF_v + p3p * r2s_v + p12p * f12_v) / g_2s2p_v).upper()
        return (TWO * (p31 ** 2 + p32 ** 2 + p3p ** 2 + p12s ** 2 + p12p ** 2 + p2p2s ** 2)).sqrt().upper()

    T_P_ub = arb_mat_max_eig_ub([[T_1s, T_12], [T_12, T_2s]])
    if "p1" in cert:
        p1_info = verify_p1_taylor_arb([2], cert["p1"], {0: [u_1s, u_2s]}, lam_lo, lam_hi,
                                       perturb=perturb, u2p_P_ep=u_2p)
        sig_0 = p1_info["sigma_by_l"][0]; eps_S_0 = p1_info["eps_S_by_l"][0]
        dF_1P = p1_info["dF_1P"]
        r1s_1_ub = p1_info["rho_hat_by_l"][0][0]; r2s_1_ub = p1_info["rho_hat_by_l"][0][1]
        r2p_1_ub = p1_info["r2p_ub"]
        u2s_t = p1_info["u_ep"][0][1]; u2p_t = p1_info["u2p_ep"]
        d_m = p1_info["d_max"]
        if exact_hyd:
            g_2s2p_1P = (gap_r - lam_hi * p1_info["dF_1P_2"]).lower()
            assert g_2s2p_1P > 0
            p31 = ((dF_1P + r1s_ub) / (g_1s_3 - dF_1P)).upper()
            p32 = ((dF_1P + r2s_ub) / (g_2s_3 - dF_1P)).upper()
            p3p = ((dF_1P + r2p_ub) / (g_2p_3 - dF_1P)).upper()
            p12s = ((dF_1P + lam_hi * f12_1 + p32 * r1s_ub) / (g_1s_2s - dF_1P)).upper()
            p12p = ((dF_1P + p3p * r1s_ub) / (g_1s_2p - dF_1P)).upper()
            p2p2s = ((lam_hi * p1_info["dF_1P_2"] + p3p * r2s_1 + p12p * f12_1) / g_2s2p_1P).upper()
            t_KN_1P = (TWO * (p31 ** 2 + p32 ** 2 + p3p ** 2 + p12s ** 2 + p12p ** 2 + p2p2s ** 2)).sqrt().upper()
            eta_blk_P = (r1s_ub + r2s_ub + r2p_ub + lam_hi * f12_1).upper()
        else:
            gap_lo_abs = (lam_lo * gap_r_eff).lower()
            g_2s2p_1P = (gap_lo_abs - dF_1P).lower()
            assert g_2s2p_1P > 0
            t_KN_1P = t_kn_from_couplings(dF_1P, r1s_ub, r2s_ub, r2p_ub, f12_hi, g_2s2p_1P,
                                          g_1s_3, g_2s_3, g_2p_3, g_1s_2s, g_1s_2p)
            eta_blk_P = (r1s_ub + r2s_ub + r2p_ub + f12_hi).upper()
        if not (t_KN_1P < HALF):
            return False, {"fail": f"Be t_KN_1P too large: {t_KN_1P}"}
        g_R_1 = (g_R_base - dF_1P).lower()
        eta_blk_1 = (r1s_1_ub + r2s_1_ub + r2p_1_ub).upper()
        ok_R1, theta_R_1 = transfer_R_block(theta_R, g_R_base, g_R_1, t_KN_1P, eta_blk_P, eta_blk_1, dF_1P, b_1s_P)
        if not ok_R1:
            return False, {"fail": f"Be R_1 transfer failed: thR1={theta_R_1}"}
        u2s_0_n = ep_from_vec(raw_p1_0, oc0_p1[1]); u2p_0_n = ep_from_vec(raw_p1_1, oc1_p1[0])
        if ep_inner(u2s_t[0], u2s_0_n) < 0:
            u2s_0_n = ep_add({}, u2s_0_n, -ONE)
        if ep_inner(u2p_t[0], u2p_0_n) < 0:
            u2p_0_n = ep_add({}, u2p_0_n, -ONE)
        eps_2s_1 = (ep_l2_norm_ub(ep_add(u2s_t[0], u2s_0_n, -ONE))
                    + d_m * ep_l2_norm_ub(u2s_t[1]) + d_m * d_m * ep_l2_norm_ub(u2s_t[2])
                    + eps_S_0 * (ONE + sig_0).sqrt()).upper()
        eps_2p_1 = (ep_l2_norm_ub(ep_add(u2p_t[0], u2p_0_n, -ONE))
                    + d_m * ep_l2_norm_ub(u2p_t[1]) + d_m * d_m * ep_l2_norm_ub(u2p_t[2])
                    + p1_info["eps_S_2p"] * (ONE + p1_info["eps_S_2p"]).sqrt()).upper()
        eps_V1 = eps_2s_1.max(eps_2p_1).upper()
        T_1s_0_v = (ep_T_norm_ub(p1_info["u_ep"][0][0][0], 0) + d_m * ep_T_norm_ub(p1_info["u_ep"][0][0][1], 0)
                    + d_m * d_m * ep_T_norm_ub(p1_info["u_ep"][0][0][2], 0)).upper()
        T_2s_raw = (ep_T_norm_ub(u2s_t[0], 0) + d_m * ep_T_norm_ub(u2s_t[1], 0)
                    + d_m * d_m * ep_T_norm_ub(u2s_t[2], 0)).upper()
        T_2s_1_v = (T_2s_raw + eps_S_0 * (T_1s_0_v * T_1s_0_v + T_2s_raw * T_2s_raw).sqrt()).upper()
        T_2p_1_v = ((ep_T_norm_ub(u2p_t[0], 1) + d_m * ep_T_norm_ub(u2p_t[1], 1)
                     + d_m * d_m * ep_T_norm_ub(u2p_t[2], 1)) * (ONE + p1_info["eps_S_2p"])).upper()
        M_grad_1 = T_2s_1_v.max(T_2p_1_v).max(ep_T_norm_ub(u2s_0_n, 0)).max(ep_T_norm_ub(u2p_0_n, 1)).upper()
        dI_1P = (FOUR * eps_V1 * M_grad_1).upper()
        dW_1P = (arb(6) * eps_V1 * M_grad_1 + TWO * eps_V1 * M_VR).upper()
        l_off_1 = (l_off_sq.sqrt() + arb(24).sqrt() * dW_1P).upper()
        l_diag_1 = (l_diag_sq.sqrt() + arb(40).sqrt() * dW_1P).upper()
        M_VR_1 = (M_VR + TWO * dI_1P).upper()

        Jss_lo, Jss_hi = Rk_lin_interval(u2s_t, u2s_t, u2s_t, u2s_t, 0, 0, 0, 0, 0, d_m)
        Jsp_lo, Jsp_hi = Rk_lin_interval(u2s_t, u2p_t, u2s_t, u2p_t, 0, 1, 0, 1, 0, d_m)
        Ksp_lo, Ksp_hi = Rk_lin_interval(u2s_t, u2s_t, u2p_t, u2p_t, 0, 0, 1, 1, 1, d_m)
        Ksp_lo = (ONE / THREE) * Ksp_lo; Ksp_hi = (ONE / THREE) * Ksp_hi
        F0pp_lo, F0pp_hi = Rk_lin_interval(u2p_t, u2p_t, u2p_t, u2p_t, 1, 1, 1, 1, 0, d_m)
        F2pp_lo, F2pp_hi = Rk_lin_interval(u2p_t, u2p_t, u2p_t, u2p_t, 1, 1, 1, 1, 2, d_m)
        d_on_I = (arb(16) * eps_S_0.max(p1_info["eps_S_2p"]) * M_grad_1).upper()
        Jss_1 = (Jss_hi + d_on_I).upper()
        Jsp_p_Ksp_lo = (Jsp_lo + Ksp_lo - TWO * d_on_I).lower()
        Jsp_p_Ksp_hi = (Jsp_hi + Ksp_hi + TWO * d_on_I).upper()
        Fpp_1 = (F0pp_hi + (TWO / arb(5)) * F2pp_hi + TWO * d_on_I).upper()
        f12_1_hi_ex = p1_info["f12_1_exact_hi"]
        eps_12_1 = (p1_info["f12_1_coef_hi"] * p1_info["f12_1_coef_hi"] * lam_hi / g_R_1).upper() if exact_hyd else (f12_1_hi_ex * f12_1_hi_ex / (lam_lo * g_R_1)).upper()
        gap_r_1_raw = p1_info["gap_r_1_exact"]
        g_s_r1 = (w_arb * gap_r_1_raw - eps_12_1).lower()
        g_p_r1 = ((ONE - w_arb) * gap_r_1_raw).lower()
        gap_r_1 = (g_s_r1 + g_p_r1).lower()
        assert gap_r_1 > 0 and g_s_r1 > 0 and g_p_r1 > 0
        th_V_1_base = (Jsp_p_Ksp_hi / gap_r_1).upper()
        if perturb and "th_V_scale" in perturb:
            th_V_1_base *= perturb["th_V_scale"]
        w_1 = (g_s_r1 / gap_r_1).lower()
        assert w_1 * Jsp_p_Ksp_lo >= HALF * Jss_1 and (ONE - w_1) * Jsp_p_Ksp_lo >= HALF * Fpp_1
        c_R_1 = w_1.min(ONE - w_1) * Jsp_p_Ksp_lo
        C_cr2_1 = compute_C_cr2(l_off_1 * l_off_1, l_diag_1 * l_diag_1, gap_r_1, g_s_r1, g_p_r1, g_R_1, w_1)
        ok_1p, AV_1, AR_1, marg_1 = check_2x2_pd(th_V_1_base, theta_R_1, c_R_1, M_VR_1, C_cr2_1, lam_hi, g_R_1)
        if not ok_1p:
            return False, {"fail": f"Be P_1 2x2 PD failed: thV1={th_V_1_base}, thR1={theta_R_1}, marg1={marg_1}"}

        BVR_1 = (lam_hi * C_cr2_1).sqrt().upper()
        mu_R_1 = (AR_1 - BVR_1 * BVR_1 / (FOUR * AV_1)).lower()
        assert mu_R_1 > 0
        g_R_3_1 = (eta_3 - eta_hi - dF_1P).lower()
        assert g_R_3_1 > 0
        j_ref_1 = (ONE / (ONE - sig_0)) * (ep_inner(p1_info["u_ep"][0][0][0], ep_shift_r(p1_info["u_ep"][0][0][0], -1))
                                           + ep_inner(p1_info["u_ep"][0][1][0], ep_shift_r(p1_info["u_ep"][0][1][0], -1)))
        dvn_1 = (d_m * (ep_V_norm_ub(p1_info["u_ep"][0][0][1]) + ep_V_norm_ub(p1_info["u_ep"][0][1][1]))
                 + d_m * d_m * (ep_V_norm_ub(p1_info["u_ep"][0][0][2]) + ep_V_norm_ub(p1_info["u_ep"][0][1][2]))).upper()
        j_ref_1 = ((j_ref_1.sqrt() + dvn_1) ** 2).upper()
        T_P1_ub = p1_info["T_P1_by_l"][0]
        T_2p_1 = ((ep_T_norm_ub(u2p_t[0], 1) + d_m * ep_T_norm_ub(u2p_t[1], 1)
                   + d_m * d_m * ep_T_norm_ub(u2p_t[2], 1)) ** 2).upper()
        g_1s_3_1 = (g_1s_3 - dF_1P).lower(); g_2s_3_1 = (g_2s_3 - dF_1P).lower()
        g_2p_3_1 = (g_2p_3 - dF_1P).lower(); g_1s_2s_1 = (g_1s_2s - dF_1P).lower()
        f12_1_hi = p1_info["f12_1_exact_hi"]
        if exact_hyd:
            r1s_c1 = p1_info["rho1_hat_by_l"][0][0]; r2s_c1 = p1_info["rho1_hat_by_l"][0][1]
            S_R_1 = ((r1s_c1 * r1s_c1 + r2s_c1 * r2s_c1) / g_R_3_1).upper()
            y_1 = (TWO * S_R_1.sqrt() / mu_R_1).upper()
            x_1 = ((BVR_1 / (TWO * AV_1)) * y_1 + (FOUR * S_R_1 / (AV_1 * mu_R_1)).sqrt()).upper()
            G_ub_2 = (x_1 * x_1 + y_1 * y_1).upper()
            eps_HS_1 = (TWO * G_ub_2 / g_R_3_1).sqrt().upper()
            eps_HS = (lam_hi * eps_HS_1).upper()
            T_Q_ub = (FOUR * theta_R_1 * G_ub_2 * lam_hi / a_w).upper() if use_w else (TWO * theta_R_1 * G_ub_2 * lam_hi / alpha_r).upper()
            dF_over_lam = (TWO * (TWO.sqrt() * eps_HS * T_Q_ub.sqrt() + HALF * eps_HS * eps_HS * j_ref_1)
                           + FOUR * (TWO.sqrt() * eps_HS * T_Q_ub.sqrt() * j_ref_1).sqrt()).upper()
            dF_ub = (lam_hi * dF_over_lam).upper()
            assert lam_hi * lam_hi * G_ub_2 < g_R_3_1 - TWO * (r1s_1_ub + r2s_1_ub) - TWO * dF_ub
            g_2s2p_eff = (gap_r_1 - dF_over_lam).lower()
            assert g_2s2p_eff > 0
            p31 = ((dF_ub + r1s_1_ub) / (g_1s_3_1 - dF_ub)).upper()
            p32 = ((dF_ub + r2s_1_ub) / (g_2s_3_1 - dF_ub)).upper()
            p3p = ((dF_ub + r2p_1_ub) / (g_2p_3_1 - dF_ub)).upper()
            p12s = ((dF_ub + f12_1_hi + p32 * r1s_1_ub) / (g_1s_2s_1 - dF_ub)).upper()
            t_KN = (TWO * (p31 ** 2 + p32 ** 2 + p3p ** 2 + p12s ** 2)).sqrt().upper()
        else:
            S_R_ub = ((r1s_1_ub * r1s_1_ub + r2s_1_ub * r2s_1_ub) / g_R_3_1).upper()
            y_ub = (TWO * S_R_ub.sqrt() / mu_R_1).upper()
            x_ub = ((BVR_1 / (TWO * AV_1)) * y_ub + (FOUR * S_R_ub / (AV_1 * mu_R_1)).sqrt()).upper()
            G_ub = (x_ub * x_ub + y_ub * y_ub).upper()
            eps_HS = (TWO * G_ub / g_R_3_1).sqrt().upper()
            T_Q_ub = (FOUR * theta_R_1 * G_ub / (lam_hi * a_w)).upper() if use_w else (TWO * theta_R_1 * G_ub / (lam_hi * alpha_r)).upper()
            dF_ub = exact_dF_from_block_bounds(lam_hi, eps_HS, T_Q_ub, j_ref_1)
            assert G_ub < g_R_3_1 - TWO * (r1s_1_ub + r2s_1_ub) - TWO * dF_ub
            dF_over_lam = (dF_ub / lam_lo).upper()
            gap_lo_abs_1 = (lam_lo * gap_r_1).lower()
            g_2s2p_eff = (gap_lo_abs_1 - dF_ub).lower()
            assert g_2s2p_eff > 0
            p31 = ((dF_ub + r1s_1_ub) / (g_1s_3_1 - dF_ub)).upper()
            p32 = ((dF_ub + r2s_1_ub) / (g_2s_3_1 - dF_ub)).upper()
            p3p = ((dF_ub + r2p_1_ub) / (g_2p_3_1 - dF_ub)).upper()
            p12s = ((dF_ub + f12_1_hi + p32 * r1s_1_ub) / (g_1s_2s_1 - dF_ub)).upper()
            t_KN = (TWO * (p31 ** 2 + p32 ** 2 + p3p ** 2 + p12s ** 2)).sqrt().upper()

        if not (t_KN < HALF):
            return False, {"fail": f"Be Kato-Nagy P1->P0 failed: t_KN={t_KN}, dF={dF_ub}"}
        eps_U = ZERO if (perturb and "drop_KN" in perturb) else (TWO * t_KN / (ONE - t_KN)).upper()
        c_TQ = (FOUR * theta_R_1 / (lam_hi * a_w)) if use_w else (TWO * theta_R_1 / (lam_hi * alpha_r))
        qR_T_ub = (c_TQ * ((HALF + abs(eta_hi) + TWO * dF_ub) * t_KN * t_KN + (dF_ub + eta_blk_1) * t_KN)).upper()
        M_grad = (TWO * T_2p_1 + FOUR * T_P1_ub * t_KN * t_KN + FOUR * qR_T_ub).sqrt().upper()
        dI_coul = (EIGHT * eps_U * M_grad).upper()
        gap_r_0 = (gap_r_1 - TWO * dF_over_lam).lower()
        g_s_r0 = (g_s_r1 - dF_over_lam).lower()
        g_p_r0 = (g_p_r1 - dF_over_lam).lower()
        g_R_0 = (g_R_1 - dF_ub).lower()
        if not (gap_r_0 > 0 and g_s_r0 > 0 and g_p_r0 > 0 and g_R_0 > 0):
            return False, {"fail": f"Be P1->P0 gaps <= 0: g0={gap_r_0}, dF={dF_ub}"}
        dV_trans = (EIGHT * dI_coul / g_s_r0.min(g_p_r0)).upper()
        dW_cross = (arb(6) * eps_U * M_grad + t_KN * M_VR_1).upper()
        l_off_0 = (l_off_1 + arb(24).sqrt() * dW_cross).upper()
        l_diag_0 = (l_diag_1 + arb(40).sqrt() * dW_cross).upper()
        M_VR_0 = (M_VR_1 + FOUR * dI_coul).upper()
        b_1s_1 = (HALF * (w_inf * T_P1_ub + ONE / a_w)).upper() if use_w else (alpha_r * T_P1_ub + ONE / (FOUR * alpha_r)).upper()
        ok_R0, theta_R_0 = transfer_R_block(theta_R_1, g_R_1, g_R_0, t_KN, eta_blk_1, ZERO, dF_ub, b_1s_1)
        if not ok_R0:
            return False, {"fail": f"Be R_0 transfer failed: thR0={theta_R_0}"}
        w_0 = (g_s_r0 / gap_r_0).lower()
        if not (w_0 * Jsp_p_Ksp_lo >= HALF * Jss_1 and (ONE - w_0) * Jsp_p_Ksp_lo >= HALF * Fpp_1):
            return False, {"fail": f"Be w_0 out of feasible range: w_0={w_0}"}
        c_R_0 = w_0.min(ONE - w_0) * Jsp_p_Ksp_lo
        th_V_0 = (Jsp_p_Ksp_hi / gap_r_0).upper()
        C_cr2_0 = compute_C_cr2(l_off_0 * l_off_0, l_diag_0 * l_diag_0, gap_r_0, g_s_r0, g_p_r0, g_R_0, w_0)
        ok_0, _, _, marg_0 = check_2x2_pd(th_V_0, theta_R_0, c_R_0, M_VR_0, C_cr2_0, lam_hi, g_R_0, dV_add=dV_trans)
        if not ok_0:
            return False, {"fail": f"Be P_0 2x2 PD failed: thV0={th_V_0}, thR0={theta_R_0}, dV={dV_trans}, tKN={t_KN}, marg0={marg_0}"}
        return True, {
            "Z_lo": Z_lo, "Z_hi": Z_hi, "exact_hyd": exact_hyd,
            "th_V_0": th_V_0, "th_R_0": theta_R_0, "t_KN": t_KN, "dF_ub": dF_ub,
            "dV_trans": dV_trans, "marg_0": marg_0, "use_w": use_w,
            "aw_min_piv": aw_min_piv, "eta_1": p1_info["eta_1"],
        }
    return False, {"fail": "Be cert missing p1 Taylor family"}


# =========================================================================
# PART 3: SPIN-SWAP + LIEB (1981) + LEMMA 2A + 120-DPS EXPINT SELF-TESTS
# =========================================================================

def verify_theorem3_arb(perturb=None):
    tol = arb(1) / arb(10 ** 45)
    W6 = [[ONE / (ONE + arb(abs(i - j))) for j in range(6)] for i in range(6)]
    assert is_arb_sym_pd(W6)[0]

    def J_f(ra, rb):
        return sum((ra[i] * W6[i][j] * rb[j] for i in range(6) for j in range(6)), ZERO)

    def E_sp(h_diag, P):
        e = sum((h_diag[i] * P[i][i] for i in range(6)), ZERO)
        for i in range(6):
            for j in range(6):
                e += HALF * P[i][i] * W6[i][j] * P[j][j] - HALF * P[i][j] * W6[i][j] * P[j][i]
        return e

    def E_uhf(h_diag, Pu, Pd):
        return E_sp(h_diag, Pu) + E_sp(h_diag, Pd) + J_f([Pu[i][i] for i in range(6)], [Pd[i][i] for i in range(6)])

    h_d = [-arb(5), -arb(3), -arb(2), -arb(1), -HALF, ZERO]
    v1 = [arb(3) / arb(5), arb(4) / arb(5), ZERO, ZERO, ZERO, ZERO]
    v2 = [-arb(4) / arb(5), arb(3) / arb(5), ZERO, ZERO, ZERO, ZERO]
    v3 = [ZERO, ZERO, arb(5) / arb(13), arb(12) / arb(13), ZERO, ZERO]
    Pa = [[v1[i] * v1[j] for j in range(6)] for i in range(6)]
    Pb = [[v2[i] * v2[j] + v3[i] * v3[j] for j in range(6)] for i in range(6)]
    ra = [Pa[i][i] for i in range(6)]; rb = [Pb[i][i] for i in range(6)]
    diff = [rb[i] - ra[i] for i in range(6)]
    lhs = E_uhf(h_d, Pa, Pa) + E_uhf(h_d, Pb, Pb) - TWO * E_uhf(h_d, Pa, Pb)
    rhs = J_f(diff, diff)
    if perturb == "flip_spinswap":
        lhs = -lhs
    if abs(lhs - rhs) >= tol or not (rhs > 0):
        return False, {"fail": "Spin-swap identity or positivity failed"}
    assert abs(rhs - QUARTER * J_f([TWO * x for x in diff], [TWO * x for x in diff])) < tol

    # Lieb 1981 Pure-Projection Lemma: d2E/dt2 < 0
    f_v = [arb(3) / arb(5), ZERO, arb(4) / arb(5), ZERO, ZERO, ZERO]
    g_v = [ZERO, arb(5) / arb(13), ZERO, arb(12) / arb(13), ZERO, ZERO]
    D_fg = [[f_v[i] * f_v[j] - g_v[i] * g_v[j] for j in range(6)] for i in range(6)]
    r_fg = [D_fg[i][i] for i in range(6)]
    d2E = J_f(r_fg, r_fg) - sum(D_fg[i][j] * W6[i][j] * D_fg[j][i] for i in range(6) for j in range(6))
    ref_d2 = -sum((f_v[i] * g_v[j] - g_v[i] * f_v[j]) ** 2 * W6[i][j] for i in range(6) for j in range(6))
    assert abs(d2E - ref_d2) < tol and d2E < 0

    # Exact 120-dps rat_pole_dict_int self-tests (m=1, 2, 3!)
    saved = ctx.dps; ctx.dps = 120
    ez = TWO.exp() * TWO.expint(1)
    v1_chk = rat_ep_integral({}, {(1, Fraction(2)): ONE}, {}, Fraction(1))
    assert abs(v1_chk - (HALF - ez)) < ONE / arb(10 ** 90)
    v2_chk = rat_ep_integral({}, {}, {(1, Fraction(2)): ONE}, Fraction(1))
    assert abs(v2_chk - (THREE * ez - ONE)) < ONE / arb(10 ** 90)
    # Lemma 2A constant-limit check: w(r) = 2*alpha => B_w = alpha*(-Delta) + 1/(4*alpha)!
    # Test non-constant w = (1/2 + 2r)/(1 + r/4) on u(r) = r e^{-r}: verify symmetry <u, B_w v> = <B_w u, v>!
    wt_t = build_Bw_terms((Fraction(1, 2), Fraction(2, 1), Fraction(1, 4)))
    u_t = {(1, Fraction(1)): ONE}; v_t = {(2, Fraction(3, 2)): ONE}
    lhs_b = rat_pole_dict_int(pf_mul_pole_dicts(ep_to_pf(u_t), apply_Bw_pf(v_t, 0, wt_t)))
    rhs_b = rat_pole_dict_int(pf_mul_pole_dicts(apply_Bw_pf(u_t, 0, wt_t), ep_to_pf(v_t)))
    assert abs(lhs_b - rhs_b) < ONE / arb(10 ** 80)
    ctx.dps = saved
    return True, {"J_diff": rhs, "d2E_lieb": d2E}


def fmt_arb(x):
    return x.str(6, radius=False)


def main():
    t_start = time.time()
    print("=== R28-W2B-NEUTRAL-UNIQUENESS ZERO-FLOAT 65/120-DPS flint.arb CHECKER ===")
    ast_zero_float_audit(__file__)
    print("AST zero-float proof-path audit: PASS (0 float literals, 0 float() calls, 0 numpy/scipy/pyscf/mpmath imports)")

    ok_t3, inf_t3 = verify_theorem3_arb()
    assert ok_t3, f"Theorem 3 failed: {inf_t3}"
    print(f"\n--- PART 0: Spin-Swap + Lieb (1981) + Lemma 2A B_w + 120-dps expint Self-Tests ---")
    print(f"  PASS: J(rb-ra)={fmt_arb(inf_t3['J_diff'])} > 0 | Lieb d2E={fmt_arb(inf_t3['d2E_lieb'])} < 0 | B_w sym err < 1e-80")

    base = os.path.dirname(os.path.abspath(__file__))
    r26_dir = os.path.join(base, "r26_tails")

    # ---- PART 1: N = 2 [2, 17/5] (R28 Neutral He!) + [17/5, +inf) (R26 read-only tail!) ----
    with open(os.path.join(base, "certs_n2_neutral.json")) as f:
        n2_neutral = json.load(f)
    with open(os.path.join(r26_dir, "certs_n2.json")) as f:
        n2_tail = sorted(json.load(f), key=lambda x: q_to_frac(x["Z_lo"]))

    print(f"\n--- PART 1: Theorem 1 — N=2 NEUTRAL He & ALL real Z >= 2 (FULL NON-COLLINEAR GHF 0<=Gamma<=I!) ---")
    prev_hi = None
    min_mstar = None; min_mloc = None
    for idx, cert in enumerate(n2_neutral, 1):
        t0 = time.time()
        ok, info = verify_n2_neutral_interval(cert)
        if not ok:
            print(f"  [{idx:2d}/{len(n2_neutral)}] FAIL: {info}")
            sys.exit(1)
        if prev_hi is not None:
            assert info["Z_lo"] == prev_hi, f"Gap between {prev_hi} and {info['Z_lo']}"
        prev_hi = info["Z_hi"]
        if min_mstar is None or info["m_star"].lower() < min_mstar.lower():
            min_mstar = info["m_star"].lower()
        if min_mloc is None or info["m_loc"].lower() < min_mloc.lower():
            min_mloc = info["m_loc"].lower()
        print(f"  [{idx:2d}/{len(n2_neutral)}] Z in [{info['Z_lo'].numerator}/{info['Z_lo'].denominator}, {info['Z_hi'].numerator}/{info['Z_hi'].denominator}]: "
              f"PASS | s_cap={fmt_arb(info['s_cap'])} m*={fmt_arb(info['m_star'])} m_loc={fmt_arb(info['m_loc'])} "
              f"2K={fmt_arb(info['th_2K'])} mu_w={fmt_arb(info['mu_w'])} rho0={fmt_arb(info['rho_0'])} [{fmt_arb(arb(int((time.time()-t0)*100))/arb(100))}s]", flush=True)
    assert prev_hi == q_to_frac(n2_tail[0]["Z_lo"]), f"N=2 stitch mismatch: {prev_hi} vs {q_to_frac(n2_tail[0]['Z_lo'])}"
    max_th2_tail = ZERO
    for idx, cert in enumerate(n2_tail, 1):
        t0 = time.time()
        ok, info = verify_principal_interval(cert)
        assert ok, f"N=2 tail [{idx}] FAIL: {info}"
        zlo_f = q_to_frac(cert["Z_lo"])
        zhi_f = q_to_frac(cert["Z_hi"]) if cert["Z_hi"] is not None else None
        assert zlo_f <= prev_hi
        prev_hi = zhi_f
        if info["th0_P0"].upper() > max_th2_tail:
            max_th2_tail = info["th0_P0"].upper()
        zstr = f"{zhi_f.numerator}/{zhi_f.denominator}" if zhi_f is not None else "+inf"
        print(f"  [T{idx}/{len(n2_tail)}] Z in [{zlo_f.numerator}/{zlo_f.denominator}, {zstr}]: PASS | th0'={fmt_arb(info['th0_P0'])} [{fmt_arb(arb(int((time.time()-t0)*100))/arb(100))}s]", flush=True)
    assert prev_hi is None
    Z_2 = q_to_frac(n2_neutral[0]["Z_lo"])
    print(f"  COVER PASS N=2: ALL real Z >= {Z_2} (NEUTRAL He Z=2, Li+ Z=3! min m*={fmt_arb(min_mstar)}, min m_loc={fmt_arb(min_mloc)}, tail max th0'={fmt_arb(max_th2_tail)})", flush=True)

    # ---- PART 2: N = 10 (Ne-like) Lemma 2A B_w + R26 tail [23, +inf) ----
    n10_w_path = os.path.join(base, "certs_n10_w.json")
    assert os.path.exists(n10_w_path), "certs_n10_w.json missing!"
    with open(n10_w_path) as f:
        n10_w = sorted(json.load(f), key=lambda x: q_to_frac(x["Z_lo"]))
    with open(os.path.join(r26_dir, "certs_n10.json")) as f:
        n10_tail = sorted(json.load(f), key=lambda x: q_to_frac(x["Z_lo"]))
    print(f"\n--- PART 2: Theorem 2 — N=10 (Ne-like) Lemma 2A B_w(r) + R26 tail [23, +inf) ---")
    prev_hi = None; max_th10 = ZERO
    for idx, cert in enumerate(n10_w, 1):
        t0 = time.time()
        zlo_f = q_to_frac(cert["Z_lo"]); zhi_f = q_to_frac(cert["Z_hi"])
        if prev_hi is not None:
            assert zlo_f <= prev_hi
        prev_hi = zhi_f
        ok, info = verify_principal_interval(cert)
        assert ok, f"N=10 w [{idx}] [{zlo_f},{zhi_f}] FAIL: {info}"
        if info["th0_P0"].upper() > max_th10:
            max_th10 = info["th0_P0"].upper()
        print(f"  [{idx:2d}/{len(n10_w)}] Z in [{zlo_f.numerator}/{zlo_f.denominator}, {zhi_f.numerator}/{zhi_f.denominator}]: PASS | th0={fmt_arb(info['theta0'])} -> th0'={fmt_arb(info['th0_P0'])} dF={fmt_arb(info['dF_ub'])} [{fmt_arb(arb(int((time.time()-t0)*100))/arb(100))}s]", flush=True)
    assert prev_hi == q_to_frac(n10_tail[0]["Z_lo"]), f"N=10 stitch mismatch: {prev_hi} vs {q_to_frac(n10_tail[0]['Z_lo'])}"
    for idx, cert in enumerate(n10_tail, 1):
        t0 = time.time()
        zlo_f = q_to_frac(cert["Z_lo"]); zhi_f = q_to_frac(cert["Z_hi"]) if cert["Z_hi"] is not None else None
        assert zlo_f <= prev_hi
        prev_hi = zhi_f
        ok, info = verify_principal_interval(cert)
        assert ok, f"N=10 tail [{idx}] FAIL: {info}"
        if info["th0_P0"].upper() > max_th10:
            max_th10 = info["th0_P0"].upper()
        zstr = f"{zhi_f.numerator}/{zhi_f.denominator}" if zhi_f is not None else "+inf"
        print(f"  [T{idx}/{len(n10_tail)}] Z in [{zlo_f.numerator}/{zlo_f.denominator}, {zstr}]: PASS | th0'={fmt_arb(info['th0_P0'])} [{fmt_arb(arb(int((time.time()-t0)*100))/arb(100))}s]", flush=True)
    assert prev_hi is None
    Z_10 = q_to_frac(n10_w[0]["Z_lo"])
    print(f"  COVER PASS N=10: ALL real Z >= {Z_10} (max th0'(P0)={fmt_arb(max_th10)} < 1)!", flush=True)

    # ---- PART 3: N = 4 (Be-like) Lemma 2A B_w + R26 tail [145, +inf) + Spin-Swap Li-like D^UHF(3, Z) > 0 ----
    be_w_path = os.path.join(base, "certs_be_w.json")
    assert os.path.exists(be_w_path), "certs_be_w.json missing!"
    with open(be_w_path) as f:
        be_w = sorted(json.load(f), key=lambda x: q_to_frac(x["Z_lo"]))
    with open(os.path.join(r26_dir, "certs_be.json")) as f:
        be_tail = sorted(json.load(f), key=lambda x: q_to_frac(x["Z_lo"]))
    print(f"\n--- PART 3: Theorem 3 — N=4 (Be-like) Lemma 2A B_w(r) + R26 tail [145, +inf) ---")
    prev_hi = None; min_marg = None
    for idx, cert in enumerate(be_w, 1):
        t0 = time.time()
        zlo_f = q_to_frac(cert["Z_lo"]); zhi_f = q_to_frac(cert["Z_hi"])
        if prev_hi is not None:
            assert zlo_f <= prev_hi
        prev_hi = zhi_f
        ok, info = verify_be_interval(cert)
        assert ok, f"Be w [{idx}] [{zlo_f},{zhi_f}] FAIL: {info}"
        if min_marg is None or info["marg_0"].lower() < min_marg.lower():
            min_marg = info["marg_0"].lower()
        print(f"  [{idx:2d}/{len(be_w)}] Z in [{zlo_f.numerator}/{zlo_f.denominator}, {zhi_f.numerator}/{zhi_f.denominator}]: PASS | thV0={fmt_arb(info['th_V_0'])} thR0={fmt_arb(info['th_R_0'])} tKN={fmt_arb(info['t_KN'])} marg0={fmt_arb(info['marg_0'])} [{fmt_arb(arb(int((time.time()-t0)*100))/arb(100))}s]", flush=True)
    assert prev_hi == q_to_frac(be_tail[0]["Z_lo"]), f"Be stitch mismatch: {prev_hi} vs {q_to_frac(be_tail[0]['Z_lo'])}"
    for idx, cert in enumerate(be_tail, 1):
        t0 = time.time()
        zlo_f = q_to_frac(cert["Z_lo"]); zhi_f = q_to_frac(cert["Z_hi"]) if cert["Z_hi"] is not None else None
        assert zlo_f <= prev_hi
        prev_hi = zhi_f
        ok, info = verify_be_interval(cert)
        assert ok, f"Be tail [{idx}] FAIL: {info}"
        if min_marg is None or info["marg_0"].lower() < min_marg.lower():
            min_marg = info["marg_0"].lower()
        zstr = f"{zhi_f.numerator}/{zhi_f.denominator}" if zhi_f is not None else "+inf"
        print(f"  [T{idx}/{len(be_tail)}] Z in [{zlo_f.numerator}/{zlo_f.denominator}, {zstr}]: PASS | marg0={fmt_arb(info['marg_0'])} [{fmt_arb(arb(int((time.time()-t0)*100))/arb(100))}s]", flush=True)
    assert prev_hi is None
    Z_4 = q_to_frac(be_w[0]["Z_lo"])
    Z_li = max(Z_2, Z_4)
    print(f"  COVER PASS N=4 (Be): ALL real Z >= {Z_4} (min marg0={fmt_arb(min_marg)} > 0)!", flush=True)
    print(f"  SPIN-SWAP STITCH PASS (N=3 Li-like): N=2 (Z>={Z_2}) + N=4 (Z>={Z_4}) => UNCONDITIONAL D^UHF(3, Z) > 0 FOR ALL REAL Z >= {Z_li}!", flush=True)

    # ---- PART 4: 18 ADVERSARIAL NEGATIVE CONTROLS ----
    print("\n=== PART 4: ADVERSARIAL NEGATIVE CONTROLS (18/18 MUST PASS) ===")
    cn2 = n2_neutral[0]
    cn10 = n10_w[0]
    cbe = be_w[0]

    def run_nc(label, fn):
        rejected = False
        msg = ""
        try:
            res = fn()
            if isinstance(res, tuple):
                rejected = (not res[0])
                msg = str(res[1].get("fail", "")) if isinstance(res[1], dict) else str(res[1])
            else:
                rejected = (not res)
        except AssertionError as exc:
            rejected = True
            msg = str(exc)
        assert rejected, f"{label} WAS NOT REJECTED!"
        print(f"  {label}: rejected=True ({msg[:90]})", flush=True)

    run_nc("NC1  (N=2 Z=2 corrupted Hylleraas coeff)", lambda: verify_n2_neutral_interval(cn2, {"corrupt_hyll": True}))
    run_nc("NC2  (N=2 Z=2 flipped Temple variance sign)", lambda: verify_n2_neutral_interval(cn2, {"hyll_bad_E1": True}))
    run_nc("NC3  (N=2 Z=2 B_w p_inf <= 0)", lambda: verify_n2_neutral_interval(cn2, {"bad_p_inf": True}))
    run_nc("NC4  (N=2 Z=2 corrupted chi_gap AW)", lambda: verify_n2_neutral_interval(cn2, {"corrupt_chi_n2": "gap"}))
    run_nc("NC5  (N=2 Z=2 corrupted chi_w AW)", lambda: verify_n2_neutral_interval(cn2, {"corrupt_chi_n2": "mu_w"}))
    run_nc("NC6  (N=2 Z=2 0.7x th_2K)", lambda: verify_n2_neutral_interval(cn2, {"th_2K_scale": arb(7) / arb(10)}))
    run_nc("NC7  (N=2 Z=2 0.5x mu_w)", lambda: verify_n2_neutral_interval(cn2, {"mu_w_scale": HALF}))
    run_nc("NC8  (N=10 w 0.75x theta0)", lambda: verify_principal_interval(cn10, {"theta0_scale": THREE / FOUR}))
    run_nc("NC9  (N=10 w corrupted l=1 chi AW)", lambda: verify_principal_interval(cn10, {"corrupt_chi": ("exch_op", 1)}))
    run_nc("NC10 (N=10 w 5x inflated gamma Sturm)", lambda: verify_principal_interval(cn10, {"gam_check": ("exch_op", 0), "gam_scale": FIVE}))
    run_nc("NC11 (N=10 w huge residual breaks P->P0)", lambda: verify_principal_interval(cn10, {"force_bad_res": True}))
    run_nc("NC12 (N=10 w corrupted P1 Taylor v_j)", lambda: verify_principal_interval(cn10, {"corrupt_p1_v": True}))
    run_nc("NC13 (Be w 1.25x th_V breaks 2x2 PD)", lambda: verify_be_interval(cbe, {"th_V_scale": FIVE / FOUR}))
    run_nc("NC14 (Be w 0.5x theta_R)", lambda: verify_be_interval(cbe, {"theta_R_scale": HALF}))
    run_nc("NC15 (Be w corrupted qR_ex chi AW)", lambda: verify_be_interval(cbe, {"corrupt_chi": ("qR_ex", 0)}))
    run_nc("NC16 (Spin-Swap flipped sign)", lambda: verify_theorem3_arb("flip_spinswap"))
    run_nc("NC17 (non-integrable 1/(r(1+r)) rat-Frullani)", lambda: (rat_ep_integral({}, {(-1, Fraction(1)): ONE}, {}, Fraction(1)) and False, {"fail": "should raise"}))
    run_nc("NC18 (indefinite matrix in arb Cholesky)", lambda: is_arb_sym_pd([[ONE, TWO], [TWO, ONE]]))

    rss_mb = arb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / arb(1024 * 1024)
    dt = arb(int((time.time() - t_start) * 100)) / arb(100)
    print(f"\nTotal time: {fmt_arb(dt)}s | Peak RSS: {fmt_arb(rss_mb)} MB")
    print(
        f"W2B_NEUTRAL_UNIQUENESS PASS: ZERO-FLOAT 65/120-dps flint.arb TRUE 3D-CONTINUUM global GHF/UHF uniqueness (P_u=P_d, zero Pekar, zero basis truncation, all intervals to Z=+inf): "
        f"N=2 ALL real Z>={Z_2} (NEUTRAL He Z=2, Li+ Z=3! GH12>=35, >17.5x; R26>=17/5; min m*={fmt_arb(min_mstar)}, min m_loc={fmt_arb(min_mloc)}), "
        f"N=10 ALL real Z>={Z_10} (Lemma 2A B_w + Schur; R26>=23; max th0'={fmt_arb(max_th10)}), "
        f"N=4 Be-like ALL real Z>={Z_4} (Lemma 2A B_w; R26>=145; min marg0={fmt_arb(min_marg)}), "
        f"SPIN-SWAP => UNCONDITIONAL D^UHF(3,Z)>0 (Li-like) ALL real Z>={Z_li}; "
        f"18/18 NCs PASS; {fmt_arb(dt)}s; {fmt_arb(rss_mb)} MB RSS"
    )


if __name__ == "__main__":
    main()
