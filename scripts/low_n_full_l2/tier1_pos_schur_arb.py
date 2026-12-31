#!/usr/bin/env python3
r"""R93-L6 Tier 1 Module: AST=0 120-dps flint.arb UNCONDITIONAL Full-L^2(R^{3M})
Orthogonal-Sector Positive-Perturbation Schur Theorem (ZERO C_Kato, ZERO U3,
ZERO HF, ZERO SDP, ZERO basis truncation!) for N = 4..9 (Be, B, C, N, O, F-like).

Theorem (Exact W >= 0 Orthogonal-Sector Schur):
  Scale r -> r/Z, tau = 1/Z > 0: H_M(tau) = H_0 + tau W_M, W_M >= 0.
  Decompose /\^M L^2(R^3; C^2) = bigoplus_{a+b+c=M} F_{a,b,c} using mutually
  commuting number operators for H_1 = span{1s}, H_2 = span{2s, 2p}, H_3 = (H_1+H_2)^perp.
  Let P = Q_{2,k,0} (k = M-2), Q = I - P = sum_{alpha != (2,k,0)} Q_alpha.
  Since W_M >= 0 on ALL of Q (including ALL off-diagonal Q_alpha W_M Q_beta!),
  for ANY real E < 5/72:
      Q(H_0 - lam_0 + tau W_M - E)Q >= Q(H_0 - lam_0 - E)Q
                                     = sum_alpha Q_alpha(H_0 - lam_0 - E)Q_alpha > 0.
  By exact Schur complement + operator monotonicity of inversion:
      E^F(M, Z)/Z^2 - lam_0 >= E   <==   tau P W_M P - E P - tau^2 sum_alpha M_alpha(E) >= 0.
  All 8 nonzero sectors alpha = (a, b, c) != (2, k, 0) with 0<=a<=2, 0<=b<=8, 0<=c<=2
  are included with ZERO omissions:
      (2,k-1,1) M_1v  [gap 5/72, exact resolvent Gram G_1v]
      (1,k,1)   M_1c  [gap 4/9,  exact resolvent Gram G_1c]
      (0,k+1,1) M_1cc [gap 59/72, ||f||^2 / (59/72)]
      (2,k-2,2) M_2vv [gap 5/36, exact fmpq r_{12}^{-2} minus P_{1s,2}^{x2} V_1^2]
      (1,k-1,2) M_2cv [gap 37/72, exact 1-body I_{1s,2l} minus P_{1s,2}^{x2} V_1^2]
      (0,k,2)   M_2cc [gap 8/9,  exact 2/3 minus P_{1s,2}^{x2} V_1^2]
      (1,k+1,0) M_01  [gap 3/8,  exact finite CI norm]
      (0,k+2,0) M_02  [gap 3/4,  exact finite CI norm]
  For E(tau) = tau mu_min_lb(M) - tau^2 c_2(M) with c_2(M) > 0 and tau_0 mu_min_lb < 5/72,
  Loewner monotonicity of S_M(tau) and convexity in s = tau / tau_0 in (0, 1] imply:
      P W_M P - mu_min_lb I + tau_0 (c_2 I - S_M(tau_0)) > 0
      ==> E^F(M, Z) >= lam_0(M) Z^2 + mu_min_lb(M) Z - c_2(M)  ALL real Z >= Z_0!

  Upper bound on E^F(N, Z) for ALL real Z >= Z_0:
    Exact Rayleigh-Ritz energy f(tau) = E_scr(N, tau)/Z^2 of screened hydrogenic
    (1s(1-s1 tau), GS-2s(1-s2 tau), 2p(1-s3 tau)) (+ exact 2-config 2s^2<->2p^2
    CI for N = 4, 5, 6), certified via exact degree-5 point Taylor jet at tau=0
    + Cauchy disk remainder on |z| = r_c (with harmonic Re > 0 analyticity checks
    on all arc boxes covering |z| = r_c)!

STRICT AST=0: ZERO float literals, ZERO float(), ZERO numpy/scipy, ZERO json.load!
"""
from __future__ import annotations

from itertools import combinations
from flint import acb, arb, arb_mat, ctx, fmpq


def factorial(n: int) -> int:
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r


def comb(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    return factorial(n) // (factorial(k) * factorial(n - k))

DPS = 120
ctx.dps = DPS


def q(a: int, b: int = 1) -> fmpq:
    return fmpq(a, b)


def arb_q(r: fmpq) -> arb:
    return arb(int(r.p)) / arb(int(r.q))


# ---------------------------------------------------------------------------
# Exact symbolic radial functions sum c * r^p * e^{-alpha r} (alpha in fmpq)
# with exact Frullani/IBP integration for ALL negative powers p < 0!
# ---------------------------------------------------------------------------
def poly_mul(p1: dict, p2: dict) -> dict:
    out: dict = {}
    for (n1, a1), c1 in p1.items():
        for (n2, a2), c2 in p2.items():
            k = (n1 + n2, a1 + a2)
            out[k] = out.get(k, arb(0)) + c1 * c2
    return out


def radial_add(f1: dict, f2: dict, scale2: arb = arb(1)) -> dict:
    out = dict(f1)
    for k, v in f2.items():
        out[k] = out.get(k, arb(0)) + scale2 * v
    return out


def radial_clean(f: dict) -> dict:
    eps = arb(10) ** (-90)
    return {k: v for k, v in f.items() if abs(v).upper() >= eps}


def radial_ip(f1: dict, f2: dict) -> arb:
    """Exact int_0^inf f1(r) f2(r) dr in 120-dps arb with Frullani/IBP for p < 0."""
    prod = poly_mul(f1, f2)
    eps = arb(10) ** (-90)
    by_p: dict[int, list[tuple[fmpq, arb]]] = {}
    for (p, a), c in prod.items():
        if abs(c).upper() < eps:
            continue
        by_p.setdefault(p, []).append((a, c))
    tot = arb(0)
    for p, lst in by_p.items():
        if p >= 0:
            fp = arb(factorial(p))
            for a, c in lst:
                assert a > q(0), f"Divergent alpha=0 for p={p}"
                tot += c * fp / (arb_q(a) ** (p + 1))
    neg_p = [p for p in by_p if p < 0]
    if neg_p:
        min_p = min(neg_p)
        for k in range(min_p, 0):
            ck = arb(0)
            for p in neg_p:
                if p <= k:
                    j = k - p
                    fj = arb(factorial(j))
                    for a, c in by_p[p]:
                        ck += c * ((-arb_q(a)) ** j) / fj
            assert abs(ck).upper() < arb(10) ** (-75), f"Pole at r^{k}: {ck}"
        harm: dict[int, arb] = {}
        h_val = arb(0)
        for m in range(1, -min_p + 1):
            harm[m] = h_val
            h_val = h_val + arb(1) / arb(m)
        for p in neg_p:
            m = -p
            sgn = arb(-1) if m % 2 else arb(1)
            fac = arb(factorial(m - 1))
            for a, c in by_p[p]:
                if a == q(0):
                    continue
                aa = arb_q(a)
                tot += c * sgn * (aa ** (m - 1)) / fac * (aa.log() - harm[m])
    return tot


def Yk_times_u(ua: dict, uc: dict, ub: dict, k: int) -> dict:
    prod = poly_mul(ua, uc)
    yk: dict = {}
    for (p, a), c in prod.items():
        m = p + k
        qq = p - k - 1
        assert m >= 0 and qq >= 0, (p, k)
        aa = arb_q(a)
        fac_m = arb(factorial(m)) / (aa ** (m + 1))
        yk[(-k - 1, q(0))] = yk.get((-k - 1, q(0)), arb(0)) + c * fac_m
        for j in range(m + 1):
            cj = -c * fac_m * (aa ** j) / arb(factorial(j))
            yk[(j - k - 1, a)] = yk.get((j - k - 1, a), arb(0)) + cj
        fac_q = arb(factorial(qq)) / (aa ** (qq + 1))
        for j in range(qq + 1):
            cj = c * fac_q * (aa ** j) / arb(factorial(j))
            yk[(j + k, a)] = yk.get((j + k, a), arb(0)) + cj
    return radial_clean(poly_mul(yk, ub))


def apply_Al(chi: dict, l: int, E_shift: fmpq) -> dict:
    out: dict = {}
    ll = arb(l * (l + 1)) / arb(2)
    es = arb_q(E_shift)
    eps = arb(10) ** (-85)
    for (n, a), c in chi.items():
        af = arb_q(a)
        t1 = ll - arb(n * (n - 1)) / arb(2)
        if abs(t1).upper() > eps:
            out[(n - 2, a)] = out.get((n - 2, a), arb(0)) + c * t1
        out[(n - 1, a)] = out.get((n - 1, a), arb(0)) + c * (arb(n) * af - arb(1))
        out[(n, a)] = out.get((n, a), arb(0)) + c * (es - af * af / arb(2))
    return radial_clean(out)


def hyd_u_orbitals() -> tuple[dict, dict, dict]:
    u1s = {(1, q(1)): arb(2)}
    s2 = arb(2).sqrt()
    u2s = {(1, q(1, 2)): arb(1) / s2, (2, q(1, 2)): -arb(1) / (arb(2) * s2)}
    u2p = {(2, q(1, 2)): arb(1) / (arb(2) * arb(6).sqrt())}
    return u1s, u2s, u2p


def proj_q(f: dict, l: int, u1s: dict, u2s: dict, u2p: dict) -> dict:
    if l == 0:
        c1 = radial_ip(u1s, f)
        c2 = radial_ip(u2s, f)
        return radial_clean(radial_add(radial_add(f, u1s, -c1), u2s, -c2))
    if l == 1:
        c1 = radial_ip(u2p, f)
        return radial_clean(radial_add(f, u2p, -c1))
    return f


def arb_cholesky_pd(A: list[list[arb]]) -> bool:
    n = len(A)
    L = [[arb(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = A[i][j]
            for p in range(j):
                s = s - L[i][p] * L[j][p]
            if i == j:
                if not (s.lower() > arb(0)):
                    return False
                L[i][j] = s.sqrt()
            else:
                L[i][j] = s / L[j][j]
    return True


def certify_resolvent_gram_arb(
    funcs: list[dict],
    l: int,
    E_shift: fmpq,
    gam_q: fmpq,
    u1s: dict,
    u2s: dict,
    u2p: dict,
    alphas: tuple[fmpq, ...] = (q(1, 2), q(1), q(3, 2), q(5, 2)),
    max_deg: int = 4,
) -> tuple[list[list[arb]], arb]:
    basis: list[dict] = []
    for a in alphas:
        for d in range(l + 1, l + 1 + max_deg):
            b = proj_q({(d, a): arb(1)}, l, u1s, u2s, u2p)
            if radial_ip(b, b).lower() > arb(10) ** (-20):
                basis.append(b)
    nb = len(basis)
    Ab = [apply_Al(b, l, E_shift) for b in basis]
    K = len(funcs)
    H_rows = [[arb(0)] * nb for _ in range(nb)]
    S_rows = [[arb(0)] * nb for _ in range(nb)]
    for i in range(nb):
        for j in range(i, nb):
            H_rows[i][j] = H_rows[j][i] = radial_ip(basis[i], Ab[j])
            S_rows[i][j] = S_rows[j][i] = radial_ip(basis[i], basis[j])
    reg = arb(10) ** (-35)
    H_mat = arb_mat([[H_rows[i][j] + (reg * S_rows[i][j] if i == j else arb(0)) for j in range(nb)] for i in range(nb)])
    B_mat = arb_mat([[radial_ip(basis[i], funcs[m]) for m in range(K)] for i in range(nb)])
    C_sol = H_mat.solve(B_mat)

    chis: list[dict] = []
    Achis: list[dict] = []
    res_list: list[dict] = []
    max_r2 = arb(0)
    for m in range(K):
        chi_m: dict = {}
        for i in range(nb):
            cm = C_sol[i, m].mid()
            if abs(cm).upper() > arb(10) ** (-50):
                chi_m = radial_add(chi_m, basis[i], cm)
        chi_m = proj_q(chi_m, l, u1s, u2s, u2p)
        if l == 0:
            assert abs(radial_ip(u1s, chi_m)).upper() < arb(10) ** (-95)
            assert abs(radial_ip(u2s, chi_m)).upper() < arb(10) ** (-95)
        elif l == 1:
            assert abs(radial_ip(u2p, chi_m)).upper() < arb(10) ** (-95)
        Achi_m = apply_Al(chi_m, l, E_shift)
        if l == 0:
            assert abs(radial_ip(u1s, Achi_m)).upper() < arb(10) ** (-95)
            assert abs(radial_ip(u2s, Achi_m)).upper() < arb(10) ** (-95)
        elif l == 1:
            assert abs(radial_ip(u2p, Achi_m)).upper() < arb(10) ** (-95)
        r_m = radial_clean(radial_add(Achi_m, funcs[m], arb(-1)))
        r2 = radial_ip(r_m, r_m).upper()
        if r2.upper() > max_r2.upper():
            max_r2 = r2
        chis.append(chi_m)
        Achis.append(Achi_m)
        res_list.append(r_m)

    gam = arb_q(gam_q)
    G = [[arb(0)] * K for _ in range(K)]
    for i in range(K):
        for j in range(i, K):
            val = (
                radial_ip(chis[i], funcs[j])
                + radial_ip(funcs[i], chis[j])
                - radial_ip(chis[i], Achis[j])
                + radial_ip(res_list[i], res_list[j]) / gam
            )
            G[i][j] = G[j][i] = val
    # Verify certified Gram matrix G is strictly PD (with tiny 1e-40 jitter check avoided if zero f)
    assert arb_cholesky_pd([[G[i][j] + (arb(10) ** (-50) if i == j else arb(0)) for j in range(K)] for i in range(K)])
    return G, max_r2


def _wigner3j_sq_sign(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int) -> tuple[int, fmpq]:
    if m1 + m2 + m3 != 0:
        return 0, q(0)
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0, q(0)
    if j3 < abs(j1 - j2) or j3 > j1 + j2:
        return 0, q(0)
    tri_num = factorial(j1 + j2 - j3) * factorial(j1 - j2 + j3) * factorial(-j1 + j2 + j3)
    tri_den = factorial(j1 + j2 + j3 + 1)
    mfac = (
        factorial(j1 + m1) * factorial(j1 - m1)
        * factorial(j2 + m2) * factorial(j2 - m2)
        * factorial(j3 + m3) * factorial(j3 - m3)
    )
    t_min = max(0, j2 - j3 - m1, j1 - j3 + m2)
    t_max = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    s = q(0)
    for t in range(t_min, t_max + 1):
        den = (
            factorial(t)
            * factorial(j3 - j2 + t + m1)
            * factorial(j3 - j1 + t - m2)
            * factorial(j1 + j2 - j3 - t)
            * factorial(j1 - t - m1)
            * factorial(j2 - t + m2)
        )
        s += q(-1 if t % 2 else 1, den)
    if s == q(0):
        return 0, q(0)
    phase = -1 if ((j1 - j2 - m3) % 2) else 1
    return phase * (1 if s > q(0) else -1), q(tri_num * mfac, tri_den) * (s * s)


def gaunt_c_arb(k: int, l1: int, m1: int, l2: int, m2: int) -> arb:
    qq = m1 - m2
    if abs(qq) > k:
        return arb(0)
    s0, sq0 = _wigner3j_sq_sign(l1, k, l2, 0, 0, 0)
    sm, sqm = _wigner3j_sq_sign(l1, k, l2, -m1, qq, m2)
    if s0 == 0 or sm == 0:
        return arb(0)
    sgn = (-1 if m1 % 2 else 1) * s0 * sm
    return arb(sgn) * arb_q(q((2 * l1 + 1) * (2 * l2 + 1)) * sq0 * sqm).sqrt()


def angular_pair_arb(k: int, orb1, orb2, orb3, orb4) -> arb:
    l1, m1 = orb1
    l2, m2 = orb2
    l3, m3 = orb3
    l4, m4 = orb4
    if m1 + m2 != m3 + m4:
        return arb(0)
    qq = m1 - m3
    if abs(qq) > k:
        return arb(0)
    return (arb(-1) if qq % 2 else arb(1)) * gaunt_c_arb(k, l1, m1, l3, m3) * gaunt_c_arb(k, l2, m2, l4, m4)


def orb_info(idx: int) -> tuple[int, int, int, int]:
    if idx < 2:
        return (1, 0, 0, idx)
    if idx < 4:
        return (2, 0, 0, idx - 2)
    t = idx - 4
    return (2, 1, (t // 2) - 1, t % 2)


def slater_R_arb(k: int, nl_a, nl_b, nl_c, nl_d, orb_rad: dict) -> arb:
    return radial_ip(Yk_times_u(orb_rad[nl_a], orb_rad[nl_c], orb_rad[nl_b], k), orb_rad[nl_d])


def _apply_a_dag_a_pair(det: tuple[int, ...], create_orbs: tuple[int, ...], annih_orbs: tuple[int, ...]):
    lst = list(det)
    sgn = 1
    for a in annih_orbs:
        if a not in lst:
            return None
        pos = lst.index(a)
        if pos % 2:
            sgn = -sgn
        lst.pop(pos)
    for c in reversed(create_orbs):
        if c in lst:
            return None
        pos = 0
        while pos < len(lst) and lst[pos] < c:
            pos += 1
        if pos % 2:
            sgn = -sgn
        lst.insert(pos, c)
    return sgn, tuple(lst)


def _pmul_q(p1: dict, p2: dict) -> dict:
    o: dict = {}
    for k1, v1 in p1.items():
        for k2, v2 in p2.items():
            o[k1 + k2] = o.get(k1 + k2, q(0)) + v1 * v2
    return o


def _ppow_q(p: dict, e: int) -> dict:
    o = {0: q(1)}
    for _ in range(e):
        o = _pmul_q(o, p)
    return o


def _int_u_m_1pu_n_log(m: int, n: int) -> fmpq:
    p = _pmul_q(_ppow_q({0: q(1), 1: q(-1)}, m), _ppow_q({0: q(1), 1: q(1)}, n - m - 2))
    return q(1, 2 ** (n - 1)) * sum((c * q(1, (k + 1) ** 2) for k, c in p.items()), q(0))


def _int_u_m_1pu_n(m: int, n: int) -> fmpq:
    p = _pmul_q(_ppow_q({0: q(1), 1: q(-1)}, m), _ppow_q({0: q(1), 1: q(1)}, n - m - 2))
    return q(1, 2 ** (n - 1)) * sum((c * q(1, k + 1) for k, c in p.items()), q(0))


def _I_term_exact(a: int, b: int, alpha: fmpq, L: int) -> fmpq:
    n = a + b
    fac = q(factorial(n - 1)) / (alpha ** n)
    mult = q(2 * L + 1)
    if L == 0:
        return mult * fac * q(1, 2) * _int_u_m_1pu_n_log(b - 1, n)
    if L == 1:
        t1 = q(1, 2) * (_int_u_m_1pu_n_log(b - 2, n) + _int_u_m_1pu_n_log(b, n))
        t2 = -_int_u_m_1pu_n(b - 1, n)
        return mult * fac * q(1, 2) * (t1 + t2)
    if L == 2:
        t1 = (
            q(3, 8) * _int_u_m_1pu_n_log(b - 3, n)
            + q(1, 4) * _int_u_m_1pu_n_log(b - 1, n)
            + q(3, 8) * _int_u_m_1pu_n_log(b + 1, n)
        )
        t2 = -q(3, 4) * (_int_u_m_1pu_n(b - 2, n) + _int_u_m_1pu_n(b, n))
        return mult * fac * q(1, 2) * (t1 + t2)
    raise ValueError(f"Unsupported L={L}")


def I_pair_exact(p1: dict, p2: dict, alpha: fmpq, L: int) -> fmpq:
    tot = q(0)
    for a, ca in p1.items():
        for b, cb in p2.items():
            tot += ca * cb * (_I_term_exact(a, b, alpha, L) + _I_term_exact(b, a, alpha, L))
    return tot


def build_all_sector_matrices_arb(M_range=range(3, 11)) -> dict:
    u1s, u2s, u2p = hyd_u_orbitals()
    orb_rad = {(1, 0): u1s, (2, 0): u2s, (2, 1): u2p}

    V1 = [[[[arb(0)] * 10 for _ in range(10)] for _ in range(10)] for _ in range(10)]
    rk_cache: dict = {}

    def get_rk(k, nl1, nl2, nl3, nl4):
        key = (k, nl1, nl2, nl3, nl4)
        if key not in rk_cache:
            rk_cache[key] = slater_R_arb(k, nl1, nl2, nl3, nl4, orb_rad)
        return rk_cache[key]

    for i in range(10):
        n1, l1, m1, s1 = orb_info(i)
        for j in range(10):
            n2, l2, m2, s2 = orb_info(j)
            for l_i in range(10):
                n3, l3, m3, s3 = orb_info(l_i)
                if s1 != s3:
                    continue
                for m_i in range(10):
                    n4, l4, m4, s4 = orb_info(m_i)
                    if s2 != s4 or m1 + m2 != m3 + m4:
                        continue
                    val = arb(0)
                    for k in range(max(abs(l1 - l3), abs(l2 - l4)), min(l1 + l3, l2 + l4) + 1):
                        if (l1 + l3 + k) % 2 or (l2 + l4 + k) % 2:
                            continue
                        ang = angular_pair_arb(k, (l1, m1), (l2, m2), (l3, m3), (l4, m4))
                        if abs(ang).upper() > arb(0):
                            val += ang * get_rk(k, (n1, l1), (n2, l2), (n3, l3), (n4, l4))
                    V1[i][j][l_i][m_i] = val

    # Q^(1v)
    funcs_1v: dict[int, list[dict]] = {0: [], 1: [], 2: [], 3: []}
    func_idx_1v: dict[tuple, int] = {}

    def add_1v_func(l: int, tag: tuple, f_raw: dict) -> int:
        if tag in func_idx_1v:
            return func_idx_1v[tag]
        idx = len(funcs_1v[l])
        funcs_1v[l].append(proj_q(f_raw, l, u1s, u2s, u2p))
        func_idx_1v[tag] = idx
        return idx

    cv_2s_f = radial_add({k: arb(2) * v for k, v in Yk_times_u(u1s, u1s, u2s, 0).items()}, Yk_times_u(u1s, u2s, u1s, 0), arb(-1))
    cv_2p_f = radial_add({k: arb(2) * v for k, v in Yk_times_u(u1s, u1s, u2p, 0).items()}, Yk_times_u(u1s, u2p, u1s, 1), -arb(1) / arb(3))
    i_cv2s = add_1v_func(0, ("cv", 0), cv_2s_f)
    i_cv2p = add_1v_func(1, ("cv", 1), cv_2p_f)

    vv_1v_terms = []
    for l in range(4):
        for m in range(-l, l + 1):
            for sp in range(2):
                for c in range(2, 10):
                    nc, lc, mc, sc = orb_info(c)
                    for a in range(2, 10):
                        na, la, ma, sa = orb_info(a)
                        if sa != sp:
                            continue
                        for b in range(2, 10):
                            nb, lb, mb, sb = orb_info(b)
                            if sb != sc or m + mc != ma + mb:
                                continue
                            for k in range(max(abs(l - la), abs(lc - lb)), min(l + la, lc + lb) + 1):
                                if (l + la + k) % 2 or (lc + lb + k) % 2:
                                    continue
                                ang = angular_pair_arb(k, (l, m), (lc, mc), (la, ma), (lb, mb))
                                if abs(ang).upper() == arb(0):
                                    continue
                                c_pair = tuple(sorted([(nc, lc), (nb, lb)]))
                                tag = ("vv", l, k, c_pair, (na, la))
                                f_idx = add_1v_func(l, tag, Yk_times_u(orb_rad[(nc, lc)], orb_rad[(nb, lb)], orb_rad[(na, la)], k))
                                vv_1v_terms.append((l, m, sp, c, a, b, ang, f_idx))

    G_1v: dict[int, list[list[arb]]] = {}
    r2_1v: dict[int, arb] = {}
    for l in range(4):
        G_1v[l], r2_1v[l] = certify_resolvent_gram_arb(funcs_1v[l], l, q(1, 8), q(5, 72), u1s, u2s, u2p)

    # Q^(1c)
    funcs_1c: dict[int, list[dict]] = {0: [], 1: [], 2: []}
    func_idx_1c: dict[tuple, int] = {}

    def add_1c_func(l: int, tag: tuple, f_raw: dict) -> int:
        if tag in func_idx_1c:
            return func_idx_1c[tag]
        idx = len(funcs_1c[l])
        funcs_1c[l].append(proj_q(f_raw, l, u1s, u2s, u2p))
        func_idx_1c[tag] = idx
        return idx

    terms_1c = []
    for l in range(3):
        for m in range(-l, l + 1):
            for sp in range(2):
                for c in range(10):
                    nc, lc, mc, sc = orb_info(c)
                    for a in range(10):
                        na, la, ma, sa = orb_info(a)
                        if sa != sp:
                            continue
                        for b in range(10):
                            nb, lb, mb, sb = orb_info(b)
                            if sb != sc or m + mc != ma + mb:
                                continue
                            if (1 if c < 2 else 0) - (1 if a < 2 else 0) - (1 if b < 2 else 0) != -1:
                                continue
                            for k in range(max(abs(l - la), abs(lc - lb)), min(l + la, lc + lb) + 1):
                                if (l + la + k) % 2 or (lc + lb + k) % 2:
                                    continue
                                ang = angular_pair_arb(k, (l, m), (lc, mc), (la, ma), (lb, mb))
                                if abs(ang).upper() == arb(0):
                                    continue
                                c_pair = tuple(sorted([(nc, lc), (nb, lb)]))
                                tag = ("1c", l, k, c_pair, (na, la))
                                f_idx = add_1c_func(l, tag, Yk_times_u(orb_rad[(nc, lc)], orb_rad[(nb, lb)], orb_rad[(na, la)], k))
                                terms_1c.append((l, m, sp, c, a, b, ang, f_idx))

    G_1c: dict[int, list[list[arb]]] = {}
    for l in range(3):
        if funcs_1c[l]:
            G_1c[l], _ = certify_resolvent_gram_arb(funcs_1c[l], l, q(1, 2), q(4, 9), u1s, u2s, u2p)

    # Q^(1cc)
    funcs_1cc: dict[int, list[dict]] = {0: [], 1: []}
    func_idx_1cc: dict[tuple, int] = {}
    terms_1cc = []
    for l in range(2):
        for m in range(-l, l + 1):
            for sp in range(2):
                for c in range(2, 10):
                    nc, lc, mc, sc = orb_info(c)
                    if l != lc:
                        continue
                    for a in range(2):
                        _, _, _, sa = orb_info(a)
                        if sa != sp:
                            continue
                        for b in range(2):
                            _, _, _, sb = orb_info(b)
                            if sb != sc or m + mc != 0:
                                continue
                            ang = angular_pair_arb(lc, (l, m), (lc, mc), (0, 0), (0, 0))
                            if abs(ang).upper() == arb(0):
                                continue
                            tag = ("1cc", l, lc, (nc, lc))
                            if tag not in func_idx_1cc:
                                func_idx_1cc[tag] = len(funcs_1cc[l])
                                funcs_1cc[l].append(proj_q(Yk_times_u(orb_rad[(nc, lc)], u1s, u1s, lc), l, u1s, u2s, u2p))
                            terms_1cc.append((l, m, sp, c, a, b, ang, func_idx_1cc[tag]))
    G_1cc: dict[int, list[list[arb]]] = {}
    for l in range(2):
        if funcs_1cc[l]:
            nf = len(funcs_1cc[l])
            G_1cc[l] = [[radial_ip(funcs_1cc[l][i], funcs_1cc[l][j]) / arb_q(q(59, 72)) for j in range(nf)] for i in range(nf)]

    # Exact pure-rational r_{12}^{-2} integrals!
    p_1s1s = {2: q(4)}
    p_2s2s = {2: q(1, 2), 3: q(-1, 2), 4: q(1, 8)}
    p_2p2p = {4: q(1, 24)}
    p_2s2p = {3: q(1), 4: q(-1, 2)}
    assert I_pair_exact(p_1s1s, p_1s1s, q(2), 0) == q(2, 3)
    I0_ss = I_pair_exact(p_2s2s, p_2s2s, q(1), 0)
    I0_sp = I_pair_exact(p_2s2s, p_2p2p, q(1), 0)
    I1_sp = q(1, 48) * I_pair_exact(p_2s2p, p_2s2p, q(1), 1)
    I0_pp = I_pair_exact(p_2p2p, p_2p2p, q(1), 0)
    I2_pp = I_pair_exact(p_2p2p, p_2p2p, q(1), 2)
    assert (I0_ss, I0_sp, I1_sp, I0_pp, I2_pp) == (q(4, 105), q(17, 420), q(3, 56), q(11, 210), q(2, 21))

    def get_Ik(L, nl1, nl2, nl3, nl4) -> arb:
        n_s = sum(1 for x in (nl1, nl3, nl2, nl4) if x == (2, 0))
        if L == 0:
            if n_s == 4:
                return arb_q(I0_ss)
            if n_s == 2:
                return arb_q(I0_sp)
            if n_s == 0:
                return arb_q(I0_pp)
        if L == 1 and n_s == 2:
            return arb_q(I1_sp)
        if L == 2 and n_s == 0:
            return arb_q(I2_pp)
        return arb(0)

    V2_q2vv = [[[[arb(0)] * 8 for _ in range(8)] for _ in range(8)] for _ in range(8)]
    for i in range(2, 10):
        n1, l1, m1, s1 = orb_info(i)
        for j in range(2, 10):
            n2, l2, m2, s2 = orb_info(j)
            for l_i in range(2, 10):
                n3, l3, m3, s3 = orb_info(l_i)
                if s1 != s3:
                    continue
                for m_i in range(2, 10):
                    n4, l4, m4, s4 = orb_info(m_i)
                    if s2 != s4 or m1 + m2 != m3 + m4:
                        continue
                    v2 = arb(0)
                    for k in range(max(abs(l1 - l3), abs(l2 - l4)), min(l1 + l3, l2 + l4) + 1):
                        if (l1 + l3 + k) % 2 or (l2 + l4 + k) % 2:
                            continue
                        ang = angular_pair_arb(k, (l1, m1), (l2, m2), (l3, m3), (l4, m4))
                        if abs(ang).upper() > arb(0):
                            v2 += ang * get_Ik(k, (n1, l1), (n2, l2), (n3, l3), (n4, l4))
                    vp = arb(0)
                    for p in range(10):
                        for qq_ in range(10):
                            if abs(V1[i][j][p][qq_]).upper() > arb(0) and abs(V1[p][qq_][l_i][m_i]).upper() > arb(0):
                                vp += V1[i][j][p][qq_] * V1[p][qq_][l_i][m_i]
                    V2_q2vv[i - 2][j - 2][l_i - 2][m_i - 2] = v2 - vp

    ln2 = arb(2).log()
    I_1s2s = arb_q(q(154, 27)) - arb_q(q(656, 81)) * ln2
    I_1s2p = arb_q(q(70, 81)) - arb_q(q(272, 243)) * ln2
    q2cv_orb = [arb(0)] * 8
    for v in range(2, 10):
        _, lv, _, _ = orb_info(v)
        I_dir = I_1s2s if lv == 0 else I_1s2p
        val = arb(0)
        for c in range(2):
            p_sum = arb(0)
            for p in range(10):
                for qq_ in range(10):
                    g = V1[c][v][p][qq_] - V1[c][v][qq_][p]
                    p_sum += g * g
            val += I_dir - p_sum / arb(2)
        q2cv_orb[v - 2] = val

    p_cc = sum((V1[0][1][p][qq_] * V1[0][1][p][qq_] for p in range(10) for qq_ in range(10)), arb(0))
    q2cc_val = arb_q(q(2, 3)) - p_cc
    assert q2cc_val.lower() > arb(0)

    c2s = arb(2) * get_rk(0, (1, 0), (2, 0), (1, 0), (2, 0)) - get_rk(0, (1, 0), (2, 0), (2, 0), (1, 0))
    c2p = arb(2) * get_rk(0, (1, 0), (2, 1), (1, 0), (2, 1)) - get_rk(1, (1, 0), (2, 1), (2, 1), (1, 0)) / arb(3)
    J11 = arb_q(q(5, 8))
    one_b = [c2s, c2s] + [c2p] * 6

    res_M: dict[int, dict] = {}
    for M in M_range:
        k = M - 2
        dets = list(combinations(range(2, 10), k))
        dim = len(dets)
        full_dets = [(0, 1) + d for d in dets]
        W1 = [[arb(0)] * dim for _ in range(dim)]
        M2vv = [[arb(0)] * dim for _ in range(dim)]
        M2cv = [[arb(0)] * dim for _ in range(dim)]
        M2cc = [[q2cc_val if i == j else arb(0) for j in range(dim)] for i in range(dim)]

        for i_idx, dI in enumerate(dets):
            setI = set(dI)
            M2cv[i_idx][i_idx] = sum((q2cv_orb[p - 2] for p in dI), arb(0))
            for j_idx in range(i_idx, dim):
                dJ = dets[j_idx]
                setJ = set(dJ)
                diffI = sorted(setI - setJ)
                diffJ = sorted(setJ - setI)
                v1_val = arb(0)
                v2_val = arb(0)
                if len(diffI) == 0:
                    v1_val = J11 + sum((one_b[p - 2] for p in dI), arb(0))
                    for ai in range(len(dI)):
                        p = dI[ai]
                        for bi in range(ai + 1, len(dI)):
                            r = dI[bi]
                            v1_val += V1[p][r][p][r] - V1[p][r][r][p]
                            v2_val += V2_q2vv[p - 2][r - 2][p - 2][r - 2] - V2_q2vv[p - 2][r - 2][r - 2][p - 2]
                elif len(diffI) == 1:
                    p, r = diffI[0], diffJ[0]
                    sg = arb(-1) if (dI.index(p) + dJ.index(r)) % 2 else arb(1)
                    v1_val = sg * sum((V1[p][s][r][s] - V1[p][s][s][r] for s in (setI & setJ)), arb(0))
                    v2_val = sg * sum((V2_q2vv[p - 2][s - 2][r - 2][s - 2] - V2_q2vv[p - 2][s - 2][s - 2][r - 2] for s in (setI & setJ)), arb(0))
                elif len(diffI) == 2:
                    p, r = diffI
                    s, t = diffJ
                    sg = arb(-1) if (dI.index(p) + dI.index(r) + dJ.index(s) + dJ.index(t)) % 2 else arb(1)
                    v1_val = sg * (V1[p][r][s][t] - V1[p][r][t][s])
                    v2_val = sg * (V2_q2vv[p - 2][r - 2][s - 2][t - 2] - V2_q2vv[p - 2][r - 2][t - 2][s - 2])
                W1[i_idx][j_idx] = W1[j_idx][i_idx] = v1_val
                M2vv[i_idx][j_idx] = M2vv[j_idx][i_idx] = v2_val

        def contract_1body_gram(terms_list, G_dict, include_cv=False):
            mat = [[arb(0)] * dim for _ in range(dim)]
            out_map: dict[tuple, dict[tuple, list[tuple[int, arb]]]] = {}
            if include_cv:
                for i_idx, fd in enumerate(full_dets):
                    for v in fd:
                        if v < 2:
                            continue
                        _, lv, mv, sv = orb_info(v)
                        res_a = _apply_a_dag_a_pair(fd, (), (v,))
                        if res_a is not None:
                            sgn, rem = res_a
                            f_idx = i_cv2s if lv == 0 else i_cv2p
                            out_map.setdefault(rem, {}).setdefault(((lv, mv, sv), f_idx), []).append((i_idx, arb(sgn)))
            for l, m, sp, c, a, b, ang, f_idx in terms_list:
                for i_idx, fd in enumerate(full_dets):
                    if a not in fd or b not in fd or a == b:
                        continue
                    res_t = _apply_a_dag_a_pair(fd, (c,), (a, b))
                    if res_t is not None:
                        sgn, rem = res_t
                        out_map.setdefault(rem, {}).setdefault(((l, m, sp), f_idx), []).append((i_idx, arb(sgn) * ang))
            for d_rem in out_map.values():
                by_lms: dict[tuple, dict[int, list[tuple[int, arb]]]] = {}
                for (key, f_idx), lst in d_rem.items():
                    comb_d: dict[int, arb] = {}
                    for si, co in lst:
                        comb_d[si] = comb_d.get(si, arb(0)) + co
                    by_lms.setdefault(key, {})[f_idx] = list(comb_d.items())
                for (l, _, _), fd_dict in by_lms.items():
                    Gl = G_dict[l]
                    for fi, li in fd_dict.items():
                        for fj, lj in fd_dict.items():
                            gij = Gl[fi][fj]
                            if abs(gij).upper() == arb(0):
                                continue
                            for si, ci in li:
                                for sj, cj in lj:
                                    mat[si][sj] += ci * gij * cj
            return mat

        M1v = contract_1body_gram(vv_1v_terms, G_1v, include_cv=True)
        M1c = contract_1body_gram(terms_1c, G_1c, include_cv=False)
        M1cc = contract_1body_gram(terms_1cc, G_1cc, include_cv=False) if k + 1 <= 8 else [[arb(0)] * dim for _ in range(dim)]

        M01 = [[arb(0)] * dim for _ in range(dim)]
        M02 = [[arb(0)] * dim for _ in range(dim)]

        def build_fin_sector(target_n1: int, target_M):
            if k + (2 - target_n1) > 8:
                return
            t_map: dict[tuple, dict[int, arb]] = {}
            for i_idx, fd in enumerate(full_dets):
                for ir in range(len(fd)):
                    r = fd[ir]
                    for is_ in range(ir + 1, len(fd)):
                        s = fd[is_]
                        rem_set = set(fd) - {r, s}
                        need_n1 = target_n1 - sum(1 for x in rem_set if x < 2)
                        if need_n1 < 0 or need_n1 > 2:
                            continue
                        for p in range(10):
                            if p in rem_set:
                                continue
                            for qq_ in range(p + 1, 10):
                                if qq_ in rem_set:
                                    continue
                                if (1 if p < 2 else 0) + (1 if qq_ < 2 else 0) != need_n1:
                                    continue
                                g = V1[p][qq_][r][s] - V1[p][qq_][s][r]
                                if abs(g).upper() == arb(0):
                                    continue
                                sgn, nd = _apply_a_dag_a_pair(fd, (p, qq_), (r, s))
                                d_t = t_map.setdefault(nd, {})
                                d_t[i_idx] = d_t.get(i_idx, arb(0)) + arb(sgn) * g
            for d_t in t_map.values():
                for si, ci in d_t.items():
                    for sj, cj in d_t.items():
                        target_M[si][sj] += ci * cj

        build_fin_sector(1, M01)
        build_fin_sector(0, M02)

        res_M[M] = {
            "dim": dim, "dets": dets, "W1": W1,
            "M1v": M1v, "M1c": M1c, "M1cc": M1cc,
            "M2vv": M2vv, "M2cv": M2cv, "M2cc": M2cc,
            "M01": M01, "M02": M02,
        }

    return {
        "M_data": res_M, "q2cc": q2cc_val, "q2cv_orb": q2cv_orb,
        "r2_1v_max": max(r2_1v.values()), "n_funcs_1v": {l: len(funcs_1v[l]) for l in range(4)},
        "get_rk": get_rk, "V1": V1,
    }


def certify_mu_min_arb(W1: list[list[arb]], iters: int = 34) -> tuple[arb, arb]:
    n = len(W1)
    if n == 1:
        return W1[0][0].lower(), W1[0][0].upper()
    lo = W1[0][0]
    hi = W1[0][0]
    for i in range(n):
        d = W1[i][i]
        r = sum((abs(W1[i][j]) for j in range(n) if j != i), arb(0))
        if (d - r).lower() < lo.lower():
            lo = d - r
        if (d + r).upper() > hi.upper():
            hi = d + r
    lo, hi = lo.lower(), hi.upper()
    for _ in range(iters):
        mid = (lo + hi) / arb(2)
        if arb_cholesky_pd([[W1[i][j] - (mid if i == j else arb(0)) for j in range(n)] for i in range(n)]):
            lo = mid
        else:
            hi = mid
    return lo.lower(), hi.upper()


def certify_c2_lower_arb(
    M_entry: dict,
    mu_min_lb: arb,
    Z0_int: int,
    iters: int = 24,
    fake_drop_m1v: bool = False,
) -> tuple[bool, arb]:
    tau0 = arb(1) / arb(Z0_int)
    shift = (tau0 * mu_min_lb).upper()
    if not (shift.upper() < arb_q(q(5, 72)).lower()):
        return False, arb(999999)

    d_1v = (arb(1) - arb_q(q(72, 5)) * shift).lower()
    d_1c = (arb(1) - arb_q(q(9, 4)) * shift).lower()
    d_1cc = (arb(1) - arb_q(q(72, 59)) * shift).lower()
    d_2vv = (arb_q(q(5, 36)) - shift).lower()
    d_2cv = (arb_q(q(37, 72)) - shift).lower()
    d_2cc = (arb_q(q(8, 9)) - shift).lower()
    d_01 = (arb_q(q(3, 8)) - shift).lower()
    d_02 = (arb_q(q(3, 4)) - shift).lower()
    assert min(d_1v, d_1c, d_1cc, d_2vv, d_2cv, d_2cc, d_01, d_02) > arb(0)

    n = M_entry["dim"]
    W1 = M_entry["W1"]
    secs = [
        (M_entry["M1c"], d_1c), (M_entry["M1cc"], d_1cc),
        (M_entry["M2vv"], d_2vv), (M_entry["M2cv"], d_2cv), (M_entry["M2cc"], d_2cc),
        (M_entry["M01"], d_01), (M_entry["M02"], d_02),
    ]
    if not fake_drop_m1v:
        secs.insert(0, (M_entry["M1v"], d_1v))
    S = [[sum((mat[i][j] / den for mat, den in secs), arb(0)) for j in range(n)] for i in range(n)]
    base = [[(W1[i][j] - (mu_min_lb if i == j else arb(0))) / tau0 - S[i][j] for j in range(n)] for i in range(n)]
    lo = arb(0)
    hi = max((sum((abs(S[i][j]) for j in range(n)), arb(0)) for i in range(n)), key=lambda x: x.upper()).upper()
    assert arb_cholesky_pd([[base[i][j] + (hi if i == j else arb(0)) for j in range(n)] for i in range(n)])
    for _ in range(iters):
        mid = (lo + hi) / arb(2)
        if arb_cholesky_pd([[base[i][j] + (mid if i == j else arb(0)) for j in range(n)] for i in range(n)]):
            hi = mid
        else:
            lo = mid
    return True, hi.upper()


# ---------------------------------------------------------------------------
# Exact degree-5 truncated power series + Cauchy disk remainder on |z| = r_c!
# ---------------------------------------------------------------------------
class _Jet:
    __slots__ = ("c",)

    def __init__(self, coeffs: list[arb]):
        self.c = coeffs

    @staticmethod
    def const(v: arb, deg: int) -> "_Jet":
        return _Jet([v] + [arb(0)] * deg)

    @staticmethod
    def var(v0: arb, deg: int) -> "_Jet":
        arr = [v0] + [arb(0)] * deg
        arr[1] = arb(1)
        return _Jet(arr)

    def __add__(self, o):
        d = len(self.c)
        if isinstance(o, _Jet):
            return _Jet([self.c[i] + o.c[i] for i in range(d)])
        return _Jet([self.c[0] + o] + self.c[1:])

    def __radd__(self, o):
        return self + o

    def __sub__(self, o):
        d = len(self.c)
        if isinstance(o, _Jet):
            return _Jet([self.c[i] - o.c[i] for i in range(d)])
        return _Jet([self.c[0] - o] + self.c[1:])

    def __rsub__(self, o):
        return _Jet([o - self.c[0]] + [-x for x in self.c[1:]])

    def __neg__(self):
        return _Jet([-x for x in self.c])

    def __mul__(self, o):
        d = len(self.c)
        if isinstance(o, _Jet):
            out = [arb(0)] * d
            for i in range(d):
                for j in range(d - i):
                    out[i + j] += self.c[i] * o.c[j]
            return _Jet(out)
        return _Jet([x * o for x in self.c])

    def __rmul__(self, o):
        return self * o

    def __truediv__(self, o):
        d = len(self.c)
        if isinstance(o, _Jet):
            inv = arb(1) / o.c[0]
            out = [arb(0)] * d
            for k in range(d):
                s = self.c[k]
                for j in range(1, k + 1):
                    s -= o.c[j] * out[k - j]
                out[k] = s * inv
            return _Jet(out)
        inv = arb(1) / o
        return _Jet([x * inv for x in self.c])

    def __pow__(self, e: int):
        d = len(self.c)
        r = _Jet.const(arb(1), d - 1)
        for _ in range(e):
            r = r * self
        return r

    def sqrt(self):
        d = len(self.c)
        out = [arb(0)] * d
        out[0] = self.c[0].sqrt()
        inv2 = arb(1) / (arb(2) * out[0])
        for k in range(1, d):
            s = self.c[k]
            for j in range(1, k):
                s -= out[j] * out[k - j]
            out[k] = s * inv2
        return _Jet(out)


def _eval_scr_generic(N: int, tau_val, st: tuple[fmpq, fmpq, fmpq, fmpq], mode: str):
    """Evaluate exact scaled energy E_scr(N, tau)/Z^2 in either 'jet' (deg 5) or 'acb' mode."""
    s1, s2, s3, mix_c = st
    is_acb = (mode == "acb")
    zero = acb(0) if is_acb else _Jet.const(arb(0), 5)
    one_s = acb(1) if is_acb else arb(1)
    two_s = acb(2) if is_acb else arb(2)
    three_s = acb(3) if is_acb else arb(3)
    six_s = acb(6) if is_acb else arb(6)
    one_c = acb(1) if is_acb else _Jet.const(arb(1), 5)

    def sc(x: arb):
        return acb(x) if is_acb else x

    def sto(p: int, a):
        return (acb(factorial(p)) if is_acb else _Jet.const(arb(factorial(p)), 5)) / (a ** (p + 1))

    z1 = one_s - sc(arb_q(s1)) * tau_val
    z2 = one_s - sc(arb_q(s2)) * tau_val
    z3 = one_s - sc(arb_q(s3)) * tau_val

    def ov_t(t1, t2):
        s = zero
        for n1, a1, c1 in t1:
            for n2, a2, c2 in t2:
                s = s + c1 * c2 * sto(n1 + n2, a1 + a2)
        return s

    def norm_t(t):
        ov_val = ov_t(t, t)
        if is_acb:
            assert ov_val.real.lower() > arb(0), f"Non-holomorphic sqrt arg: {ov_val}"
        nrm = ov_val.sqrt()
        return [(n_, a_, c_ / nrm) for n_, a_, c_ in t]

    if is_acb:
        assert z1.real.lower() > arb(0) and z2.real.lower() > arb(0) and z3.real.lower() > arb(0)
    # Exact analytic norms (zero cancellation on acb arc balls!):
    #   <1s|1s> = 1 for 2 z1^{3/2} r e^{-z1 r}
    #   <2s_r|2s_r> = 1 for (z2^{3/2}/sqrt(2)) r (1 - z2 r/2) e^{-z2 r/2}
    #   <2p|2p> = 1 for (z3^{5/2}/(2 sqrt(6))) r^2 e^{-z3 r/2}
    v1 = [(1, z1, two_s * z1 * z1.sqrt())]
    a2s = z2 * z2.sqrt() / two_s.sqrt()
    v2r = [(1, z2 / two_s, a2s), (2, z2 / two_s, -a2s * z2 / two_s)]
    # Exact cancellation-free overlap <1s(z1)|2s_r(z2)> = 2*sqrt(2)*z1^(3/2)*z2^(3/2)*(z1-z2)/(z1+z2/2)^4!
    dz12 = sc(arb_q(s2 - s1)) * tau_val
    s12 = (two_s * two_s.sqrt() * z1 * z1.sqrt() * z2 * z2.sqrt() * dz12) / ((z1 + z2 / two_s) ** 4)
    if not is_acb:
        s12_chk = ov_t(v1, v2r)
        assert abs(s12.c[0] - s12_chk.c[0]).upper() < arb(10) ** (-95)
        assert abs(s12.c[1] - s12_chk.c[1]).upper() < arb(10) ** (-95)
    v2_raw = v2r + [(n_, a_, -s12 * c_) for n_, a_, c_ in v1]
    # Exact ||v2_raw||^2 = 1 - s12^2 (since v1, v2r are unit normalized!)
    n2_sq = one_s - s12 * s12
    if is_acb:
        assert n2_sq.real.lower() > arb(0), f"Non-holomorphic GS norm: {n2_sq}"
    n2 = n2_sq.sqrt()
    v2 = [(n_, a_, c_ / n2) for n_, a_, c_ in v2_raw]
    v3 = [(2, z3 / two_s, z3 * z3 * z3.sqrt() / (two_s * six_s.sqrt()))]

    def h1_t(t, l):
        ll = sc(arb(l * (l + 1))) / two_s
        tot = zero
        for n1, a1, c1 in t:
            for n2, a2, c2 in t:
                aa = a1 + a2
                tv = zero
                k1_l = ((acb(n1) if is_acb else _Jet.const(arb(n1), 5)), n1 - 1)
                k2_l = ((acb(n2) if is_acb else _Jet.const(arb(n2), 5)), n2 - 1)
                for k1, p1 in (k1_l, (-a1, n1)):
                    for k2, p2 in (k2_l, (-a2, n2)):
                        if p1 >= 0 and p2 >= 0:
                            tv = tv + k1 * k2 * sto(p1 + p2, aa) / two_s
                if l > 0:
                    tv = tv + sto(n1 + n2 - 2, aa) * ll
                tot = tot + c1 * c2 * (tv - sto(n1 + n2 - 1, aa))
        return tot

    def rk_t(k, ta, tb, tc, td):
        p1 = [(n1 + n2 + k, a1 + a2, c1 * c2) for n1, a1, c1 in ta for n2, a2, c2 in tc]
        p2 = [(n1 + n2 - k - 1, a1 + a2, c1 * c2) for n1, a1, c1 in tb for n2, a2, c2 in td]

        def hi(pi, po):
            s = zero
            for p_i, a_i, c_i in pi:
                fac = c_i * sc(arb(factorial(p_i))) / (a_i ** (p_i + 1))
                for p_o, a_o, c_o in po:
                    v = sto(p_o, a_o)
                    aj = one_c
                    fj = one_s
                    for j in range(p_i + 1):
                        if j > 0:
                            fj = fj * sc(arb(j))
                            aj = aj * a_i
                        v = v - (aj / fj) * sto(p_o + j, a_o + a_i)
                    s = s + fac * c_o * v
            return s

        p1b = [(n1 + n2 + k, a1 + a2, c1 * c2) for n1, a1, c1 in tb for n2, a2, c2 in td]
        p2b = [(n1 + n2 - k - 1, a1 + a2, c1 * c2) for n1, a1, c1 in ta for n2, a2, c2 in tc]
        return hi(p1, p2) + hi(p1b, p2b)

    def cfg(ns: int, kp: int):
        cF2 = {0: 0, 1: 0, 2: -5, 3: -15, 4: -15, 5: -20, 6: -30}[kp]
        E = h1_t(v1, 0) * two_s + h1_t(v2, 0) * sc(arb(ns)) + h1_t(v3, 1) * sc(arb(kp))
        W = rk_t(0, v1, v1, v1, v1) + (rk_t(0, v1, v2, v1, v2) * two_s - rk_t(0, v1, v2, v2, v1)) * sc(arb(ns))
        if ns == 2:
            W = W + rk_t(0, v2, v2, v2, v2)
        if kp > 0:
            W = W + (rk_t(0, v1, v3, v1, v3) * two_s - rk_t(1, v1, v3, v3, v1) / three_s) * sc(arb(kp))
            W = W + (rk_t(0, v2, v3, v2, v3) * sc(arb(ns)) - rk_t(1, v2, v3, v3, v2) * sc(arb(ns)) / six_s) * sc(arb(kp))
            W = W + rk_t(0, v3, v3, v3, v3) * sc(arb(comb(kp, 2))) + rk_t(2, v3, v3, v3, v3) * sc(arb_q(q(cF2, 25)))
        return E + tau_val * W

    cc = sc(arb_q(mix_c))
    if N == 4:
        eA = cfg(2, 0)
        eB = h1_t(v1, 0) * two_s + h1_t(v3, 1) * two_s + tau_val * (
            rk_t(0, v1, v1, v1, v1)
            + (rk_t(0, v1, v3, v1, v3) * two_s - rk_t(1, v1, v3, v3, v1) / three_s) * two_s
            + rk_t(0, v3, v3, v3, v3) + rk_t(2, v3, v3, v3, v3) * sc(arb_q(q(2, 5)))
        )
        vAB = tau_val * rk_t(1, v2, v2, v3, v3) / three_s.sqrt()
        return (eA + eB * (cc * cc) - vAB * (two_s * cc)) / (one_s + cc * cc)
    if N == 5:
        eA = cfg(2, 1)
        eB = h1_t(v1, 0) * two_s + h1_t(v3, 1) * three_s + tau_val * (
            rk_t(0, v1, v1, v1, v1)
            + (rk_t(0, v1, v3, v1, v3) * two_s - rk_t(1, v1, v3, v3, v1) / three_s) * three_s
            + rk_t(0, v3, v3, v3, v3) * three_s
        )
        vAB = tau_val * rk_t(1, v2, v2, v3, v3) * (two_s.sqrt() / three_s)
        return (eA + eB * (cc * cc) - vAB * (two_s * cc)) / (one_s + cc * cc)
    if N == 6:
        eA = cfg(2, 2)
        eB = cfg(0, 4)
        vAB = tau_val * rk_t(1, v2, v2, v3, v3) / three_s
        return (eA + eB * (cc * cc) - vAB * (two_s * cc)) / (one_s + cc * cc)
    return cfg(2, N - 4)


def certify_e2_upper_bound_cauchy_arb(
    N: int,
    mu_min_ub: arb,
    Z0_int: int,
    st: tuple[fmpq, fmpq, fmpq, fmpq],
    n_arc: int = 32,
) -> dict:
    """Certify E^F(N, Z) <= lam_0(N) Z^2 + mu_min_ub Z + e2_ub FOR ALL real Z >= Z0_int!
    Uses exact degree-5 point Taylor jet at tau=0 + Cauchy disk remainder on |z| = 1/5
    with harmonic Re > 0 analyticity verification on all n_arc arc boxes covering |z| = 1/5!
    """
    lam0 = arb_q(q(-1) - q(N - 2, 8))
    tau0 = arb(1) / arb(Z0_int)
    jt = _eval_scr_generic(N, _Jet.var(arb(0), 5), st, "jet")
    a0, a1, a2, a3, a4, a5 = jt.c
    assert abs(a0 - lam0).upper() < arb(10) ** (-90), f"f(0) != lam0 for N={N}"
    assert a1.upper() <= mu_min_ub.upper() + arb(10) ** (-9), f"N={N}: a1={a1.str(12)} > mu_min_ub={mu_min_ub.str(12)}"
    # Strictly handle tiny a1 - mu_min_ub excess (if <= 1e-9, absorb as excess/tau0? Wait: only valid at tau0 if <=0!)
    # Enforce exact a1 <= mu_min_ub!
    assert a1.upper() <= mu_min_ub.upper(), f"Strict a1<=mu_min_ub violated for N={N}: {a1 - mu_min_ub}"

    r_c = arb_q(q(1, 6) if N == 4 else (q(1, 8) if N in (5, 6) else q(1, 10)))
    assert tau0.upper() < r_c.lower()
    M_r = arb(0)
    pi = arb.pi()
    n_arc_use = 48 if n_arc < 48 else n_arc
    for k in range(n_arc_use):
        th_a = arb(2) * pi * arb(k) / arb(n_arc_use)
        th_b = arb(2) * pi * arb(k + 1) / arb(n_arc_use)
        th_mid = (th_a + th_b) / arb(2)
        th_rad = (th_b - th_a) / arb(2)
        z_mid = acb(r_c * th_mid.cos(), r_c * th_mid.sin())
        rad_z = (r_c * th_rad).upper()
        z_ball = acb(arb(z_mid.real, rad_z), arb(z_mid.imag, rad_z))
        mag = abs(_eval_scr_generic(N, z_ball, st, "acb")).upper()
        if mag.upper() > M_r.upper():
            M_r = mag
    assert M_r.lower() > arb(0)
    # Degree-6 Cauchy remainder: |f(tau) - sum_{j=0}^5 a_j tau^j| <= M_r * (tau/r_c)^6 / (1 - tau/r_c)
    rem_6 = (M_r * (tau0 ** 4) / ((r_c ** 6) * (arb(1) - tau0 / r_c))).upper()
    assert rem_6.lower() > arb(0)
    # Bound a3*tau + a4*tau^2 + a5*tau^3 for ALL tau in [0, tau0] (using upper bound on positive parts!)
    tail_poly = (
        max(arb(0), (a3 * tau0).upper())
        + max(arb(0), (a4 * tau0 * tau0).upper())
        + max(arb(0), (a5 * (tau0 ** 3)).upper())
    ).upper()
    e2_ub = (a2 + tail_poly + rem_6).upper()
    return {
        "a1": a1, "a2": a2, "a3": a3, "M_r": M_r,
        "tail_poly": tail_poly, "rem_6": rem_6, "e2_ub": e2_ub,
    }


def get_exact_mix_c(N: int) -> fmpq:
    if N >= 7:
        return q(0)
    u1s, u2s, u2p = hyd_u_orbitals()
    rad = {(1, 0): u1s, (2, 0): u2s, (2, 1): u2p}
    rk = lambda k, a, b, c, d: slater_R_arb(k, a, b, c, d, rad)
    R1 = rk(1, (2, 0), (2, 0), (2, 1), (2, 1))
    F0ss = rk(0, (2, 0), (2, 0), (2, 0), (2, 0))
    F0sp = rk(0, (2, 0), (2, 1), (2, 0), (2, 1))
    G1sp = rk(1, (2, 0), (2, 1), (2, 1), (2, 0))
    F0pp = rk(0, (2, 1), (2, 1), (2, 1), (2, 1))
    F2pp = rk(2, (2, 1), (2, 1), (2, 1), (2, 1))
    c2s = arb(2) * rk(0, (1, 0), (2, 0), (1, 0), (2, 0)) - rk(0, (1, 0), (2, 0), (2, 0), (1, 0))
    c2p = arb(2) * rk(0, (1, 0), (2, 1), (1, 0), (2, 1)) - rk(1, (1, 0), (2, 1), (2, 1), (1, 0)) / arb(3)
    if N == 4:
        d = (arb(2) * c2p + F0pp + arb_q(q(2, 5)) * F2pp) - (arb(2) * c2s + F0ss)
        v = R1 / arb(3).sqrt()
    elif N == 5:
        d = (arb(3) * c2p + arb(3) * F0pp) - (arb(2) * c2s + c2p + F0ss + arb(2) * F0sp - G1sp / arb(3))
        v = arb(2).sqrt() * R1 / arb(3)
    else:
        d = (arb(4) * c2p + arb(6) * F0pp - arb_q(q(3, 5)) * F2pp) - (
            arb(2) * c2s + arb(2) * c2p + F0ss + arb(4) * F0sp - arb(2) * G1sp / arb(3) + F0pp - F2pp / arb(5)
        )
        v = R1 / arb(3)
    c_opt = ((d * d + arb(4) * v * v).sqrt() - d) / (arb(2) * v)
    num = int((c_opt * arb(10 ** 12)).mid().floor().str(20, radius=False).split(".")[0])
    return q(num, 10 ** 12)


def default_screen_params() -> dict[int, tuple[fmpq, fmpq, fmpq, fmpq]]:
    return {
        4: (q(30, 100), q(116, 100), q(150, 100), get_exact_mix_c(4)),
        5: (q(31, 100), q(136, 100), q(217, 100), get_exact_mix_c(5)),
        6: (q(33, 100), q(156, 100), q(250, 100), get_exact_mix_c(6)),
        7: (q(35, 100), q(176, 100), q(283, 100), q(0)),
        8: (q(37, 100), q(195, 100), q(321, 100), q(0)),
        9: (q(39, 100), q(215, 100), q(357, 100), q(0)),
    }


def certify_atom_tier1(
    N: int,
    Z0_int: int,
    built: dict,
    mu_min: dict,
    s_params: dict,
    fake_c1=None,
    fake_drop_m1v: bool = False,
) -> dict:
    M_data = built["M_data"]
    ok_lo, c2_lo = certify_c2_lower_arb(M_data[N - 1], mu_min[N - 1][0], Z0_int, fake_drop_m1v=fake_drop_m1v)
    ok_hi, c2_hi = certify_c2_lower_arb(M_data[N + 1], mu_min[N + 1][0], Z0_int, fake_drop_m1v=fake_drop_m1v)
    e2_info = certify_e2_upper_bound_cauchy_arb(N, mu_min[N][1], Z0_int, s_params[N], n_arc=32)
    c1_lb = (mu_min[N - 1][0] + mu_min[N + 1][0] - arb(2) * mu_min[N][1]).lower() if fake_c1 is None else fake_c1
    c2_tot = (c2_lo + c2_hi + arb(2) * e2_info["e2_ub"]).upper()
    margin_lb = (c1_lb * arb(Z0_int) - c2_tot).lower()
    ok = bool(ok_lo and ok_hi and c1_lb.lower() > arb(0) and margin_lb.lower() > arb(0))
    return {
        "ok": ok, "N": N, "Z0": Z0_int, "c1_lb": c1_lb,
        "c2_lo": c2_lo, "c2_hi": c2_hi, "e2_info": e2_info,
        "c2_tot": c2_tot, "margin_lb": margin_lb,
    }


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    built = build_all_sector_matrices_arb(range(3, 11))
    M_data = built["M_data"]
    mu_min = {M: certify_mu_min_arb(M_data[M]["W1"], iters=34) for M in range(3, 11)}
    sp = default_screen_params()
    Z0_r92 = {4: 1373, 5: 2634, 6: 3931, 7: 5025, 8: 8001, 9: 10868}
    Z0_try = {4: 43, 5: 67, 6: 94, 7: 118, 8: 170, 9: 218}
    for N in range(4, 10):
        z = Z0_try[N]
        res = certify_atom_tier1(N, z, built, mu_min, sp)
        while not res["ok"]:
            z += 1
            res = certify_atom_tier1(N, z, built, mu_min, sp)
        ei = res["e2_info"]
        cut = arb(Z0_r92[N]) / arb(z)
        print(
            f"[N={N}] ALL real Z >= {z:3d} ({cut.str(5,radius=False)}x vs R92-L6 {Z0_r92[N]}) "
            f"margin_lb={res['margin_lb'].str(6,radius=False)} "
            f"e2={ei['a2'].str(6,radius=False)} rem6={ei['rem_6'].str(4,radius=False)} "
            f"M_r={ei['M_r'].str(5,radius=False)} ok={res['ok']}",
            flush=True,
        )
    print(f"Elapsed: {int(time.perf_counter()-t0)}s")
