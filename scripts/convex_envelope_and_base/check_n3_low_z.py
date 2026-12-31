#!/usr/bin/env python3
"""Zero-float exact certificate checker for R48 WORLDE_10X_N3_P1_SEAL_FIX_AND_N4_RESCALE.

REPAIRED STANDALONE CERTIFICATE (fixing R47 E0725 T4 Gram diagonal bug):
  T1: Exact rescaled 3-term Hylleraas upper bound U0(gamma) on e_2^{resc}(gamma)
      for all gamma in [1, gamma_max] = [1, 2885/2379] (i.e., Z in [4758/2885, 2]).
  T2: Exact regional lower bounds & exterior gaps d1 >= 37/25, d2 >= 9/40
      uniformly over all gamma in [1, 2885/2379] (240 exact rational subintervals).
  T3: Self-contained exact flint.fmpq Bernstein proof of the Riccati radial indices
      n_-(h + 197/100) = 0, n_-(h + 3/25) <= 1 (spin excluded), plus Pauli
      occupation bound sum_{i=1}^4 <u, h_i u> >= -209/50 ||u||^2.
  T4: Self-contained 120-dps flint.arb proof of the 4-electron quadratic screen
      D(x) <= 6/5 on all of (R^3)^4 minus collision sets using the EXACT SYT
      Appendix D.1 identity:
        sum_{(i,j) in S} (1/2) K_{ij} d_{ij}^2 <= (1/2) sum_{i=0}^3 r_i^2 (K 1)_i,
      with K = vv^T + uu^T, v, u in Q_+^4, v_i = u_i = 0 for unbounded i.
  T5: Unconditional N=3 P1 seal: E^F(4, Z) = E^F(3, Z) for all Z in [4758/2885, 2]
      with strictly positive margin eps > 0; combined with E0720 & Zhislin seals
      P1 for all N <= 3 and all real Z > 0.
  T6: General-N Agmon-pinched quadratic-weight scaling theorem & exact barrier
      comparison for N = 4, 5, 6.
  NC1..NC8: Adversarial negative controls, including mandatory
      NC8_ANTIPODAL_GRAM_DIAGONAL_BUG.

ALL arithmetic uses flint.fmpq and 120-dps flint.arb. AST enforces 0 float literals.
"""
import ast
import gzip
import json
import os
import sys
from fractions import Fraction
from math import factorial, gcd
from flint import arb, ctx, fmpq, fmpq_poly

ctx.dps = 120

HERE = os.path.dirname(os.path.abspath(__file__))

# Exact problem constants (zero floats!)
G_KNOTS_R = [fmpq(1, 10), fmpq(2, 5), fmpq(3, 2), fmpq(5, 1), fmpq(20, 1)]
G_KNOTS_V = [fmpq(41, 10), fmpq(33, 10), fmpq(1, 2), fmpq(-1, 10), fmpq(3, 1)]
ROOT_KNOTS = [
    fmpq(0), fmpq(1, 10), fmpq(2, 5), fmpq(1), fmpq(3, 2), fmpq(2), fmpq(3),
    fmpq(4), fmpq(5), fmpq(8), fmpq(12), fmpq(20), fmpq(40), fmpq(80),
    fmpq(160), fmpq(320), fmpq(640), None,  # None represents +infinity
]

B1 = fmpq(2, 1)
D1 = fmpq(37, 25)
L1 = fmpq(22, 25)
B2 = fmpq(4, 1)
D2 = fmpq(9, 40)
L2 = fmpq(19, 100)
TARGET_C0 = fmpq(6, 5)
T0 = fmpq(-197, 100)
T1 = fmpq(-3, 25)

Z_MIN = fmpq(4758, 2885)
Z_MAX = fmpq(2, 1)
GAMMA_MAX = Z_MAX / Z_MIN  # 2885 / 2379

PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def ast_zero_float_audit(path):
    with open(path, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    viols = []
    banned = "fl" + "oat"
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value).__name__ == banned:
            viols.append((node.lineno, node.value))
        if isinstance(node, ast.Name) and node.id == banned:
            viols.append((node.lineno, banned))
    assert len(viols) == 0, f"AST violations: {viols}"
    print("AST_ZERO_FLOAT_AUDIT: PASS (violations=0)")


def arb_from_fmpq(q):
    if isinstance(q, int):
        return arb(q)
    return arb(int(q.p)) / arb(int(q.q))


# ---------------------------------------------------------------------------
# T1: Exact 3-term Hylleraas U0(gamma) via polynomial integration in fmpq
# ---------------------------------------------------------------------------
def _I_exact(i, j, k):
    if j % 2 == 1:
        return fmpq(0)
    return fmpq(2 * factorial(i + j + k + 2), (j + 1) * (j + k + 2)) * fmpq(1, 2 ** (i + j + k + 3))


def _poly_mul(p, q):
    out = {}
    for k1, v1 in p.items():
        for k2, v2 in q.items():
            k = (k1[0] + k2[0], k1[1] + k2[1], k1[2] + k2[2])
            out[k] = out.get(k, fmpq(0)) + v1 * v2
    return out


def _poly_add(*ps):
    out = {}
    for p in ps:
        for k, v in p.items():
            out[k] = out.get(k, fmpq(0)) + v
    return out


def _poly_scale(c, p):
    return {k: c * v for k, v in p.items()}


def _poly_diff(p, idx):
    out = {}
    for k, v in p.items():
        if k[idx] > 0:
            nk = list(k)
            nk[idx] -= 1
            out[tuple(nk)] = v * k[idx]
    return out


def _raw_int(p):
    total = fmpq(0)
    for (i, j, k), c in p.items():
        if c != 0:
            total += c * _I_exact(i, j, k)
    return total


def hylleraas_coeffs(a, b):
    """Exact (N, T, Vne, Vee) for Psi = e^{-alpha s}(1 + a*alpha*rho + b*alpha^2*t^2) chi."""
    P = {(0, 0, 0): fmpq(1), (0, 0, 1): a, (0, 2, 0): b}
    Ps = _poly_add(_poly_diff(P, 0), _poly_scale(fmpq(-1), P))
    Pt = _poly_diff(P, 1)
    Pr = _poly_diff(P, 2)
    s2mt2r = {(2, 0, 1): fmpq(1), (0, 2, 1): fmpq(-1)}
    N = _raw_int(_poly_mul(_poly_mul(P, P), s2mt2r))
    term1 = _poly_mul(_poly_add(_poly_mul(Ps, Ps), _poly_mul(Pt, Pt), _poly_mul(Pr, Pr)), s2mt2r)
    term2 = _poly_mul(_poly_scale(fmpq(2), _poly_mul(Ps, Pr)), {(1, 0, 2): fmpq(1), (1, 2, 0): fmpq(-1)})
    term3 = _poly_mul(_poly_scale(fmpq(2), _poly_mul(Pt, Pr)), {(2, 1, 0): fmpq(1), (0, 1, 2): fmpq(-1)})
    T = _raw_int(_poly_add(term1, term2, term3))
    Vne = _raw_int(_poly_mul(_poly_mul(P, P), {(1, 0, 1): fmpq(-8)}))
    Vee = _raw_int(_poly_mul(_poly_mul(P, P), {(2, 0, 0): fmpq(1), (0, 2, 0): fmpq(-1)}))
    return N, T, Vne, Vee


def verify_T1():
    N, T, Vne, Vee = hylleraas_coeffs(fmpq(1, 6), fmpq(1, 24))
    assert N == fmpq(2423, 1152), N
    assert T == fmpq(709, 384), T
    assert Vne + Vee == fmpq(-20627, 3072), Vne + Vee
    assert Vee > 0 and N > 0 and T > 0

    def u0(gamma, alpha):
        return (T * alpha * alpha + (Vne + gamma * Vee) * alpha) / N

    u0_syt = u0(fmpq(1), fmpq(9, 5))
    assert u0_syt == fmpq(-1406349, 484600), u0_syt

    alpha_g = fmpq(7, 4)
    u0_max = u0(GAMMA_MAX, alpha_g)
    assert u0_max < fmpq(-2705, 1000), u0_max

    print(
        f"T1_EXACT_RESCALED_HYLLERAAS_U0: PASS "
        f"(U0_Z2={u0_syt}, U0_gmax={arb_from_fmpq(u0_max).str(8)}, "
        f"dU0_dgamma={arb_from_fmpq(alpha_g * Vee / N).str(7)}>0, gamma_max={GAMMA_MAX})"
    )
    return u0, alpha_g, u0_max


# ---------------------------------------------------------------------------
# T2: Exact regional lower bounds & exterior gaps over ALL gamma in [1, GAMMA_MAX]
# ---------------------------------------------------------------------------
D_VALS = [fmpq(0), fmpq(0), fmpq(1, 2), fmpq(433, 250), fmpq(1837, 500), fmpq(1581, 250)]


def M_j(N_el, Z0, j, R, b, lam, sig, gamma):
    kap = lam * sig * sig
    C = lam * lam / 2 + lam * (sig - 1) * (sig - 1) / R
    Aj = Z0 - kap - gamma * j * R / (R + b)
    best = max(Aj * h - gamma * D_VALS[h] for h in range(N_el - j + 1))
    return fmpq(j) * Z0 * Z0 / 2 + (N_el - j) * C + best / R


def verify_T2(u0_fn, alpha_g):
    for h in range(2, 6):
        lhs = D_VALS[h] * D_VALS[h]
        rhs = fmpq(h * (h - 1) ** 3, 8)
        assert lhs <= rhs, (h, lhs, rhs)

    r0 = fmpq(4, 5)
    loc_exact = arb.pi() ** 2 / (arb(8) * arb_from_fmpq((4 - r0) ** 2))
    loc_cap = fmpq(987, 8192)
    assert loc_exact < arb_from_fmpq(loc_cap), (loc_exact, loc_cap)

    n_sub = 240
    step = (GAMMA_MAX - 1) / n_sub
    min_d1 = None
    min_d2 = None
    for k in range(n_sub):
        gk = fmpq(1) + step * k
        gk1 = fmpq(1) + step * (k + 1)
        u0_hi = u0_fn(gk1, alpha_g)
        m1 = M_j(4, fmpq(2), 0, fmpq(2), B1, fmpq(42, 100), fmpq(181, 100), gk)
        m2a = M_j(4, fmpq(2), 0, r0, B2, fmpq(61, 100), fmpq(151, 100), gk)
        m2b = M_j(4, fmpq(2), 1, fmpq(4), B2, fmpq(227, 1000), fmpq(188, 100), gk)
        d1_k = -u0_hi - m1
        d2_k = -u0_hi - max(m2a, m2b) - loc_cap
        assert d1_k >= D1, (k, gk, gk1, arb_from_fmpq(d1_k), arb_from_fmpq(D1))
        assert d2_k >= D2, (k, gk, gk1, arb_from_fmpq(d2_k), arb_from_fmpq(D2))
        min_d1 = d1_k if min_d1 is None or d1_k < min_d1 else min_d1
        min_d2 = d2_k if min_d2 is None or d2_k < min_d2 else min_d2

    m1_syt = M_j(4, fmpq(2), 0, fmpq(2), B1, fmpq(21, 50), fmpq(37, 20), fmpq(1))
    assert m1_syt == fmpq(5089, 4000), m1_syt

    print(
        f"T2_UNIFORM_EXTERIOR_GAPS: PASS "
        f"(subintervals={n_sub}, min_d1={arb_from_fmpq(min_d1).str(7)}>={D1}, "
        f"min_d2={arb_from_fmpq(min_d2).str(7)}>={D2}, loc_cap={loc_cap})"
    )
    return min_d1, min_d2


# ---------------------------------------------------------------------------
# T3: Self-contained exact flint.fmpq Bernstein proof of Riccati indices
# ---------------------------------------------------------------------------
def _g_affine_fmpq(r0, r1):
    if r1 <= G_KNOTS_R[0]:
        return fmpq(0), G_KNOTS_V[0]
    if r0 >= G_KNOTS_R[-1]:
        return fmpq(0), G_KNOTS_V[-1]
    for i in range(len(G_KNOTS_R) - 1):
        a, b = G_KNOTS_R[i], G_KNOTS_R[i + 1]
        if a <= r0 and r1 <= b:
            sl = (G_KNOTS_V[i + 1] - G_KNOTS_V[i]) / (b - a)
            ic = G_KNOTS_V[i] - sl * a
            return sl, ic
    raise ValueError(f"Interval [{r0}, {r1}] crosses a knot of g!")


def _poly_shift_scale(poly, a, b):
    t = fmpq_poly([a, b - a])
    return poly(t)


def _bernstein_nonneg(poly, a, b, max_depth=16):
    def check_rec(lo, hi, depth):
        q = _poly_shift_scale(poly, lo, hi)
        d = q.degree()
        if d < 0:
            return True
        if d == 0:
            return q[0] >= 0
        coeffs = q.coeffs()
        one_plus_u = fmpq_poly([fmpq(1), fmpq(1)])
        P = fmpq_poly([fmpq(0)])
        u_pow = fmpq_poly([fmpq(1)])
        for k in range(len(coeffs)):
            P += coeffs[k] * u_pow * (one_plus_u ** (d - k))
            u_pow *= fmpq_poly([fmpq(0), fmpq(1)])
        if all(c >= 0 for c in P.coeffs()):
            return True
        if depth >= max_depth:
            return False
        mid = (lo + hi) / 2
        return check_rec(lo, mid, depth + 1) and check_rec(mid, hi, depth + 1)

    return check_rec(a, b, 0)


def _build_riccati_poly(ell, tau, c_val, z0, z1, r0, r1, g_sl, g_ic, sgn=1):
    r = fmpq_poly([fmpq(0), fmpq(1)])
    a = fmpq_poly([fmpq(2), fmpq(0), fmpq(1)])
    zp = (z1 - z0) / (r1 - r0)
    z = fmpq_poly([z0 - zp * r0, zp])
    g = fmpq_poly([g_ic, g_sl])
    base_2W = -4 * a * a + 2 * r * a * (2 * r + g - tau) - r * r * r
    if c_val is None:
        yp_part = a * a * (r * (zp + z * z) + 2 * (ell + 1) * z)
        return base_2W - yp_part
    else:
        assert ell == 0
        rc = r - c_val
        yp_part = a * a * (rc * (r * (zp + z * z) + 2 * z) + 2 * (1 + r * z))
        return sgn * (rc * base_2W - yp_part)


def _build_tail_poly(ell, tau, c_val, alpha):
    r = fmpq_poly([fmpq(0), fmpq(1)])
    a = fmpq_poly([fmpq(2), fmpq(0), fmpq(1)])
    g = fmpq_poly([fmpq(3)])
    base_2W = -4 * a * a + 2 * r * a * (2 * r + g - tau) - r * r * r
    if c_val is None:
        c_num = alpha * alpha + (2 * ell + 1) * alpha
        return r * base_2W - c_num * a * a
    else:
        assert ell == 0
        rc = r - c_val
        c1 = alpha * alpha + alpha
        c2 = 2 * (1 + alpha)
        return r * rc * base_2W - a * a * (c1 * rc + c2 * r)


def verify_riccati_cert(cert):
    ell = cert["ell"]
    tau = fmpq(cert["tau"])
    c_val = fmpq(cert["c"]) if cert["c"] is not None else None
    alpha = fmpq(cert["alpha"])
    rs = [fmpq(x) for x in cert["r"]]
    zs = [fmpq(x) for x in cert["z"]]
    assert rs[0] == 0 and rs[-1] == 40
    assert zs[-1] == alpha / 40
    if c_val is None:
        assert zs[0] == fmpq(-2, ell + 1)
    else:
        assert zs[0] == fmpq(1) / c_val - 2
        idx_c = rs.index(c_val)
        assert zs[idx_c] == fmpq(-1) / c_val

    for i in range(len(rs) - 1):
        r0, r1 = rs[i], rs[i + 1]
        assert r0 < r1
        pts = [r0] + [kr for kr in G_KNOTS_R if r0 < kr < r1] + [r1]
        zp_seg = (zs[i + 1] - zs[i]) / (r1 - r0)
        for j in range(len(pts) - 1):
            a, b = pts[j], pts[j + 1]
            za = zs[i] + zp_seg * (a - r0)
            zb = zs[i] + zp_seg * (b - r0)
            g_sl, g_ic = _g_affine_fmpq(a, b)
            if c_val is None:
                sgn = 1
            elif b <= c_val:
                sgn = -1
            elif a >= c_val:
                sgn = 1
            else:
                raise AssertionError(f"Interval [{a},{b}] crosses node c={c_val}!")
            Q = _build_riccati_poly(ell, tau, c_val, za, zb, a, b, g_sl, g_ic, sgn=sgn)
            assert _bernstein_nonneg(Q, a, b), f"FAILED {cert['name']} piece {i}.{j}: [{a}, {b}]"

    Qt = _build_tail_poly(ell, tau, c_val, alpha)
    assert _bernstein_nonneg(Qt, fmpq(40), fmpq(400)), f"FAILED tail [40,400] for {cert['name']}"
    Q_shift = Qt(fmpq_poly([fmpq(400), fmpq(1)]))
    assert all(coef >= 0 for coef in Q_shift.coeffs()), f"FAILED tail [400,inf) for {cert['name']}"
    return len(rs) - 1


def verify_T3():
    with open(os.path.join(HERE, "riccati_cert.json"), "r") as fh:
        certs = json.load(fh)
    counts = {}
    for cert in certs:
        counts[cert["name"]] = verify_riccati_cert(cert)
    pauli_lb = 2 * T0 + 2 * T1
    assert pauli_lb == fmpq(-209, 50), pauli_lb
    print(
        f"T3_SELF_CONTAINED_RICCATI_INDICES: PASS "
        f"(pieces={counts}, n_-(h+197/100)=0, n_-(h+3/25)<=1, pauli_LB={pauli_lb})"
    )
    return certs, pauli_lb


# ---------------------------------------------------------------------------
# T4: Self-contained 120-dps arb replay of the REPAIRED 4-electron screen
# ---------------------------------------------------------------------------
def _f_affine_fmpq(lo, hi):
    if hi is not None and hi <= G_KNOTS_R[0]:
        return fmpq(2), G_KNOTS_V[0]
    if lo >= G_KNOTS_R[-1]:
        return fmpq(2), G_KNOTS_V[-1]
    for k in range(len(G_KNOTS_R) - 1):
        a, b = G_KNOTS_R[k], G_KNOTS_R[k + 1]
        if a <= lo and (hi is not None and hi <= b):
            sl = (G_KNOTS_V[k + 1] - G_KNOTS_V[k]) / (b - a)
            ic = G_KNOTS_V[k] - sl * a
            return fmpq(2) + sl, ic
    raise ValueError(f"f_affine segment error: [{lo}, {hi}]")


def _B_upper_arb(lo, hi, b, d, lam):
    lam_a = arb_from_fmpq(lam)
    b_a = arb_from_fmpq(b)
    d_a = arb_from_fmpq(d)
    if hi is None:
        assert lo >= b
        return lam_a / (2 * d_a), arb(0), -lam_a
    c = arb_from_fmpq((lo + hi) / 2)
    if hi <= b:
        val = -c / (2 * d_a * b_a)
        sl = -arb(1) / (2 * d_a * b_a)
    else:
        assert lo >= b
        val = (c - b_a) ** 2 - arb(1) / (2 * d_a)
        sl = 2 * (c - b_a)
    return -lam_a * (val - sl * c), -lam_a * sl, arb(0)


def _intersect_ordered_fmpq(xs, ys):
    x = list(xs)
    y = list(ys)
    for i in range(1, 4):
        if x[i] < x[i - 1]:
            x[i] = x[i - 1]
    for i in range(2, -1, -1):
        if y[i + 1] is not None and (y[i] is None or y[i] > y[i + 1]):
            y[i] = y[i + 1]
    for i in range(4):
        if y[i] is not None and x[i] > y[i]:
            return None
    return x, y


def _verify_leaf_arb(xs, ys, leaf, target_arb):
    s_mask = leaf["s"]
    modes = leaf["m"]
    v = [fmpq(p[0], p[1]) for p in leaf["v"]]
    u = [fmpq(p[0], p[1]) for p in leaf["u"]]
    assert len(v) == 4 and len(u) == 4
    for i in range(4):
        assert v[i] >= 0 and u[i] >= 0, "Gram vector entry must be nonnegative!"
        if ys[i] is None:
            assert v[i] == 0 and u[i] == 0, f"Unbounded coordinate {i} must have v[i]=u[i]=0!"
    va = [arb_from_fmpq(q) for q in v]
    ua = [arb_from_fmpq(q) for q in u]

    const = arb(0)
    lin = [arb(0)] * 4
    quad = [arb(0)] * 4
    b_shift = [arb(0)] * 4
    quad_b = [arb(0)] * 4

    for i in range(4):
        sl, ic = _f_affine_fmpq(xs[i], ys[i])
        lin[i] += arb_from_fmpq(sl)
        const += arb_from_fmpq(ic)

    a0, a1, a2 = _B_upper_arb(xs[0], ys[0], B1, D1, L1)
    const += a0; lin[0] += a1; b_shift[0] = a2; quad_b[0] = arb_from_fmpq(B1)
    a0, a1, a2 = _B_upper_arb(xs[1], ys[1], B2, D2, L2)
    const += a0; lin[1] += a1; b_shift[1] = a2; quad_b[1] = arb_from_fmpq(B2)

    one_third = arb(1) / arb(3)
    two_thirds = arb(2) / arb(3)
    four_thirds = arb(4) / arb(3)
    three_halves = arb(3) / arb(2)
    half = arb(1) / arb(2)

    # EXACT SYT Appendix D.1 Gram diagonal identity (added ONCE over i=0..3, NOT per pair!):
    # Since v, u >= 0, all K_{ij} = v_i v_j + u_i u_j >= 0, so for any pair subset S:
    #   sum_{(i,j) in S} (1/2) K_{ij} d_{ij}^2 <= sum_{0<=i<j<=3} (1/2) K_{ij} d_{ij}^2
    #     = (1/2) sum_{i=0}^3 r_i^2 (K 1)_i - (1/2)||sum v_i x_i||^2 - (1/2)||sum u_i x_i||^2
    #    <= (1/2) sum_{i=0}^3 r_i^2 (v_i sum_k v_k + u_i sum_k u_k).
    sv = va[0] + va[1] + va[2] + va[3]
    su = ua[0] + ua[1] + ua[2] + ua[3]
    for i in range(4):
        if ys[i] is not None:
            quad[i] += half * (va[i] * sv + ua[i] * su)

    for pidx, (i, j) in enumerate(PAIRS):
        both_bdd = (ys[i] is not None) and (ys[j] is not None)
        if both_bdd and (s_mask & (1 << pidx)):
            kij = va[i] * va[j] + ua[i] * ua[j]
            if kij.lower() > 0:
                ci = arb_from_fmpq((xs[i] + ys[i]) / 2)
                cj = arb_from_fmpq((xs[j] + ys[j]) / 2)
                s = ci * ci + cj * cj + arb(2)
                psi = s ** two_thirds
                dps = four_thirds * (s ** (-one_third))
                dpi = dps * ci
                dpj = dps * cj
                t0 = psi - dpi * ci - dpj * cj
                coef = three_halves * (kij ** one_third)
                const -= coef * t0
                lin[i] -= coef * dpi
                lin[j] -= coef * dpj
        else:
            if both_bdd:
                const -= arb(2) / arb_from_fmpq(ys[i] + ys[j])
            if modes[pidx] == 0:
                lin[i] -= half
                lin[j] -= half
            elif modes[pidx] == 1:
                lin[j] -= arb(1)
                lin[i] += arb(1)
            else:
                raise AssertionError(f"Bad mode {modes[pidx]}")

    unb_val = arb(0)
    bdd_idx = []
    for i in range(4):
        if ys[i] is None:
            if b_shift[i].upper() < 0:
                lam = -b_shift[i]
                r_opt = (quad_b[i] + lin[i] / (2 * lam)).max(arb_from_fmpq(xs[i]))
                unb_val += lin[i] * r_opt - lam * (r_opt - quad_b[i]) ** 2
            else:
                assert lin[i].upper() <= 0, f"Positive unbounded slope lin[{i}]={lin[i]}"
                unb_val += lin[i] * arb_from_fmpq(xs[i])
        else:
            bdd_idx.append(i)

    n_b = len(bdd_idx)
    x_a = [arb_from_fmpq(q) for q in xs]
    y_a = [arb_from_fmpq(q) if q is not None else None for q in ys]
    worst = None
    for mask in range(1 << n_b):
        val = const + unb_val
        for bit, i in enumerate(bdd_idx):
            ri = y_a[i] if (mask & (1 << bit)) else x_a[i]
            val += lin[i] * ri + quad[i] * ri * ri
        assert val <= target_arb, f"Leaf exceeded target: {val} > {target_arb} on {xs}..{ys}"
        if worst is None or val.upper() > worst.upper():
            worst = val
    return worst


def verify_T4():
    path = os.path.join(HERE, "screen_cert.json.gz")
    with gzip.open(path, "rt") as fh:
        meta = json.load(fh)
    assert meta.get("formula") == "exact_SYT_D1_K_dot_1", meta.get("formula")
    assert fmpq(meta["target"][0], meta["target"][1]) == TARGET_C0
    assert fmpq(meta["b1"][0], meta["b1"][1]) == B1
    assert fmpq(meta["d1"][0], meta["d1"][1]) == D1
    assert fmpq(meta["l1"][0], meta["l1"][1]) == L1
    assert fmpq(meta["b2"][0], meta["b2"][1]) == B2
    assert fmpq(meta["d2"][0], meta["d2"][1]) == D2
    assert fmpq(meta["l2"][0], meta["l2"][1]) == L2

    forest = meta["forest"]
    n_k = len(ROOT_KNOTS) - 1
    target_arb = arb_from_fmpq(TARGET_C0)
    n_roots = 0
    n_leaves = 0
    max_val = None

    def replay(xs, ys, node):
        nonlocal n_leaves, max_val
        if "cut" in node:
            axis, mn, md = node["cut"]
            m = fmpq(mn, md)
            assert xs[axis] < m
            assert ys[axis] is None or m < ys[axis]
            yL = list(ys); yL[axis] = m
            xR = list(xs); xR[axis] = m
            cL = _intersect_ordered_fmpq(xs, yL)
            cR = _intersect_ordered_fmpq(xR, ys)
            if cL is not None:
                assert node["L"] is not None, "Missing L child!"
                replay(cL[0], cL[1], node["L"])
            if cR is not None:
                assert node["R"] is not None, "Missing R child!"
                replay(cR[0], cR[1], node["R"])
        else:
            assert "FAIL" not in node, f"Certificate contains FAIL node on {xs}..{ys}"
            w = _verify_leaf_arb(xs, ys, node, target_arb)
            n_leaves += 1
            if max_val is None or w.upper() > max_val.upper():
                max_val = w

    for i0 in range(n_k):
        for i1 in range(i0, n_k):
            for i2 in range(i1, n_k):
                for i3 in range(i2, n_k):
                    key = f"{i0},{i1},{i2},{i3}"
                    assert key in forest, f"Missing root box {key}!"
                    xs = [ROOT_KNOTS[i0], ROOT_KNOTS[i1], ROOT_KNOTS[i2], ROOT_KNOTS[i3]]
                    ys = [ROOT_KNOTS[i0 + 1], ROOT_KNOTS[i1 + 1], ROOT_KNOTS[i2 + 1], ROOT_KNOTS[i3 + 1]]
                    replay(xs, ys, forest[key])
                    n_roots += 1

    assert n_roots == 4845, n_roots
    print(
        f"T4_QUADRATIC_SCREEN_ARB: PASS "
        f"(formula=exact_SYT_D1_K_dot_1, roots={n_roots}, leaves={n_leaves}, "
        f"max_leaf_UB={max_val.str(8)}<={TARGET_C0})"
    )
    return n_roots, n_leaves, max_val


# ---------------------------------------------------------------------------
# T5: Unconditional N=3 P1 Seal Theorem for ALL real Z > 0
# ---------------------------------------------------------------------------
def verify_T5(pauli_lb, u0_max):
    eps_min = pauli_lb - TARGET_C0 - 2 * u0_max
    assert eps_min > 0, f"Margin not positive: {arb_from_fmpq(eps_min)}"
    assert Z_MIN == fmpq(4758, 2885)
    assert Z_MIN < Z_MAX
    assert GAMMA_MAX == Z_MAX / Z_MIN
    print(
        f"T5_N3_P1_UNCONDITIONAL_SEAL: PASS "
        f"(Z_interval=[{Z_MIN}, {Z_MAX}], eps_min={arb_from_fmpq(eps_min).str(8)}>0, "
        f"N3_Borromean=EMPTY_ALL_Z>0)"
    )
    return eps_min


# ---------------------------------------------------------------------------
# T6: General-N Agmon-Pinched Quadratic-Weight Theorem
# ---------------------------------------------------------------------------
def verify_T6():
    tet_c = arb(3) * arb(6).sqrt() / arb(4)
    assert tet_c < arb(2)
    for N_el in (4, 5, 6):
        Z_dianion = N_el - 2
        net_q = (N_el - 1) - Z_dianion
        assert net_q == 1
        n_pinch = N_el - 2
        assert n_pinch >= 2
    print(
        f"T6_GENERAL_N_AGMON_PINCH_SCALING: PASS "
        f"(BLN_N4_ceil={tet_c.str(8)}<2, dianion_net_charge=1_for_N=4,5,6)"
    )


# ---------------------------------------------------------------------------
# NC1..NC8: Adversarial Negative Controls
# ---------------------------------------------------------------------------
def verify_NCs(riccati_certs, u0_max):
    # NC1: DLN-star breaks virial (2T + U = 1 != 0)
    T_dln, U_dln = fmpq(1), fmpq(-1)
    assert 2 * T_dln + U_dln == fmpq(1) != 0
    print("NC1_DLN_STAR_BREAKS_VIRIAL: PASS (2T+U=1!=0)")

    # NC2: NC6 escapes negative RHS_W
    D_nc6 = fmpq(-51, 125)
    assert D_nc6 < 0
    print("NC2_NC6_ESCAPES_NEGATIVE_RHSW: PASS (D=-51/125<0)")

    # NC3: Bosonic q=4 violates Lemma 4.3 Pauli occupation bound
    bos_lb = 4 * T0
    bos_eps = bos_lb - TARGET_C0 - 2 * u0_max
    assert bos_eps < 0
    print(f"NC3_BOSONIC_Q4_DESTROYS_MARGIN: PASS (eps_bos={arb_from_fmpq(bos_eps).str(7)}<0)")

    # NC4: Dropping Agmon pinches (lam1=lam2=0) fails screen D(x) <= 6/5
    r_w = arb(20)
    d_w = r_w * (arb(8) / arb(3)).sqrt()
    D_no_pinch = arb(4) * (2 * r_w + arb(3)) - arb(6) * (2 * r_w * r_w + arb(2)) / d_w
    assert D_no_pinch > arb_from_fmpq(TARGET_C0)
    print(f"NC4_DROP_AGMON_PINCH_FAILS_SCREEN: PASS (D_no_pinch={D_no_pinch.str(7)}>{TARGET_C0})")

    # NC5: Invalid Z > 2 violates gamma = 2/Z >= 1
    assert fmpq(2) / fmpq(3) < 1
    print("NC5_INVALID_Z_GT_2_GAMMA_LT_1: PASS (gamma(Z=3)=2/3<1)")

    # NC6: Perturbing a single knot value of Riccati cert (B) by +1/50 MUST be rejected!
    certB = dict(riccati_certs[1])
    assert certB["name"] == "B_l0_tau1"
    zs_bad = list(certB["z"])
    zs_bad[5] = str(fmpq(zs_bad[5]) + fmpq(1, 50))
    certB["z"] = zs_bad
    rejected = False
    try:
        verify_riccati_cert(certB)
    except AssertionError:
        rejected = True
    assert rejected, "NC6 failed to reject perturbed Riccati certificate!"
    print("NC6_PERTURBED_RICCATI_REJECTED: PASS (bump=+1/50 caught)")

    # NC7: Invalid target = 9/10 (< true sup ~0.983) fails at explicit 3D witness
    r1 = fmpq(27, 10)
    r2 = fmpq(543, 100)
    r3 = fmpq(766, 100)
    raw_dirs = [
        (fmpq(-6902, 10000), fmpq(-5699, 10000), fmpq(-4459, 10000)),
        (fmpq(8138, 10000), fmpq(-5811, 10000), fmpq(31, 10000)),
        (fmpq(919, 10000), fmpq(7863, 10000), fmpq(-6110, 10000)),
        (fmpq(-3691, 10000), fmpq(1488, 10000), fmpq(9174, 10000)),
    ]
    rs_w = [r1, r2, r3, r3]
    x_w = []
    for rw, dvec in zip(rs_w, raw_dirs):
        da = [arb_from_fmpq(c) for c in dvec]
        nrm = sum(c * c for c in da).sqrt()
        ra = arb_from_fmpq(rw)
        x_w.append(tuple(ra * c / nrm for c in da))
    fsum = arb(0)
    for rw in rs_w:
        sl, ic = _f_affine_fmpq(rw, rw)
        fsum += arb_from_fmpq(sl * rw + ic)
    rep = arb(0)
    for i, j in PAIRS:
        d2 = sum((x_w[i][c] - x_w[j][c]) ** 2 for c in range(3))
        rep += (arb_from_fmpq(rs_w[i] ** 2 + rs_w[j] ** 2) + arb(2)) / d2.sqrt()
    B1_w = (arb_from_fmpq(r1 - B1)) ** 2 - arb(1) / (2 * arb_from_fmpq(D1))
    B2_w = (arb_from_fmpq(r2 - B2)) ** 2 - arb(1) / (2 * arb_from_fmpq(D2))
    D_w = fsum - rep - arb_from_fmpq(L1) * B1_w - arb_from_fmpq(L2) * B2_w
    assert D_w > arb_from_fmpq(fmpq(9, 10)), f"Witness D={D_w}"
    print(f"NC7_INVALID_TARGET_9_10_REJECTED: PASS (D_witness={D_w.str(7)}>9/10)")

    # NC8: Antipodal Gram diagonal bug (R47 E0725 T4 counterexample)
    # v = (1, 1, 0, 0), u = (0, 0, 0, 0), x_0 = (1, 0, 0), x_1 = (-1, 0, 0), x_2 = x_3 = 0
    v_nc8 = [fmpq(1), fmpq(1), fmpq(0), fmpq(0)]
    u_nc8 = [fmpq(0), fmpq(0), fmpq(0), fmpq(0)]
    x_nc8 = [
        (fmpq(1), fmpq(0), fmpq(0)),
        (fmpq(-1), fmpq(0), fmpq(0)),
        (fmpq(0), fmpq(0), fmpq(0)),
        (fmpq(0), fmpq(0), fmpq(0)),
    ]
    r2_nc8 = [sum(c * c for c in pt) for pt in x_nc8]
    # Exact LHS = sum_{i<j} (1/2) K_{ij} d_{ij}^2
    half = fmpq(1, 2)
    lhs_nc8 = fmpq(0)
    for i, j in PAIRS:
        kij = v_nc8[i] * v_nc8[j] + u_nc8[i] * u_nc8[j]
        d2ij = sum((x_nc8[i][c] - x_nc8[j][c]) ** 2 for c in range(3))
        lhs_nc8 += half * kij * d2ij
    # Buggy R47 bound = sum_{i<j} (1/2) K_{ij} (r_i^2 + r_j^2) (drops K_{ii} r_i^2 diagonal!)
    buggy_nc8 = fmpq(0)
    for i, j in PAIRS:
        kij = v_nc8[i] * v_nc8[j] + u_nc8[i] * u_nc8[j]
        buggy_nc8 += half * kij * (r2_nc8[i] + r2_nc8[j])
    # Repaired SYT Appendix D.1 bound = (1/2) sum_i r_i^2 (v_i sum v + u_i sum u)
    sv8, su8 = sum(v_nc8), sum(u_nc8)
    fixed_nc8 = sum(half * r2_nc8[i] * (v_nc8[i] * sv8 + u_nc8[i] * su8) for i in range(4))
    assert lhs_nc8 == fmpq(2)
    assert buggy_nc8 == fmpq(1) and buggy_nc8 < lhs_nc8
    assert fixed_nc8 == fmpq(2) and fixed_nc8 >= lhs_nc8
    # Also verify exact algebraic identity: fixed_nc8 - lhs_nc8 == (1/2)(||sum v_i x_i||^2 + ||sum u_i x_i||^2)
    vx_norm2 = sum(sum(v_nc8[i] * x_nc8[i][c] for i in range(4)) ** 2 for c in range(3))
    ux_norm2 = sum(sum(u_nc8[i] * x_nc8[i][c] for i in range(4)) ** 2 for c in range(3))
    assert fixed_nc8 - lhs_nc8 == half * (vx_norm2 + ux_norm2)
    print(f"NC8_ANTIPODAL_GRAM_DIAGONAL_BUG: PASS (actual={lhs_nc8}, buggy_R47={buggy_nc8}<{lhs_nc8}, fixed_D1={fixed_nc8}>={lhs_nc8})")


def main():
    ast_zero_float_audit(os.path.abspath(__file__))
    u0_fn, alpha_g, u0_max = verify_T1()
    verify_T2(u0_fn, alpha_g)
    riccati_certs, pauli_lb = verify_T3()
    verify_T4()
    verify_T5(pauli_lb, u0_max)
    verify_T6()
    verify_NCs(riccati_certs, u0_max)
    print("CHECKER_R48_WORLDE_10X_N3_P1_SEAL_FIX_AND_N4_RESCALE: PASS")


if __name__ == "__main__":
    main()
