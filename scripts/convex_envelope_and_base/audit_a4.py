#!/usr/bin/env python3
"""Independent adversarial audit (A4) for R48 WORLDE_10X_N3_P1_SEAL_FIX_AND_N4_RESCALE.
Uses ONLY numpy/math/scipy/fractions (independent of flint.fmpq / flint.arb checker).
Includes FULL independent replay of EVERY leaf in screen_cert.json.gz using the
EXACT SYT Appendix D.1 K @ 1 formula!
Run with: python3 -W error audit_a4.py
"""
import gzip
import json
import math
import os
from fractions import Fraction
import numpy as np
from scipy.linalg import eigh_tridiagonal

HERE = os.path.dirname(os.path.abspath(__file__))

# Constants matching checker.py
G_R = np.array([0.1, 0.4, 1.5, 5.0, 20.0])
G_V = np.array([4.1, 3.3, 0.5, -0.1, 3.0])
ROOT_KNOTS = [
    Fraction(0), Fraction(1, 10), Fraction(2, 5), Fraction(1), Fraction(3, 2),
    Fraction(2), Fraction(3), Fraction(4), Fraction(5), Fraction(8), Fraction(12),
    Fraction(20), Fraction(40), Fraction(80), Fraction(160), Fraction(320),
    Fraction(640), None,
]
B1, D1, L1 = 2.0, 37.0 / 25.0, 22.0 / 25.0
B2, D2, L2 = 4.0, 9.0 / 40.0, 19.0 / 100.0
C0 = 6.0 / 5.0
Z_MIN = 4758.0 / 2885.0
Z_MAX = 2.0
G_MAX = Z_MAX / Z_MIN
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def g_fn(r):
    return np.interp(r, G_R, G_V)


def f_fn(r):
    return 2.0 * r + g_fn(r)


def B_fn(s, b, d):
    return np.maximum(s - b, 0.0) ** 2 - np.minimum(s / b, 1.0) / (2.0 * d)


def eval_D_batch(X):
    r = np.linalg.norm(X, axis=2)
    rs = np.sort(r, axis=1)
    fsum = f_fn(r).sum(axis=1)
    rep = np.zeros(X.shape[0])
    for i in range(4):
        for j in range(i + 1, 4):
            d = np.linalg.norm(X[:, i] - X[:, j], axis=1)
            d = np.maximum(d, 1e-12)
            rep += (r[:, i] ** 2 + r[:, j] ** 2 + 2.0) / d
    return fsum - rep - L1 * B_fn(rs[:, 0], B1, D1) - L2 * B_fn(rs[:, 1], B2, D2)


def random_unit(rng, shape):
    v = rng.normal(size=shape)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def a4_1_adversarial_screen():
    rng = np.random.default_rng(20261227)
    batches = []
    u = random_unit(rng, (10000, 4, 3))
    r = rng.uniform(0.01, 25.0, (10000, 4, 1))
    batches.append(u * r)
    u = random_unit(rng, (5000, 4, 3))
    r = np.exp(rng.uniform(math.log(0.001), math.log(1000.0), (5000, 4, 1)))
    batches.append(u * r)
    u = random_unit(rng, (4000, 4, 3))
    r1 = rng.uniform(0.01, 4.0, (4000, 2, 1))
    r2 = rng.uniform(4.0, 30.0, (4000, 2, 1))
    batches.append(u * np.concatenate([r1, r2], axis=1))
    tet = np.array([[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]]) / math.sqrt(3.0)
    rs = np.geomspace(0.1, 50.0, 2000)[:, None, None]
    batches.append(rs * tet[None, :, :])
    u = np.tile(np.array([[0., 1., 0.], [0., -1., 0.], [1., 0., 0.], [-1., 0., 0.]]), (2000, 1, 1))
    base_r = np.array([2.70, 5.43, 7.66, 7.66])[None, :, None]
    jit_r = np.maximum(0.01, base_r + rng.normal(0.0, 0.8, (2000, 4, 1)))
    batches.append(u * jit_r)
    u2 = random_unit(rng, (2000, 4, 3))
    jit_r2 = np.maximum(0.01, base_r + rng.normal(0.0, 0.4, (2000, 4, 1)))
    batches.append(u2 * jit_r2)
    X_all = np.concatenate(batches, axis=0)
    u_c = random_unit(rng, (500, 4, 3))
    r_c = rng.uniform(0.5, 10.0, (500, 4, 1))
    X_c = u_c * r_c
    X_c[:, 1] = X_c[:, 0] + rng.normal(0.0, 1e-4, (500, 3))
    X_all = np.concatenate([X_all, X_c], axis=0)
    vals = eval_D_batch(X_all)
    max_d = float(np.max(vals))
    viols = int(np.sum(vals > C0))
    return viols, X_all.shape[0], max_d


def a4_1b_independent_leaf_replay():
    """Independently replay EVERY leaf of screen_cert.json.gz using pure Python float/math
    with the TRUE SYT Appendix D.1 K @ 1 formula!
    """
    path = os.path.join(HERE, "screen_cert.json.gz")
    with gzip.open(path, "rt") as fh:
        meta = json.load(fh)
    assert meta.get("formula") == "exact_SYT_D1_K_dot_1"

    def f_aff(lo, hi):
        if hi is not None and hi <= 0.1:
            return 2.0, 4.1
        if lo >= 20.0:
            return 2.0, 3.0
        for k in range(len(G_R) - 1):
            a, b = float(G_R[k]), float(G_R[k + 1])
            if a - 1e-15 <= lo and (hi is not None and hi <= b + 1e-15):
                sl = (float(G_V[k + 1]) - float(G_V[k])) / (b - a)
                ic = float(G_V[k]) - sl * a
                return 2.0 + sl, ic
        raise ValueError((lo, hi))

    def B_up(lo, hi, b, d, lam):
        if hi is None:
            return lam / (2.0 * d), 0.0, -lam
        c = 0.5 * (lo + hi)
        if hi <= b + 1e-15:
            val = -c / (2.0 * d * b)
            sl = -1.0 / (2.0 * d * b)
        else:
            val = (c - b) ** 2 - 1.0 / (2.0 * d)
            sl = 2.0 * (c - b)
        return -lam * (val - sl * c), -lam * sl, 0.0

    def intersect_ord(xs, ys):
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

    n_leaves = 0
    viols = 0
    max_ub = -1e300

    def check_leaf(xs, ys, leaf):
        nonlocal n_leaves, viols, max_ub
        n_leaves += 1
        s_mask = leaf["s"]
        modes = leaf["m"]
        v = [p[0] / p[1] for p in leaf["v"]]
        u = [p[0] / p[1] for p in leaf["u"]]
        for i in range(4):
            if v[i] < 0 or u[i] < 0:
                viols += 1
                return
            if ys[i] is None and (v[i] != 0.0 or u[i] != 0.0):
                viols += 1
                return

        xf = [float(q) for q in xs]
        yf = [float(q) if q is not None else None for q in ys]
        const = 0.0
        lin = [0.0] * 4
        quad = [0.0] * 4
        b_shift = [0.0] * 4
        quad_b = [0.0] * 4

        for i in range(4):
            sl, ic = f_aff(xf[i], yf[i])
            lin[i] += sl
            const += ic
        a0, a1, a2 = B_up(xf[0], yf[0], B1, D1, L1)
        const += a0; lin[0] += a1; b_shift[0] = a2; quad_b[0] = B1
        a0, a1, a2 = B_up(xf[1], yf[1], B2, D2, L2)
        const += a0; lin[1] += a1; b_shift[1] = a2; quad_b[1] = B2

        # Exact K @ 1 formula added ONCE over all i
        sv = sum(v)
        su = sum(u)
        for i in range(4):
            if yf[i] is not None:
                quad[i] += 0.5 * (v[i] * sv + u[i] * su)

        for pidx, (i, j) in enumerate(PAIRS):
            both_bdd = (yf[i] is not None) and (yf[j] is not None)
            if both_bdd and (s_mask & (1 << pidx)):
                kij = v[i] * v[j] + u[i] * u[j]
                if kij > 0.0:
                    ci = 0.5 * (xf[i] + yf[i])
                    cj = 0.5 * (xf[j] + yf[j])
                    s = ci * ci + cj * cj + 2.0
                    psi = s ** (2.0 / 3.0)
                    dps = (4.0 / 3.0) * (s ** (-1.0 / 3.0))
                    dpi = dps * ci
                    dpj = dps * cj
                    t0 = psi - dpi * ci - dpj * cj
                    coef = 1.5 * (kij ** (1.0 / 3.0))
                    const -= coef * t0
                    lin[i] -= coef * dpi
                    lin[j] -= coef * dpj
            else:
                if both_bdd:
                    const -= 2.0 / (yf[i] + yf[j])
                if modes[pidx] == 0:
                    lin[i] -= 0.5; lin[j] -= 0.5
                else:
                    lin[j] -= 1.0; lin[i] += 1.0

        unb_val = 0.0
        bdd_idx = []
        for i in range(4):
            if yf[i] is None:
                if b_shift[i] < 0.0:
                    lam = -b_shift[i]
                    r_opt = max(xf[i], quad_b[i] + lin[i] / (2.0 * lam))
                    unb_val += lin[i] * r_opt - lam * (r_opt - quad_b[i]) ** 2
                else:
                    if lin[i] > 1e-12:
                        viols += 1
                        return
                    unb_val += lin[i] * xf[i]
            else:
                bdd_idx.append(i)

        worst = -1e300
        for mask in range(1 << len(bdd_idx)):
            val = const + unb_val
            for bit, i in enumerate(bdd_idx):
                ri = yf[i] if (mask & (1 << bit)) else xf[i]
                val += lin[i] * ri + quad[i] * ri * ri
            if val > worst:
                worst = val
        if worst > max_ub:
            max_ub = worst
        if worst > C0:
            viols += 1

    def walk(xs, ys, node):
        if "cut" in node:
            axis, mn, md = node["cut"]
            m = Fraction(mn, md)
            yL = list(ys); yL[axis] = m
            xR = list(xs); xR[axis] = m
            cL = intersect_ord(xs, yL)
            cR = intersect_ord(xR, ys)
            if cL is not None:
                walk(cL[0], cL[1], node["L"])
            if cR is not None:
                walk(cR[0], cR[1], node["R"])
        else:
            check_leaf(xs, ys, node)

    forest = meta["forest"]
    n_k = len(ROOT_KNOTS) - 1
    for i0 in range(n_k):
        for i1 in range(i0, n_k):
            for i2 in range(i1, n_k):
                for i3 in range(i2, n_k):
                    xs = [ROOT_KNOTS[i0], ROOT_KNOTS[i1], ROOT_KNOTS[i2], ROOT_KNOTS[i3]]
                    ys = [ROOT_KNOTS[i0 + 1], ROOT_KNOTS[i1 + 1], ROOT_KNOTS[i2 + 1], ROOT_KNOTS[i3 + 1]]
                    walk(xs, ys, forest[f"{i0},{i1},{i2},{i3}"])

    return viols, n_leaves, max_ub


def a4_2_independent_fd_spectrum():
    r_max = 35.0
    N = 3500
    h = r_max / (N + 1)
    r = np.linspace(h, r_max - h, N)
    a = 2.0 + r * r
    V = -2.0 / r + (2.0 * r + g_fn(r)) / a - (r * r) / (2.0 * a * a)

    def min_eigs(ell, tau, k=2):
        Vt = V - tau / a + ell * (ell + 1) / (2.0 * r * r)
        diag = 1.0 / (h * h) + Vt
        off = np.full(N - 1, -0.5 / (h * h))
        return eigh_tridiagonal(diag, off, select="i", select_range=(0, k - 1), eigvals_only=True)

    e_s_t0 = min_eigs(0, -1.97, 2)
    e_s_t1 = min_eigs(0, -0.12, 2)
    e_p_t1 = min_eigs(1, -0.12, 1)
    viols = 0
    if e_s_t0[0] <= 0:
        viols += 1
    if e_s_t1[1] <= 0:
        viols += 1
    if e_p_t1[0] <= 0:
        viols += 1
    return viols, float(e_s_t0[0]), float(e_s_t1[0]), float(e_s_t1[1]), float(e_p_t1[0])


def a4_3_continuous_Z_margin_scan():
    from math import factorial
    def I(i, j, k):
        if j % 2 == 1:
            return Fraction(0)
        return Fraction(2 * factorial(i + j + k + 2), (j + 1) * (j + k + 2)) * Fraction(1, 2 ** (i + j + k + 3))
    P = {(0, 0, 0): Fraction(1), (0, 0, 1): Fraction(1, 6), (0, 2, 0): Fraction(1, 24)}
    P2 = {}
    for k1, v1 in P.items():
        for k2, v2 in P.items():
            k = (k1[0] + k2[0], k1[1] + k2[1], k1[2] + k2[2])
            P2[k] = P2.get(k, Fraction(0)) + v1 * v2
    N = 2423.0 / 1152.0
    T = 709.0 / 384.0
    Vee = float(sum(c * (I(i + 2, j, k) - I(i, j + 2, k)) for (i, j, k), c in P2.items()))
    Vne = -20627.0 / 3072.0 - Vee
    alpha = 7.0 / 4.0
    Zs = np.linspace(Z_MIN, Z_MAX, 500)
    margins = [-209.0 / 50.0 - C0 - 2.0 * ((T * alpha * alpha + (Vne + (2.0 / Z) * Vee) * alpha) / N) for Z in Zs]
    min_m = float(np.min(margins))
    max_m = float(np.max(margins))
    return (0 if min_m > 0.0 else 1), min_m, max_m


def a4_4_exterior_gaps_grid():
    D_vals = [0.0, 0.0, 0.5, 433.0 / 250.0, 1837.0 / 500.0, 1581.0 / 250.0]
    def M_j(j, R, b, lam, sig, gamma):
        kap = lam * sig * sig
        C = lam * lam / 2.0 + lam * (sig - 1.0) ** 2 / R
        Aj = 2.0 - kap - gamma * j * R / (R + b)
        best = max(Aj * h - gamma * D_vals[h] for h in range(4 - j + 1))
        return j * 2.0 + (4 - j) * C + best / R
    from math import factorial
    def I(i, j, k):
        if j % 2 == 1:
            return Fraction(0)
        return Fraction(2 * factorial(i + j + k + 2), (j + 1) * (j + k + 2)) * Fraction(1, 2 ** (i + j + k + 3))
    P = {(0, 0, 0): Fraction(1), (0, 0, 1): Fraction(1, 6), (0, 2, 0): Fraction(1, 24)}
    P2 = {}
    for k1, v1 in P.items():
        for k2, v2 in P.items():
            k = (k1[0] + k2[0], k1[1] + k2[1], k1[2] + k2[2])
            P2[k] = P2.get(k, Fraction(0)) + v1 * v2
    N = 2423.0 / 1152.0
    T = 709.0 / 384.0
    Vee = float(sum(c * (I(i + 2, j, k) - I(i, j + 2, k)) for (i, j, k), c in P2.items()))
    Vne = -20627.0 / 3072.0 - Vee
    alpha = 7.0 / 4.0
    loc = math.pi ** 2 / (8.0 * (4.0 - 0.8) ** 2)
    viols = 0
    min_d1, min_d2 = 1e9, 1e9
    for gamma in np.linspace(1.0, G_MAX, 1000):
        u0 = (T * alpha * alpha + (Vne + gamma * Vee) * alpha) / N
        m1 = M_j(0, 2.0, B1, 0.42, 1.81, gamma)
        m2a = M_j(0, 0.8, B2, 0.61, 1.51, gamma)
        m2b = M_j(1, 4.0, B2, 0.227, 1.88, gamma)
        d1 = -u0 - m1
        d2 = -u0 - max(m2a, m2b) - loc
        min_d1 = min(min_d1, d1)
        min_d2 = min(min_d2, d2)
        if d1 < D1 or d2 < D2:
            viols += 1
    return viols, min_d1, min_d2


def a4_5_operator_pauli_lemma43():
    from itertools import combinations
    rng = np.random.default_rng(7)
    viols = 0
    d = 3
    basis = list(combinations(range(6), 4))
    for _ in range(30):
        A = rng.normal(size=(d, d))
        Q, _ = np.linalg.qr(A)
        eigs = np.array([-1.97, -0.10, 0.50])
        h_sp = Q @ np.diag(eigs) @ Q.T
        h = np.kron(h_sp, np.eye(2))
        H4 = np.zeros((len(basis), len(basis)))
        for bi, det in enumerate(basis):
            for p in det:
                for q in range(6):
                    if q == p:
                        H4[bi, bi] += h[p, p]
                    elif q not in det:
                        new_det = tuple(sorted((set(det) - {p}) | {q}))
                        bj = basis.index(new_det)
                        sgn = (-1) ** (det.index(p) + new_det.index(q))
                        H4[bj, bi] += sgn * h[q, p]
        lam_min = float(np.min(np.linalg.eigvalsh(H4)))
        if lam_min < -209.0 / 50.0 - 1e-10:
            viols += 1
    return viols


def main():
    v1, n_cfg, max_d = a4_1_adversarial_screen()
    v1b, n_leaves, max_ub = a4_1b_independent_leaf_replay()
    v2, es0, es1a, es1b, ep1 = a4_2_independent_fd_spectrum()
    v3, min_m, max_m = a4_3_continuous_Z_margin_scan()
    v4, min_d1, min_d2 = a4_4_exterior_gaps_grid()
    v5 = a4_5_operator_pauli_lemma43()

    total_v = v1 + v1b + v2 + v3 + v4 + v5
    assert total_v == 0, f"A4 violations: {(v1, v1b, v2, v3, v4, v5)}"
    print("AUDIT_A4_R48_WORLDE_10X_N3_P1_SEAL_FIX_AND_N4_RESCALE: PASS (violations=0, warnings=0)")
    print(
        f"A4_DETAILS: "
        f"A4-1(n={n_cfg},viols={v1},max_D={max_d:.5f}<={C0}) | "
        f"A4-1b(leaves={n_leaves},viols={v1b},max_leaf_UB={max_ub:.6f}<={C0}) | "
        f"A4-2(viols={v2},s0_t0={es0:+.4f},s1_t1={es1b:+.4f},p0_t1={ep1:+.4f}) | "
        f"A4-3(viols={v3},eps_min={min_m:+.5f},eps_max={max_m:+.5f}) | "
        f"A4-4(viols={v4},min_d1={min_d1:.4f},min_d2={min_d2:.4f}) | "
        f"A4-5(viols={v5},pauli_wedge_30_trials)"
    )


if __name__ == "__main__":
    main()
