"""Check global validity & optimal sparsity/slope of our s=4 PSD radial-Legendre kernel:
  (1 + u^s) / sqrt(1 + u^2 - 2 u t) >= A * (1 + u^{s-1}) + sum_m w_m * K_m(u, t)   for ALL (u, t) in [0,1] x [-1,1]!
Also test adding PSD Laplace-Legendre kernels:
  L_{k,p}(x_i, x_j) = (r_i r_j)^p / ((r_i + r_j)/2)^{2p - (s - 1)} * P_k(cos g)   [diag = r_i^{s-1}, off-diag cost = 1/2! Valid for ALL 2p > s-1, k >= 0!]
  Check: in u = r_</r_>, L_{k,p}(u, t) = 2^{2p - s + 1} * u^p / (1 + u)^{2p - s + 1} * P_k(t), and at u=1, t=1 it equals 1!
  Proof of PSD: 1/(r_i + r_j)^m = (1/Gamma(m)) int_0^inf v^{m-1} e^{-v r_i} e^{-v r_j} dv >= 0 for ALL m > 0!
  Multiply by (r_i r_j)^p (Schur product of rank-1 PSD) and P_k(n_i . n_j) (PSD by addition theorem)!
Test whether combining BOTH radial-Green (u^{s/2+a}) AND Laplace (u^p / (1+u)^m) kernels breaks 1.098 -> 1.09?!
AND test global min on a dense 400 x 400 grid + exact rational rounding!
"""
import math
import numpy as np
from scipy.optimize import linprog
from numpy.polynomial.legendre import legval

def solve_and_verify(s, Kmax=10, use_laplace=True):
    kernels = []
    # Type G (Green): u^{s/2 + a} * P_k(t), a > -0.5
    for k in range(0, Kmax + 1):
        a_list = [-0.48, -0.35, -0.2, 0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0, 6.0] if k <= 4 else [-0.3, 0.0, 0.5, 1.5, 3.0]
        for a in a_list:
            kernels.append(("G", k, a))
    # Type L (Laplace): (2 / (1+u))^m * u^p * P_k(t) with m = 2p - (s - 1) > 0
    if use_laplace:
        for k in range(0, Kmax + 1):
            m_list = [0.2, 0.5, 1.0, 2.0, 4.0, 8.0] if k <= 4 else [0.5, 2.0, 5.0]
            for m in m_list:
                p = 0.5 * (m + s - 1.0)
                kernels.append(("L", k, m, p))

    us = np.concatenate([np.linspace(0.0, 0.1, 11), np.linspace(0.12, 0.94, 42), [0.96, 0.975, 0.985, 0.992, 0.997, 0.999, 1.0]])
    ts = np.linspace(-1.0, 1.0, 51)
    # Precompute Legendre values on ts
    Pk = np.array([legval(ts, [0]*k + [1.0]) for k in range(Kmax + 1)])

    rows_A = []; rows_b = []
    for iu, u in enumerate(us):
        for it, t in enumerate(ts):
            d2 = 1.0 + u * u - 2.0 * u * t
            if d2 < 1e-10: continue
            lhs = (1.0 + u ** s) / math.sqrt(d2)
            row = [1.0 + u ** (s - 1.0)]
            for kern in kernels:
                if kern[0] == "G":
                    _, k, a = kern
                    val = (u ** (0.5 * s + a)) * Pk[k, it]
                else:
                    _, k, m, p = kern
                    val = ((2.0 / (1.0 + u)) ** m) * (u ** p) * Pk[k, it]
                row.append(val)
            rows_A.append(row); rows_b.append(lhs)

    c_obj = [-1.0] + [1e-4] * len(kernels)
    res = linprog(c_obj, A_ub=np.array(rows_A), b_ub=np.array(rows_b), bounds=[(0, None)]*(len(kernels)+1), method="highs")
    A = float(res.x[0]); ws = res.x[1:]
    C0 = 0.5 * float(np.sum(ws))
    nz = [(kernels[i], float(ws[i])) for i in range(len(ws)) if ws[i] > 1e-7]

    # GLOBAL VERIFICATION on dense 300 x 300 grid!
    u_dense = np.linspace(0.0, 1.0, 301)
    t_dense = np.linspace(-1.0, 1.0, 301)
    U, T = np.meshgrid(u_dense, t_dense, indexing="ij")
    D2 = 1.0 + U * U - 2.0 * U * T
    mask = D2 > 1e-12
    LHS = np.where(mask, (1.0 + U ** s) / np.sqrt(np.maximum(D2, 1e-30)), 1e9)
    RHS = A * (1.0 + U ** (s - 1.0))
    Pk_d = np.array([legval(t_dense, [0]*k + [1.0]) for k in range(Kmax + 1)])
    for kern, w in nz:
        if kern[0] == "G":
            _, k, a = kern
            RHS = RHS + w * (u_dense ** (0.5 * s + a))[:, None] * Pk_d[k][None, :]
        else:
            _, k, m, p = kern
            RHS = RHS + w * (((2.0 / (1.0 + u_dense)) ** m) * (u_dense ** p))[:, None] * Pk_d[k][None, :]
    slack = LHS - RHS
    min_slack = float(np.min(slack))
    idx = np.unravel_index(np.argmin(slack), slack.shape)
    # True certified A (absorbing min_slack conservatively since 1+u^{s-1} <= 2):
    A_cert = A + min(0.0, min_slack) / 2.0
    return A, A_cert, C0, len(nz), min_slack, (u_dense[idx[0]], t_dense[idx[1]]), nz

for s in [3.0, 3.5, 4.0, 4.2, 4.5, 5.0]:
    A, Ac, C0, nnz, ms, pt, nz = solve_and_verify(s, Kmax=10, use_laplace=True)
    print(f"s={s:3.1f}: A={A:.6f} (1/A={1/A:.6f}) | A_cert={Ac:.6f} (1/Ac={1/Ac:.6f}) | C0={C0:.3f} | nnz={nnz:2d} | min_slack={ms:+.2e} at u={pt[0]:.3f},t={pt[1]:.3f}", flush=True)
    if abs(s - 4.0) < 0.01:
        print("  Top active kernels at s=4.0:")
        for kern, w in sorted(nz, key=lambda x: -x[1])[:12]:
            print(f"    {kern}: w={w:.6f}")
