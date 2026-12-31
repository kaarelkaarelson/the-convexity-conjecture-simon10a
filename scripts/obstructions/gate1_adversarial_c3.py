import itertools
import math
import time
import numpy as np
from scipy.optimize import minimize, differential_evolution
from scipy.special import logsumexp


def sector_basis(M, n):
    basis = []
    for S in itertools.combinations(range(M), n):
        h = [0] * (M + 1)
        idx = 0
        count = 0
        for k in range(1, M + 1):
            if idx < n and S[idx] == k - 1:
                count += 1
                idx += 1
            h[k] = count
        basis.append((S, tuple(h)))
    return basis


class RadialMonopoleSystem:
    """Fast precomputed structure for C channels on M sites."""
    def __init__(self, C, M):
        self.C = C
        self.M = M
        self.bases_1ch = [sector_basis(M, n) for n in range(M + 1)]
        # Precompute hopping adjacency per n
        self.hop_1ch = []
        for n in range(M + 1):
            b = self.bases_1ch[n]
            h_to_idx = {h: i for i, (_, h) in enumerate(b)}
            edges = []
            for i, (S, h) in enumerate(b):
                for k in range(1, M):
                    hk = h[k] + 1
                    if hk <= h[k + 1] and hk - h[k - 1] <= 1:
                        h2 = list(h)
                        h2[k] = hk
                        j = h_to_idx.get(tuple(h2))
                        if j is not None:
                            edges.append((i, j))
            self.hop_1ch.append(edges)

        # Precompute sector structures for each n_vec
        self.sectors = {}
        for n_vec in itertools.product(range(M + 1), repeat=C):
            dims = [len(self.bases_1ch[n]) for n in n_vec]
            tot = math.prod(dims)
            strides = [1] * C
            for a in range(C - 2, -1, -1):
                strides[a] = strides[a + 1] * dims[a + 1]
            # occupancy matrix occ[a, state_idx, site] and height binom matrix H2[state_idx, k-1]
            occ = np.zeros((tot, C, M), dtype=float)
            H2 = np.zeros((tot, M), dtype=float)
            rows = []
            cols = []
            for idx_tuple in itertools.product(*[range(d) for d in dims]):
                row = 0
                for a in range(C):
                    row += idx_tuple[a] * strides[a]
                for a in range(C):
                    S = self.bases_1ch[n_vec[a]][idx_tuple[a]][0]
                    for s in S:
                        occ[row, a, s] = 1.0
                for k in range(1, M + 1):
                    Hk = sum(self.bases_1ch[n_vec[a]][idx_tuple[a]][1][k] for a in range(C))
                    if Hk >= 2:
                        H2[row, k - 1] = 0.5 * Hk * (Hk - 1)
                for a in range(C):
                    ia = idx_tuple[a]
                    for (u, v) in self.hop_1ch[n_vec[a]]:
                        if u == ia:
                            col = row + (v - ia) * strides[a]
                            rows.append(row)
                            cols.append(col)
                        elif v == ia:
                            col = row + (u - ia) * strides[a]
                            rows.append(row)
                            cols.append(col)
            self.sectors[n_vec] = (
                tot,
                occ,
                H2,
                np.array(rows, dtype=np.int32),
                np.array(cols, dtype=np.int32),
                float(sum(n_vec)),
            )

        self.by_N = {}
        for n_vec in self.sectors:
            N = sum(n_vec)
            self.by_N.setdefault(N, []).append(n_vec)

    def energies_and_logZ(self, v, c, t_hop, beta=None, N_list=None, return_sectors=False):
        """
        v: shape (C, M)
        c: shape (M,) positive
        t_hop: scalar >= 0
        """
        if N_list is None:
            N_list = sorted(self.by_N.keys())
        E_N = {}
        logZ_N = {}
        E_sec = {}
        logZ_sec = {}
        for N in N_list:
            min_e = np.inf
            lzs = []
            for n_vec in self.by_N[N]:
                tot, occ, H2, rows, cols, n_sum = self.sectors[n_vec]
                diag = (occ * v[None, :, :]).sum(axis=(1, 2)) + H2 @ c + 2.0 * t_hop * n_sum
                if tot == 1 or t_hop == 0.0:
                    evals = diag
                else:
                    H = np.diag(diag)
                    H[rows, cols] = -t_hop
                    evals = np.linalg.eigvalsh(H)
                e0 = float(evals.min())
                if e0 < min_e:
                    min_e = e0
                if return_sectors:
                    E_sec[n_vec] = e0
                if beta is not None:
                    lz = float(logsumexp(-beta * evals))
                    lzs.append(lz)
                    if return_sectors:
                        logZ_sec[n_vec] = lz
            E_N[N] = min_e
            if beta is not None:
                logZ_N[N] = float(logsumexp(lzs))
        if return_sectors:
            return E_N, logZ_N, E_sec, logZ_sec
        return E_N, logZ_N


def random_search(sys_obj, n_trials=2000, symmetric=False, beta=2.0, seed=0):
    rng = np.random.default_rng(seed)
    C, M = sys_obj.C, sys_obj.M
    max_N = C * M
    worst_D = np.inf
    worst_D_cfg = None
    worst_lc = -np.inf  # log(Z_{N-1} Z_{N+1} / Z_N^2), violation if > 0
    worst_lc_cfg = None
    worst_1ch = np.inf
    worst_1ch_cfg = None
    worst_smod = np.inf
    worst_smod_cfg = None

    for tr in range(n_trials):
        mode = tr % 5
        if mode == 0:
            v = rng.normal(0, 3.0, (C, M))
            c = np.exp(rng.uniform(-2.0, 2.5, M))
            t = float(np.exp(rng.uniform(-3.0, 1.5)))
        elif mode == 1:
            # Extreme potentials
            v = rng.normal(0, 15.0, (C, M))
            c = np.exp(rng.uniform(-4.0, 4.0, M))
            t = float(np.exp(rng.uniform(-4.0, 2.0)))
        elif mode == 2:
            # Coulomb-like 1/r decaying weights
            r = np.sort(np.exp(rng.uniform(-1.5, 2.0, M)))
            c = np.zeros(M)
            c[:-1] = 1.0 / r[:-1] - 1.0 / r[1:]
            c[-1] = 1.0 / r[-1]
            c *= np.exp(rng.uniform(-1.0, 2.0))
            Z = np.exp(rng.uniform(0.0, 2.5))
            v = -Z / r[None, :] + rng.normal(0, 1.0, (C, M))
            t = float(np.exp(rng.uniform(-2.0, 2.0)))
        elif mode == 3:
            # Strong single-site repulsion c[0] >> others, near-degenerate wells
            v = rng.uniform(-5.0, 5.0, (C, M))
            c = np.full(M, 0.01)
            c[0] = float(np.exp(rng.uniform(1.0, 4.5)))
            t = float(np.exp(rng.uniform(-2.0, 1.5)))
        else:
            # Very small hopping (near classical) or large hopping
            v = rng.normal(0, 6.0, (C, M))
            c = np.exp(rng.uniform(-2.0, 3.0, M))
            t = float(np.exp(rng.uniform(-5.0, 0.0)) if tr % 2 == 0 else np.exp(rng.uniform(0.0, 3.0)))

        if symmetric:
            v = np.repeat(v[0:1, :], C, axis=0)

        E_N, logZ_N, E_sec, logZ_sec = sys_obj.energies_and_logZ(
            v, c, t, beta=beta, return_sectors=True
        )
        for N in range(1, max_N):
            D = E_N[N - 1] + E_N[N + 1] - 2.0 * E_N[N]
            if D < worst_D:
                worst_D = D
                worst_D_cfg = (N, v.copy(), c.copy(), t, D)
            lc = logZ_N[N - 1] + logZ_N[N + 1] - 2.0 * logZ_N[N]
            if lc > worst_lc:
                worst_lc = lc
                worst_lc_cfg = (N, v.copy(), c.copy(), t, lc)

        # Single-channel convexity & pair supermodularity (when C=3)
        if tr < 500:
            for n_vec, e0 in E_sec.items():
                for a in range(C):
                    if 0 < n_vec[a] < M:
                        nm = list(n_vec); nm[a] -= 1
                        np_ = list(n_vec); np_[a] += 1
                        d1 = E_sec[tuple(nm)] + E_sec[tuple(np_)] - 2.0 * e0
                        if d1 < worst_1ch:
                            worst_1ch = d1
                            worst_1ch_cfg = (n_vec, a, v.copy(), c.copy(), t, d1)
                for a in range(C):
                    for b in range(a + 1, C):
                        if n_vec[a] < M and n_vec[b] < M:
                            na = list(n_vec); na[a] += 1
                            nb = list(n_vec); nb[b] += 1
                            nab = list(n_vec); nab[a] += 1; nab[b] += 1
                            sm = e0 + E_sec[tuple(nab)] - E_sec[tuple(na)] - E_sec[tuple(nb)]
                            if sm < worst_smod:
                                worst_smod = sm
                                worst_smod_cfg = (n_vec, (a, b), v.copy(), c.copy(), t, sm)

    return {
        "worst_D": worst_D,
        "worst_D_cfg": worst_D_cfg,
        "worst_lc": worst_lc,
        "worst_lc_cfg": worst_lc_cfg,
        "worst_1ch": worst_1ch,
        "worst_1ch_cfg": worst_1ch_cfg,
        "worst_smod": worst_smod,
        "worst_smod_cfg": worst_smod_cfg,
    }


def optimize_adversarial(sys_obj, target_N, mode="lc", symmetric=False, beta=2.0, maxiter=150, seed=0):
    C, M = sys_obj.C, sys_obj.M
    nv = M if symmetric else C * M

    def unpack(x):
        if symmetric:
            v = np.repeat(x[:M][None, :], C, axis=0)
        else:
            v = x[:nv].reshape(C, M)
        c = np.exp(np.clip(x[nv:nv + M], -6.0, 5.0))
        t = float(np.exp(np.clip(x[nv + M], -6.0, 4.0)))
        return v, c, t

    def obj(x):
        v, c, t = unpack(x)
        E_N, logZ_N = sys_obj.energies_and_logZ(
            v, c, t, beta=beta, N_list=[target_N - 1, target_N, target_N + 1]
        )
        if mode == "D":
            return E_N[target_N - 1] + E_N[target_N + 1] - 2.0 * E_N[target_N]
        else:
            # Minimize -(logZ_{N-1} + logZ_{N+1} - 2 logZ_N)
            return -(logZ_N[target_N - 1] + logZ_N[target_N + 1] - 2.0 * logZ_N[target_N])

    bounds = [(-15.0, 15.0)] * nv + [(-6.0, 5.0)] * M + [(-6.0, 4.0)]
    res = differential_evolution(obj, bounds, maxiter=maxiter, popsize=10, seed=seed, tol=1e-7, polish=True)
    v, c, t = unpack(res.x)
    val = res.fun if mode == "D" else -res.fun
    return val, v, c, t


def main():
    t0 = time.time()
    for M in (2, 3):
        print(f"\n================ C=3, M={M} ================")
        sys_obj = RadialMonopoleSystem(3, M)
        for sym in (False, True):
            label = "SYMMETRIC v1=v2=v3" if sym else "ASYMMETRIC v1,v2,v3"
            print(f"\n--- {label} (random 2000 trials, beta=2.0) ---")
            res = random_search(sys_obj, n_trials=2000, symmetric=sym, beta=2.0, seed=42 + M * 10 + int(sym))
            print(f"  worst D(N)     = {res['worst_D']:+.6e}  at N={res['worst_D_cfg'][0]}, t={res['worst_D_cfg'][3]:.4g}")
            print(f"  worst logZ_rat = {res['worst_lc']:+.6e}  at N={res['worst_lc_cfg'][0]}, t={res['worst_lc_cfg'][3]:.4g}")
            print(f"  worst 1ch conv = {res['worst_1ch']:+.6e}  at n={res['worst_1ch_cfg'][0]}, ch={res['worst_1ch_cfg'][1]}, t={res['worst_1ch_cfg'][4]:.4g}")
            print(f"  worst supermod = {res['worst_smod']:+.6e}  at n={res['worst_smod_cfg'][0]}, pair={res['worst_smod_cfg'][1]}, t={res['worst_smod_cfg'][4]:.4g}")

            if res["worst_lc"] > 1e-10:
                N, v, c, t, lc = res["worst_lc_cfg"]
                print("  >>> VIOLATION FOUND in logZ_rat! <<<")
                print("  v =", np.round(v, 4))
                print("  c =", np.round(c, 4))
                print("  t =", t)
            if res["worst_D"] < -1e-10:
                N, v, c, t, D = res["worst_D_cfg"]
                print("  >>> VIOLATION FOUND in D(N)! <<<")
                print("  v =", np.round(v, 4))
                print("  c =", np.round(c, 4))
                print("  t =", t)
            if res["worst_1ch"] < -1e-10:
                n_vec, ch, v, c, t, d1 = res["worst_1ch_cfg"]
                print(f"  >>> VIOLATION FOUND in 1ch conv! n={n_vec}, ch={ch}, d1={d1:+.6e}")
            if res["worst_smod"] < -1e-10:
                n_vec, pair, v, c, t, sm = res["worst_smod_cfg"]
                print(f"  >>> VIOLATION FOUND in supermod! n={n_vec}, pair={pair}, sm={sm:+.6e}")

        # Differential evolution on C=3, M=2 (fast) and M=3 selected N
        if M == 2:
            print("\n--- Differential Evolution Adversarial Search (C=3, M=2, ASYM) ---")
            for beta in (0.5, 2.0, 10.0):
                for N in (1, 2, 3, 4, 5):
                    val, v, c, t = optimize_adversarial(sys_obj, N, mode="lc", symmetric=False, beta=beta, maxiter=80, seed=100 + N + int(beta * 10))
                    flag = " *** VIOLATION ***" if val > 1e-9 else ""
                    print(f"  beta={beta:4.1f}, N={N}: max logZ_rat = {val:+.6e} (t={t:.3g}){flag}")
                    if val > 1e-6:
                        print("    v =", np.round(v, 4), "c =", np.round(c, 4))
            print("\n--- Differential Evolution Adversarial Search (C=3, M=2, ASYM, D(N)) ---")
            for N in (1, 2, 3, 4, 5):
                val, v, c, t = optimize_adversarial(sys_obj, N, mode="D", symmetric=False, maxiter=80, seed=200 + N)
                flag = " *** VIOLATION ***" if val < -1e-9 else ""
                print(f"  N={N}: min D(N) = {val:+.6e} (t={t:.3g}){flag}")
                if val < -1e-6:
                    print("    v =", np.round(v, 4), "c =", np.round(c, 4))

    print(f"\nDone in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
