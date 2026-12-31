import itertools
import numpy as np
from scipy.optimize import differential_evolution
from gate1_adversarial_c3 import RadialMonopoleSystem


def independent_build_H(r, v_1d, n_vec, t_hop):
    """Completely independent 2-body radial-monopole Hamiltonian builder using 1/max(r_i, r_j) directly!"""
    M = len(r)
    C = 3
    # Each channel state is a sorted tuple of occupied site indices of length n_vec[a]
    ch_states = [list(itertools.combinations(range(M), n_vec[a])) for a in range(C)]
    ch_idx = [{s: i for i, s in enumerate(st)} for st in ch_states]
    all_states = list(itertools.product(*ch_states))
    dim = len(all_states)
    H = np.zeros((dim, dim), dtype=float)
    state_to_row = {st: i for i, st in enumerate(all_states)}

    for row, st in enumerate(all_states):
        # Collect ALL particles (site indices) across all 3 channels
        radii = []
        diag = 0.0
        for a in range(C):
            for s in st[a]:
                radii.append(r[s])
                diag += v_1d[s] + 2.0 * t_hop
        # Direct pairwise sum of 1/max(r_i, r_j)
        np_tot = len(radii)
        for i in range(np_tot):
            for j in range(i + 1, np_tot):
                diag += 1.0 / max(radii[i], radii[j])
        H[row, row] = diag
        # Hopping: move any single particle in any single channel by +-1 to an unoccupied site in that channel
        for a in range(C):
            occ = set(st[a])
            for s in st[a]:
                for ds in (-1, 1):
                    s2 = s + ds
                    if 0 <= s2 < M and s2 not in occ:
                        new_sa = tuple(sorted((occ - {s}) | {s2}))
                        new_st = list(st)
                        new_st[a] = new_sa
                        col = state_to_row[tuple(new_st)]
                        H[row, col] = -t_hop
    return H


def main():
    # 1. INDEPENDENT verification of the C=3, M=3 symmetric counterexample!
    c_opt = np.array([385.126283, 17.680497, 0.000335462628])
    v_opt = np.array([-56.175126, -50.906758, 0.0])
    t_opt = 1.0
    inv_r = np.cumsum(c_opt[::-1])[::-1]
    r_opt = 1.0 / inv_r
    print("=== Independent Direct 1/max(r_i, r_j) Verification ===")
    print("r =", r_opt)
    print("v =", v_opt)
    print("t =", t_opt)
    EN = {}
    for N in (4, 5, 6):
        best = np.inf
        best_sec = None
        for n1 in range(4):
            for n2 in range(4):
                n3 = N - n1 - n2
                if 0 <= n3 <= 3:
                    H = independent_build_H(r_opt, v_opt, (n1, n2, n3), t_opt)
                    assert np.allclose(H, H.T, atol=1e-14)
                    e0 = float(np.linalg.eigvalsh(H)[0])
                    if e0 < best:
                        best = e0
                        best_sec = (n1, n2, n3)
        EN[N] = best
        print(f"  N={N}: E({N}) = {best:+.12f}  (attained at {best_sec})")
    D5 = EN[4] + EN[6] - 2.0 * EN[5]
    print(f"  INDEPENDENT D(5) = {D5:+.12f}  (PASSES? {D5 < -0.04})")

    # 2. Pure Coulomb v(r) = -Z/r with WIDE parameter range on C=3, M=3!
    print("\n=== WIDE Pure Coulomb Search: v_k = -Z / r_k, ALL N = 1..8 (C=3, M=3) ===")
    sys33 = RadialMonopoleSystem(3, 3)
    bounds_wide = [(-4.0, 6.0), (-4.0, 8.0), (-2.0, 7.0), (-6.0, 6.0)]
    for N in (1, 2, 3, 4, 5, 6, 7, 8):
        def obj_c(x):
            r1 = 1.0
            r2 = r1 + np.exp(x[0])
            r3 = r2 + np.exp(x[1])
            Z = np.exp(x[2])
            t = float(np.exp(x[3]))
            r = np.array([r1, r2, r3])
            c = np.array([1.0/r1 - 1.0/r2, 1.0/r2 - 1.0/r3, 1.0/r3])
            v = np.repeat((-Z / r)[None, :], 3, axis=0)
            EN_, _ = sys33.energies_and_logZ(v, c, t, beta=None, N_list=[N-1, N, N+1])
            return EN_[N-1] + EN_[N+1] - 2.0 * EN_[N]
        res = differential_evolution(obj_c, bounds_wide, maxiter=60, popsize=10, seed=100 + N, tol=1e-7, polish=True)
        r1 = 1.0
        r2 = r1 + np.exp(res.x[0])
        r3 = r2 + np.exp(res.x[1])
        Z = np.exp(res.x[2])
        t = float(np.exp(res.x[3]))
        flag = " *** VIOLATION! ***" if res.fun < -1e-6 else ""
        print(f"  N={N}: min Coulomb D({N}) = {res.fun:+.10f} (Z={Z:.3g}, t={t:.3g}, r=[1, {r2:.3g}, {r3:.3g}]){flag}")

    # 3. Also test pure Coulomb with NON-UNIFORM discrete Laplacian weights (true 1D FEM on r_1 < r_2 < r_3)!
    print("\n=== Test: Pure Coulomb with TRUE continuum-like 3-channel C=3, M=3 (uniform grid r=[d, 2d, 3d], t=1/(2d^2)) ===")
    def obj_unif(x):
        d = np.exp(x[0])
        Z = np.exp(x[1])
        r = np.array([d, 2*d, 3*d])
        c = np.array([1.0/r[0] - 1.0/r[1], 1.0/r[1] - 1.0/r[2], 1.0/r[2]])
        v = np.repeat((-Z / r)[None, :], 3, axis=0)
        t = 0.5 / (d * d)
        EN_, _ = sys33.energies_and_logZ(v, c, t, beta=None, N_list=[4, 5, 6])
        return EN_[4] + EN_[6] - 2.0 * EN_[5]
    res_u = differential_evolution(obj_unif, [(-4.0, 6.0), (-2.0, 6.0)], maxiter=40, popsize=10, seed=5, tol=1e-7)
    print(f"  Uniform-grid pure Coulomb D(5): min = {res_u.fun:+.10f} (d={np.exp(res_u.x[0]):.4g}, Z={np.exp(res_u.x[1]):.4g})")


if __name__ == "__main__":
    main()
