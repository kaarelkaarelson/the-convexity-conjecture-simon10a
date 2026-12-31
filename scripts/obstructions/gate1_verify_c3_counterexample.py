import numpy as np
from scipy.optimize import minimize, differential_evolution
from gate1_adversarial_c3 import RadialMonopoleSystem


def verify_params(sys33, v_1d, c, t, label=""):
    v = np.repeat(np.asarray(v_1d, dtype=float)[None, :], 3, axis=0)
    c = np.asarray(c, dtype=float)
    # Reconstruct exact radial grid r[0] < r[1] < r[2] such that c[k] = 1/r[k] - 1/r[k+1], c[-1] = 1/r[-1]
    inv_r = np.cumsum(c[::-1])[::-1]
    r = 1.0 / inv_r
    assert np.all(np.diff(r) > 0) and np.all(r > 0), "Radii not strictly increasing!"

    print(f"\n=== {label} ===")
    print(f"  r = {np.round(r, 6)}")
    print(f"  c = {np.round(c, 6)}")
    print(f"  v = {np.round(v_1d, 6)}")
    print(f"  t = {t:.6f}")

    # Full spectrum check over ALL sectors of N = 4, 5, 6
    EN, _, Es, _ = sys33.energies_and_logZ(v, c, t, beta=None, N_list=[4, 5, 6], return_sectors=True)
    for N in (4, 5, 6):
        secs = sorted([(e, nv) for nv, e in Es.items() if sum(nv) == N])
        print(f"  N={N}: E(N)={EN[N]:+.12f}  lowest 3 sectors: " +
              ", ".join(f"{nv}:{e:+.8f}" for e, nv in secs[:3]))
    D5 = EN[4] + EN[6] - 2.0 * EN[5]
    print(f"  >>> D(5) = E(4) + E(6) - 2*E(5) = {D5:+.12f} <<<")

    # Verify classical limit t=0 satisfies D(5) >= 0 (negative control!)
    EN0, _ = sys33.energies_and_logZ(v, c, 0.0, beta=None, N_list=[4, 5, 6])
    D5_cl = EN0[4] + EN0[6] - 2.0 * EN0[5]
    print(f"  [Control t=0 classical] D_cl(5) = {D5_cl:+.12f} (must be >= 0!)")

    # Finite-beta log-concavity check
    print("  Finite-beta log(Z_4 Z_6 / Z_5^2) (violation if > 0):")
    for beta in (1.0, 5.0, 20.0, 50.0, 100.0, 200.0, 500.0):
        _, lZ = sys33.energies_and_logZ(v, c, t, beta=beta, N_list=[4, 5, 6])
        rat = lZ[4] + lZ[6] - 2.0 * lZ[5]
        flag = "  <-- VIOLATION!" if rat > 0 else ""
        print(f"    beta={beta:6.1f}: log(Z4*Z6/Z5^2) = {rat:+.10f}{flag}")

    # Direct matrix-level independent check using Kronecker/exact formula
    return D5


def main():
    sys33 = RadialMonopoleSystem(3, 3)

    # 1. Exact discovered counterexample
    v0 = [-7.108, -3.919, 9.633]
    c0 = [36.2248, 5.3059, 0.0025]
    t0 = 0.549
    verify_params(sys33, v0, c0, t0, "DISCOVERED C=3, M=3 SYMMETRIC COUNTEREXAMPLE")

    # 2. Polish to maximize -D(5) with clean bounds
    def obj_polish(x):
        v = np.repeat(x[:3][None, :], 3, axis=0)
        c = np.exp(x[3:6])
        t = float(np.exp(x[6]))
        EN, _ = sys33.energies_and_logZ(v, c, t, beta=None, N_list=[4, 5, 6])
        return EN[4] + EN[6] - 2.0 * EN[5]

    # Fix overall energy shift v[2]=0, scale t=1 to find clean dimensionless counterexample!
    def obj_scale1(x):
        v = np.repeat(np.array([x[0], x[1], 0.0])[None, :], 3, axis=0)
        c = np.exp(np.clip(x[2:5], -8.0, 6.0))
        EN, _ = sys33.energies_and_logZ(v, c, 1.0, beta=None, N_list=[4, 5, 6])
        return EN[4] + EN[6] - 2.0 * EN[5]

    bounds = [(-60.0, 20.0), (-60.0, 20.0), (-8.0, 6.0), (-8.0, 6.0), (-8.0, 6.0)]
    res = differential_evolution(obj_scale1, bounds, maxiter=80, popsize=10, seed=42, tol=1e-8, polish=True)
    v_opt = [res.x[0], res.x[1], 0.0]
    c_opt = np.exp(res.x[2:5])
    verify_params(sys33, v_opt, c_opt, 1.0, "POLISHED C=3, M=3 SYMMETRIC COUNTEREXAMPLE (t=1.0)")

    # 3. Clean rational/integer-friendly counterexample
    # Test pure Coulomb-like v(r) = -Z/r with uniform radial grid r = [1, 2, 3] or general r!
    print("\n=== TEST: Does D(5) < 0 persist for PURE COULOMB v_k = -Z/r_k (NO arbitrary v!)? ===")
    def obj_coulomb(x):
        # r1 = 1, r2 = 1 + exp(x[0]), r3 = r2 + exp(x[1]), Z = exp(x[2]), t = exp(x[3])
        r1 = 1.0
        r2 = r1 + np.exp(x[0])
        r3 = r2 + np.exp(x[1])
        Z = np.exp(x[2])
        t = float(np.exp(x[3]))
        r = np.array([r1, r2, r3])
        c = np.array([1.0/r1 - 1.0/r2, 1.0/r2 - 1.0/r3, 1.0/r3])
        v = np.repeat((-Z / r)[None, :], 3, axis=0)
        EN, _ = sys33.energies_and_logZ(v, c, t, beta=None, N_list=[4, 5, 6])
        return EN[4] + EN[6] - 2.0 * EN[5]

    bounds_c = [(-3.0, 3.0), (-3.0, 4.0), (-1.0, 4.0), (-4.0, 4.0)]
    res_c = differential_evolution(obj_coulomb, bounds_c, maxiter=80, popsize=10, seed=123, tol=1e-7, polish=True)
    r1 = 1.0
    r2 = r1 + np.exp(res_c.x[0])
    r3 = r2 + np.exp(res_c.x[1])
    Z_c = np.exp(res_c.x[2])
    t_c = float(np.exp(res_c.x[3]))
    r_c = np.array([r1, r2, r3])
    c_c = np.array([1.0/r1 - 1.0/r2, 1.0/r2 - 1.0/r3, 1.0/r3])
    v_c = -Z_c / r_c
    print(f"  Best Coulomb-only D(5) = {res_c.fun:+.10f} (Z={Z_c:.4f}, t={t_c:.4f}, r={np.round(r_c, 4)})")
    if res_c.fun < -1e-6:
        verify_params(sys33, v_c, c_c, t_c, "PURE COULOMB C=3, M=3 COUNTEREXAMPLE!")

    # 4. Also check PURE COULOMB for ALL N = 1..8 on C=3, M=3
    print("\n=== TEST: Pure Coulomb v_k = -Z/r_k, ALL N = 1..8 (C=3, M=3) ===")
    for N in (1, 2, 3, 4, 5, 6, 7, 8):
        def obj_cN(x):
            r1 = 1.0
            r2 = r1 + np.exp(x[0])
            r3 = r2 + np.exp(x[1])
            Z = np.exp(x[2])
            t = float(np.exp(x[3]))
            r = np.array([r1, r2, r3])
            c = np.array([1.0/r1 - 1.0/r2, 1.0/r2 - 1.0/r3, 1.0/r3])
            v = np.repeat((-Z / r)[None, :], 3, axis=0)
            EN, _ = sys33.energies_and_logZ(v, c, t, beta=None, N_list=[N-1, N, N+1])
            return EN[N-1] + EN[N+1] - 2.0 * EN[N]
        res_n = differential_evolution(obj_cN, bounds_c, maxiter=45, popsize=8, seed=10 + N, tol=1e-6, polish=False)
        flag = " *** VIOLATION! ***" if res_n.fun < -1e-6 else ""
        print(f"  N={N}: min Coulomb D({N}) = {res_n.fun:+.10f}{flag}")

if __name__ == "__main__":
    main()
