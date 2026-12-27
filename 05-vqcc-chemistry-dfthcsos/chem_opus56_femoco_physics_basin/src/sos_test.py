import guard, femoco as f, time, numpy as np
ham = dict(np.load(guard.WORK / "hamiltonian.npz")); M, base, g0 = ham["M"], ham["base"], float(ham["g0"])
N = 76
def sos(apply, base, steps, tol, x=None, restart=True):
    x = f.pack(1.5 * np.eye(N)) if x is None else x.copy()
    last, pb, j = x.copy(), f.pack(base), 0
    for k in range(steps):
        d, q = np.linalg.eigh(f.unpack(x - (pb + apply(x)) / 7.5))
        new = f.pack((q * d.clip(0.0, 2.0)) @ q.T)
        step = new - last
        if restart and (x - new) @ step > 0:
            j = 0
        x = new + j / (j + 3) * step
        j += 1
        last = new
        if k > 20 and np.linalg.norm(step) < tol:
            break
    return last, k + 1
def gap(M, d):
    h = base + f.unpack(M @ d); ev = np.linalg.eigvalsh(h)
    primal = g0 + abs(ev).sum() - ev.sum() + 0.5 * d @ M @ d
    dual = g0 - f.pack(base) @ d - 0.5 * d @ M @ d
    return primal, dual
print("largest eigenvalue of M", np.linalg.eigvalsh(M)[-1])
for restart in (True,):
    for tol in (1e-6, 1e-8, 1e-10):
        t0 = time.time(); d, k = sos(lambda v: M @ v, base, 6000, tol, restart=restart)
        print("restart", restart, "tol", tol, "steps", k, f"{time.time() - t0:.1f}s", "primal, dual", gap(M, d), flush=True)
unit = d / np.linalg.norm(d)
print("|d|^2", d @ d, "stored density gap", gap(M, ham["dens"]))
for tau in (0.00148, 0.0016, 0.0018, 0.0020, 0.0021):
    Mt = M + tau * np.outer(unit, unit)
    dt, k = sos(lambda v: Mt @ v, base, 6000, 1e-8, x=d)
    print("tau", tau, "gap", gap(Mt, dt), "steps", k, flush=True)
