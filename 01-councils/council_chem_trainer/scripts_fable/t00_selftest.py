"""t00 -- self-test of the lab: norm of M_24, finite-difference checks of gradient / GN-HVP / chart Jacobian,
exactness of the kernel-space weight solve, timing of one evaluation."""
import time

import tlab as T
import numpy as np

m = T.load_m(24)
print("||M_24|| =", np.linalg.norm(m), " (expect 6.631208627599)")
md = T.Model(m, T.subset2(6, 40), 15)
print("N", md.N, "n", md.n, "npair", md.npair, "params U/W", md.nu, md.nw)
U, W = md.random_init(3)
W *= 3.0
P = T.ProbU(md)
x = P.join(U, W)
f, g, cache = P.fg(x)
rng = np.random.default_rng(0)
v = rng.normal(size=x.size)
vU, vW = P.split(v)
vU -= U * np.sum(vU * U, axis=1, keepdims=True)
v = P.join(vU, vW)
for h in (1e-5, 1e-6):
    fp = P.fg(P.retract(x, h * v))[0]
    fm = P.fg(P.retract(x, -h * v))[0]
    print(f"grad FD h={h:g}: analytic {g @ v:.8e}  numeric {(fp - fm) / (2 * h):.8e}")

# GN check: J v via finite difference of Mhat, compare 2 <Jv, Jv'> with v'^T H v
def mhat(xx):
    Uq, Wq = P.split(xx)
    _, _, Y = md.core(Uq, Wq)
    return Y.T @ Y
h = 1e-6
Jv = (mhat(P.retract(x, h * v)) - mhat(P.retract(x, -h * v))) / (2 * h)
v2 = rng.normal(size=x.size)
v2U, v2W = P.split(v2)
v2U -= U * np.sum(v2U * U, axis=1, keepdims=True)
v2 = P.join(v2U, v2W)
Jv2 = (mhat(P.retract(x, h * v2)) - mhat(P.retract(x, -h * v2))) / (2 * h)
print(f"GN-HVP: v2.H.v analytic {v2 @ P.hv(x, cache, v):.8e}  numeric 2<Jv2,Jv> {2 * np.sum(Jv * Jv2):.8e}")

# chart
E = T.balanced_tree(md.n)
ch = T.Chart(E, 7)
th = ch.encode(U)
U2, J, amp = ch.jac(th)
print("chart round trip max err", np.abs(U2 - U).max())
d = rng.normal(size=th.shape)
Un = (ch.decode(th + 1e-6 * d)[0] - ch.decode(th - 1e-6 * d)[0]) / 2e-6
print("chart Jacobian FD err", np.abs(Un - np.einsum("dnk,dk->dn", J, d)).max())
G = np.einsum("dnk,dnl->dkl", J, J)
off = G - np.einsum("dk,kl->dkl", amp ** 2, np.eye(md.n - 1))
print("chart metric: max |J^T J - diag(a^2)| =", np.abs(off).max())
PT = T.ProbTheta(md, ch)
xt = PT.join(th, W)
ft, gt, ct = PT.fg(xt)
vt = rng.normal(size=xt.size)
fp = PT.fg(xt + 1e-6 * vt)[0]
fm = PT.fg(xt - 1e-6 * vt)[0]
print(f"theta grad FD: analytic {gt @ vt:.8e} numeric {(fp - fm) / 2e-6:.8e}   f match {abs(ft - f):.2e}")

# exact weight solve vs L-BFGS on W
t0 = time.time()
Ws, fs, sw = md.w_solve(U, W)
print(f"w_solve: f {f:.6f} -> {fs:.6f} in {sw} sweeps, {time.time() - t0:.2f}s; check f(U,Ws) = {md.f(U, Ws):.6f}")
t0 = time.time()
for _ in range(200):
    P.fg(x)
t1 = time.time()
for _ in range(200):
    P.hv(x, cache, v)
print(f"timing: fg {(t1 - t0) / 200 * 1e3:.2f} ms, hv {(time.time() - t1) / 200 * 1e3:.2f} ms")
