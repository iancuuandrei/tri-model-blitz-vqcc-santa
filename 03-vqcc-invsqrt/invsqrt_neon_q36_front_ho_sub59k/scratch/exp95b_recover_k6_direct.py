"""Fast 45s check of RECOVER c1:
  - Test direct full7 c1 at k=7 (45s cap) and paired6 at k=6 (45s cap)!
  (Skip k=5 UNSAT which hangs >2 min.)
"""
import sys, time
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr")
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/vendor")
import numpy as np
from folded import correction
from minand_struct import solve_cegar, evaluate

h = correction()
d = np.load("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/tmp/root.npz")
P = np.unique(d['p'])
T_old = P >> 7; ht = h[T_old + 2048]
N_reg = 2 * P + ht; L_new = (N_reg >> 1) & 127; T_new = N_reg >> 8
C_val = T_new - T_old
c0 = C_val & 1; c1 = (C_val >> 1) & 1; ln6 = (L_new >> 6) & 1
s_new = (T_new >> 11) & 1
zn = [((T_new >> (10 - k)) & 1) ^ s_new for k in range(5)]

full7 = {}
base6 = {}
for i in range(len(P)):
    x7 = (int(zn[0][i]), int(zn[1][i]), int(zn[2][i]), int(zn[3][i]), int(zn[4][i]), int(ln6[i]), int(c0[i]))
    y = int(c1[i])
    full7[x7] = (y,)
    if x7[5] == 0: base6[x7[:5] + (x7[6],)] = (y,)

joint6 = {}
for x6 in sorted(set(x[:5] + (x[6],) for x in full7)):
    x0 = x6[:5] + (0, x6[5]); x1 = x6[:5] + (1, x6[5])
    if x0 in full7 and x1 in full7:
        joint6[x6] = (full7[x0][0], full7[x0][0] ^ full7[x1][0])

# Test paired6 at k=6 FIRST (60s wall cap via alarm!)
import signal
def handler(signum, frame): raise TimeoutError("timeout")
signal.signal(signal.SIGALRM, handler)

for label, tbl, nin, nout, k in [
    ("base6 alone k=3", base6, 6, 1, 3),
    ("paired6 k=6", joint6, 6, 2, 6),
    ("direct full7 c1 k=7", full7, 7, 1, 7),
]:
    signal.alarm(25)
    t0 = time.time()
    try:
        allow = {i: set(range(min(i, 5))) for i in range(k)}
        prog, nu = solve_cegar(tbl, nin, nout, k, 'cadical195', start=min(40, len(tbl)), add=10, seed=1, allowed=allow)
        signal.alarm(0)
        print(f"[{label}]: {'SAT' if prog else 'UNSAT'} (used={nu}, {time.time()-t0:.2f}s)", flush=True)
        if prog:
            print("  PROG:", prog, flush=True)
    except TimeoutError:
        signal.alarm(0)
        print(f"[{label}]: TIMEOUT (25s)", flush=True)
