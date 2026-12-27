# SPDX-License-Identifier: Apache-2.0
"""Scan all CODE=(0, c8, c9) in 1..255 (even up to 2^18!) to eliminate special_x4 (-2.25 T-eq = -81 pts!!)."""
import numpy as np
from numeric import M, main, reference
from folded import correction
from router import observable
from angles import fit

base = fit()
delta = np.array(base["delta"], dtype=np.int64)
h = correction()

x = np.arange(1, 256, dtype=np.int64)
from norm_root import SMALL_N
k, _, q, dr = M.norm_root(x)
q_in = q.copy(); dr_in = dr.copy(); k_route = k.copy()
_, _, q3, dr3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
for j in range(1, 4):
    m = x == j
    k_route[m] = 8; q_in[m] = q3[j - 1]; dr_in[m] = dr3[j - 1]
s, _ = M.div1(q_in, dr_in)
D_raw = M.div2_dividend(s, np.zeros_like(k_route))
t_ref, tol = reference(x)
# Offset WITHOUT x=4!
off_no4 = np.where(x == 1, 7, np.where(x == 2, 4, np.where(x == 3, 3, 0)))

# Test each c8 in 1..63 on k==8 (x in 1..3, 16..63) and each c9 in 1..63 on k==9 (x in 4..15)!
# Note: we must also check injectivity of (q_in, D_in) across x=1..255 (actually c8!=0, c9!=0, c8!=c9)!
m8 = (k_route == 8)
m9 = (k_route == 9)

def test_class(mask, c_val, label):
    q_c = q_in[mask]
    D_c = D_raw[mask] ^ c_val
    z_c, _ = M.div2(q_c, D_c)
    _, P_c = M.quotient(z_c)
    # Check h1 domain & no overflow!
    idx_h = (P_c >> 7) + 2048
    if np.any(idx_h < 0) or np.any(idx_h >= len(h)):
        return False, -1, 999.0
    u_c = 2 * P_c + h[idx_h]
    if np.any(u_c < -524288) or np.any(u_c >= 524288) or np.any((u_c ^ P_c) < 0):
        return False, -2, 999.0
    y_c, _ = main(q_c, u_c)
    if np.any(y_c < 0) or np.any(y_c >= (1 << 26)):
        return False, -3, 999.0
    w_c = observable(y_c, k_route[mask])
    A_c = (w_c[:, None] >> np.arange(33)) & 1
    e_c = ((w_c.astype(np.uint64) << 28) + (off_no4[mask].astype(np.uint64) << 61) - t_ref[mask]).view(np.int64)
    err = np.abs(e_c + A_c @ delta)
    ratio = float((err / tol[mask]).max())
    min_sl = int((tol[mask] - err).min())
    return (min_sl > 0), min_sl, ratio

ok8 = []
ok9 = []
for c in range(1, 256):
    good, sl, rat = test_class(m8, c, "k8")
    if good: ok8.append((rat, c, sl))
    good9, sl9, rat9 = test_class(m9, c, "k9")
    if good9: ok9.append((rat9, c, sl9))

ok8.sort(); ok9.sort()
print(f"Valid c8 in 1..255: {len(ok8)} (best 10: {[(c, round(rat,4), sl) for rat, c, sl in ok8[:10]]})", flush=True)
print(f"Valid c9 in 1..255: {len(ok9)} (best 10: {[(c, round(rat,4), sl) for rat, c, sl in ok9[:10]]})", flush=True)

# Also check WHY x=4 fails for c9=1..255!
x4_idx = np.flatnonzero(x == 4)[0]
print(f"\nx=4 raw: q={q_in[x4_idx]}, D_raw={D_raw[x4_idx]} (bin={D_raw[x4_idx]&0x3ffff:018b})", flush=True)
for c in [1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024]:
    good9, sl9, rat9 = test_class(m9, c, "k9")
    print(f"  c9={c:4d}: good={good9}, min_sl={sl9}, max_ratio={rat9:.5f}", flush=True)
