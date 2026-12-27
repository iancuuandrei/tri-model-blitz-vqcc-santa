"""save_ho_v2_nets.py — Verify 0/447,323 errors for 5-word 10-bit F_11(H8') comparator AND save r_f11 (2 ANDs!) into ho_c18_nets.json!"""
from __future__ import annotations
import json, os, sys, numpy as np
sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
from verify_ho_c18_h4_3m import CUBE_H4, eval_2zone_ho_h4
from synth_bool import _synth_shannon_esop

base = os.path.dirname(os.path.abspath(__file__))
uP = np.load(os.path.join(base, "_cache_uP_c18.npy"))
raw_N, _, D_za, D_zb, _ = eval_2zone_ho_h4(uP, off=0, za_shift=2)
D_za_s, D_zb_s = D_za + 14, D_zb - 14
lo6, eh6 = (2 * uP) & 63, ((2 * uP) >> 6) & 63
c6 = ((lo6 + D_za_s) >> 6).astype(np.int64)
co0 = ((eh6 + c6) >> 6).astype(np.int64)
Lmid = (((2 * uP) & 4095) + D_za_s) & 4095
c12 = (co0 + ((Lmid + 4096 + D_zb_s) >> 12) - 1).astype(np.int64)
Nu = raw_N & ((1 << 20) - 1)
Lout = Nu & 4095
H8p = (Nu >> 12) & 255

Flo, Fhi = np.zeros(256, np.int64), np.full(256, 4096, np.int64)
present = np.zeros(256, dtype=bool)
for hh in range(256):
    m = H8p == hh
    if not np.any(m):
        continue
    present[hh] = True
    Flo[hh] = int(Lout[m & (c12 == 1)].max()) + 1 if np.any(m & (c12 == 1)) else 0
    Fhi[hh] = int(Lout[m & (c12 == 0)].min()) if np.any(m & (c12 == 0)) else 4096
tlo, thi = (Flo + 1) // 2, Fhi // 2

h = np.arange(256, dtype=np.int64)
z = {1: (h >> 7) & 1}
for j in range(2, 9):
    z[j] = 1 - ((h >> (8 - j)) & 1)
p = lambda i, j: 1 - (z[i] ^ z[j])
s = z[1]
M1 = np.where(s == 1, (~h) & 127, h & 127)
ch4 = CUBE_H4[(M1 >> 3) & 15]
c1s = ((ch4 >> 1) & 1) ^ s
c2s = ((ch4 >> 2) & 1) ^ s

zb_sh = (
    c1s + 2 * c2s + 4 * (1 - s)
    + (p(4, 8) + p(5, 7))
    + 2 * (p(3, 8) + p(4, 7) + p(5, 6))
    + 4 * (p(2, 8) + p(3, 7) + p(4, 6))
    + 8 * (p(1, 8) + p(2, 7) + p(3, 6) + p(4, 5))
    + 16 * (p(1, 7) + p(2, 6) + p(3, 5))
    + 32 * (p(1, 6) + p(2, 5) + p(3, 4))
    + 64 * (p(1, 5) + p(2, 4))
    + 128 * (p(1, 4) + p(2, 3))
    + 256 * p(1, 3)
    + 512 * p(1, 2)
)
z6_sh = z[4] + 2 * z[3] + 4 * z[2] + 8 * z[1]
maj = ((p(5, 8) + p(6, 7) + z[5]) >= 2).astype(np.int64)
c0 = -344
base_v = zb_sh + z6_sh + maj + c0
rl, rh = tlo - base_v, thi - base_v
assert np.all((0 <= rh[present]) & (rl[present] <= 1)), "Not 1-bit!"
m1 = (rl == 1) & present
m0 = (rh == 0) & present
care = m1 | m0
Xh = ((h[care, None] >> np.arange(8)[None, :]) & 1).astype(np.uint8)
net_r = _synth_shannon_esop(Xh, m1[care].astype(np.uint8))
Xall = ((h[:, None] >> np.arange(8)[None, :]) & 1).astype(np.uint8)
r_vals = net_r.eval(Xall).astype(np.int64)
F11 = base_v + r_vals
print(f"F11 on present H8': min={F11[present].min()}, max={F11[present].max()}, r_f11={len(net_r.nodes)} ANDs!")
# Verify EXACT 5-word unsigned addition of (1024 - 344 = 680) + zb_sh + z6_sh + maj + r_vals into 10-bit N[1..10]!
# Wait: remember subtracting F11 from 10-bit U = N[1..10]:
#   Since F11 = (zb_sh + z6_sh + maj + r_vals + 680) - 1024 in [0, 1020]:
#   Let S_pos = zb_sh + z6_sh + maj + r_vals + 680 = F11 + 1024 in [1024, 2044]!
#   Look at U - S_pos:
#     If U < F11: U - F11 in [-1020, -1]  => U - S_pos = (U - F11) - 1024 in [-2044, -1025] -> total_borrows = 2 (EVEN -> XOR = 0!!)!
#     If U >= F11: U - F11 in [0, 1023]   => U - S_pos = (U - F11) - 1024 in [-1024, -1]    -> total_borrows = 1 (ODD  -> XOR = 1!!)!
#   WHOA!! CHECK THAT PARITY THEOREM!!
#   Because S_pos = F11 + 1024 is STRICTLY in [1024, 2044]:
#     total_borrows(U - S_pos) == 2 if U < F11 else 1!!
#     =>  1 ^ (total_borrows & 1)  ==  [U < F11]  EXACTLY FOR EVERY SINGLE U IN [0, 1023] AND EVERY H8'!!
#   EVEN BETTER: ADDING (1024 - F11) = 2048 - S_pos? No, SUBTRACTING the 5 positive words summing to S_pos
#   with `borrow_target = q23` (initialized to |1> via X(q23)!) leaves `q23 == [U < F11]` DIRECTLY WITH ZERO EXTRA LOGIC!!
# Let's pack S_pos = 680 + zb_sh + z6_sh + maj + r_vals into 5 positive words W1..W5 (each < 1024)!
# 680 = 0b1010101000 = 512 + 128 + 32 + 8!
W1 = p(4,8) + 2*p(3,8) + 4*(1-s) + 8*p(1,8) + 16*p(1,7) + 32*p(1,6) + 64*p(1,5) + 128*p(1,4) + 256*p(1,3) + 512*p(1,2) + maj
W2 = p(5,7) + 2*p(4,7) + 4*p(2,8) + 8*p(2,7) + 16*p(2,6) + 32*p(2,5) + 64*p(2,4) + 128*p(2,3) + 512 + c1s
W3 = z[4]   + 2*p(5,6) + 4*p(3,7) + 8*p(3,6) + 16*p(3,5) + 32*p(3,4) + 128 + 2*c2s
W4 = r_vals + 2*z[3]   + 4*p(4,6) + 8*p(4,5) + 32
W5 = 0      + 0        + 4*z[2]   + 8*z[1]   + 8  # WAIT: bit 3 has z[1] + 8 -> pack 8 into W4? No, W4[3] has p(4,5); put 8 at bit 3 of W5 (no, z[1] is at bit 3)! Put 8 in W3? W3[3]=p(3,6). Put 8 in W5 as cin? No, 8 = 1<<3! Put z[1] at bit 3 of W5 and 8 (= 1<<3) -> W5 = 4*z[2] + 8*z[1] + 8 = 4*z[2] + 8*(z[1]+1) = 4*z[2] + 8*(~z[1]) + 16*z[1]?
# Check!! 8*z[1] + 8 = 8*(1 - z[1]) + 16*z[1]!! (z[1]=0 -> 8; z[1]=1 -> 16! EXACT!!)
W5 = 4*z[2] + 8*(1 - z[1]) + 16*z[1]
assert np.array_equal(W1 + W2 + W3 + W4 + W5, F11 + 1024), "W1..W5 sum mismatch!"
# Verify exact 5-step borrow parity on ALL 447,323 reachable uP!!
U = (Lout >> 1) & 1023
b_xor = np.ones_like(U)
cur = U.copy()
for W in (W1, W2, W3, W4, W5):
    wv = W[H8p]
    b_xor ^= (cur < wv).astype(np.int64)
    cur = (cur - wv) & 1023
c12_got = (((Lout >> 11) == 0).astype(np.int64)) & b_xor
err = int(np.count_nonzero(c12_got != c12))
print(f"EXACT 5-WORD SUB-BORROW-PARITY CHECK ON ALL {len(uP):,d} REACHABLE uP: {err} ERRORS!! (W5 starts at bit 2 -> only 8 bits!)")
assert err == 0

# Save r_f11 into ho_c18_nets.json!
p_json = os.path.join(base, "ho_c18_nets.json")
with open(p_json) as fp:
    raw = json.load(fp)
raw["r_f11"] = {
    "k": net_r.k,
    "nodes": [{"ca": nd.const_a, "la": list(nd.lin_a), "cb": nd.const_b, "lb": list(nd.lin_b)} for nd in net_r.nodes],
    "out_const": net_r.out_const,
    "out_lin": list(net_r.out_lin),
}
with open(p_json, "w") as fp:
    json.dump(raw, fp, indent=2)
print("Saved r_f11 (2 ANDs!) into ho_c18_nets.json!")
