"""Paradigm 1, 'never store c1(j)' variant: coefficient bits streamed one at a time from a
shared (a | 8-a) one-hot cache of the 8 address bits.

Part 1 emits the bit-plane primitive and checks it on every address / every table bit:
    bit = XOR_h  hot_hi[h] AND parity(hot_lo[l] : table[h,l] = 1)   -> 2^a ANDs per bit,
    measured away for free (CZ between the two caches).
Part 2 prices the complete streamed oracle against the QROM-loaded one of exp2/exp3.
"""
import json
import numpy as np
import common
from rsim import Tape
import rblocks as B

rng = np.random.default_rng(7)
table = [int(v) for v in rng.integers(0, 1 << 21, 256)]          # 21 random coefficient bits
jv = np.arange(256).repeat(4)
prim = {}
for a in (2, 3, 4, 5):
    t = Tape(len(jv))
    J = t.load_int(jv, 8)
    hot_lo, l1 = B.onehot(t, J[: 8 - a])
    hot_hi, l2 = B.onehot(t, J[8 - a:])
    cache_cost, cache_wires = t.tof, t.live() - 8
    per_bit = None
    for bit in range(21):
        t0 = t.tof
        out = t.new()
        tmp = t.new()
        for h in range(1 << a):
            sub = [l for l in range(1 << (8 - a)) if (table[(h << (8 - a)) | l] >> bit) & 1]
            for l in sub: t.cx(hot_lo[l], tmp)
            t.ccx(hot_hi[h], tmp, out)
            for l in sub: t.cx(hot_lo[l], tmp)
        t.free(tmp)
        want = np.array([(table[j] >> bit) & 1 for j in jv])
        assert np.array_equal(t.bits(out), want)
        per_bit = t.tof - t0
        t.w[out][:] = 0; t.free(out)            # HMR + CZ(hot_hi, hot_lo) fix-up: free
    B.onehot_undo(t, l2); B.onehot_undo(t, l1)
    prim[a] = dict(cache_ands=cache_cost, cache_wires=cache_wires, ands_per_bit=per_bit, peak=t.peak)
    print(f"split {a}|{8 - a}: cache {cache_cost:.0f} ANDs, {cache_wires} wires held, {per_bit:.0f} ANDs per coefficient bit")

# ---- complete streamed oracle (p = 8, degree 2), widths from the exact all-input fit ------
acc = json.load(open("exp1_poly_accuracy.json"))["deg2_p8_Br25"]
W1, W2, H2, D = acc["W1"] + 3, acc["W2"], acc["h2"] + 1, 14
NORM, END = common.NORM_CREDIT, common.END_CREDIT
c0_bits = 31
rows_outer = sum(min(D, max(D - i, 2)) + 1 for i in range(W1))      # rows over slope bits, addend = delta
sq = sum(min(H2, max(H2 - i, 2)) + 1 for i in range(H2))             # squarer of the centred top bits
rows_quad = sum(min(H2 + 2, max(H2 + 2 - i, 2)) + 1 for i in range(W2))
out = dict(primitive=prim, configs={})
print("\nsplit  bit-uses  table ANDs  arithmetic   T_total   Q   score      (QROM-loaded honest: see exp3)")
for a, pr in prim.items():
    uses = c0_bits + 2 * W1 + 2 * W2                                 # c0 once, c1 / c2 forward and undo
    table_ands = 2 * pr["cache_ands"] + uses * pr["ands_per_bit"]     # caches rebuilt for the undo pass
    arith = 2 * (rows_outer + sq + rows_quad + 2 * 30)                # products + two merges, round trip
    T = NORM + END + table_ands + arith
    Q = 26 + 31 + pr["cache_wires"] + (2 * H2 + 2) + 2 + 3            # x, ACC, caches, square, bit+tmp, carries
    score = Q * (T + acc["c_rot"])
    out["configs"][a] = dict(bit_uses=uses, table_ands=table_ands, arithmetic=arith, T=T, Q=Q, score=score)
    print(f"{a}|{8 - a}   {uses:5d}   {table_ands:8.0f}   {arith:8.0f}   {T:8.1f}  {Q:3d}  {score:9.0f}")
json.dump(out, open("exp8_streamed.json", "w"), indent=1)
