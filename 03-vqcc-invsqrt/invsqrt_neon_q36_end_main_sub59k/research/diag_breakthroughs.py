# SPDX-License-Identifier: Apache-2.0
"""Check exact bit-level structure of:
1. w22, w21, w20, w19 determinism from (v, R_t)
2. width=23 and width=22 frame inputs & sizes
3. Direct Modular Head R_13 / R_12 / R_11: C_t(v) and boundary b(v, U)
4. Exact NW.plan + CREDIT costs for L=1..7, C=2..7
"""
import numpy as np
from pathlib import Path
from core import Tape, plus, ONE
import vendor.invsqrt_fc_narrow as NW

z = np.load(Path(__file__).resolve().parent / 'states_cache.npz')
v = z['v']
acc = {t: z[f'acc_{t}'] for t in range(11, 19)}
signs = {t: z[f'signs_{t}'] for t in range(11, 19)}
B = [(v >> i) & 1 for i in range(7)]  # B[0]=q15 .. B[6]=q21
w = {t + 9: 1 - signs[t] for t in range(11, 19)}
d = 256 + 2 * v + 1

print('=== 0. Verify exact relation between acc[t] and R_t ===')
for t in (16, 15, 14, 13, 12, 11):
    Rt = acc[t] >> t
    print(f'  t={t}: R_t in [{int(Rt.min())}, {int(Rt.max())}], (acc[t]>>23)&1 == signs[t]: {np.array_equal((acc[t]>>23)&1, signs[t])}, (Rt<0) == signs[t]: {np.array_equal((Rt<0).astype(int), signs[t])}')

print('\n=== 1. Check w20 from (v, R10) and w19 from (v, R9) ===')
# acc[11] = R_11 * 2^11 + U[0..10]?? Let's check acc[11] & ((1<<11)-1)
print(f'  acc[11] low 11 bits max = {int((acc[11] & 2047).max())}')
# Wait: acc[t] in states_cache was computed with u_low = 0!
# So R_t = acc[t] >> t directly!
R11 = acc[11] >> 11
R12 = acc[12] >> 12
R13 = acc[13] >> 13
print(f'  check R11 == 2*R12 + (-d if signs[12]==0 else +d) + u11:')
diff11 = R11 - (2 * R12 + np.where(signs[12] == 0, -d, d))
print(f'    diff11 unique = {np.unique(diff11).tolist()}')

# Now compute R10 for both u10 in {0, 1}:
seen = {}
col20 = 0
for i in range(len(v)):
    vi = int(v[i]); w20v = int(w[20][i])
    base = 2 * int(R11[i]) + (int(d[i]) if int(signs[11][i]) else -int(d[i]))
    for u10 in (0, 1):
        k = (vi, base + u10)
        if k in seen and seen[k] != w20v:
            col20 += 1
        seen[k] = w20v
print(f'  w20 from (v, R10): collisions = {col20} / {len(seen)} states')

# Also check w21 from (v, R11_top_k_bits) for k=1..4:
for kbits in (1, 2, 3):
    cols = B + [((R11 >> (10 - j)) & 1) for j in range(kbits)]
    # wait: bit 10 of R11 is sign bit (= 1-w20)
    pats = {}
    bad = 0
    for i in range(len(v)):
        key = tuple(int(c[i]) for c in cols)
        val = int(w[21][i])
        if key in pats and pats[key] != val: bad += 1
        pats[key] = val
    print(f'  w21 from (v, R11[10..{11-kbits}]): keys={len(pats)}, collisions={bad}')

print('\n=== 2. width=23 (bit 22) and width=22 (bit 21) frame functions ===')
for width, bitpos in [(24, 23), (23, 22), (22, 21)]:
    print(f'--- width={width} (top reg bit = {bitpos}) ---')
    for t in (16, 15, 14, 13, 12):
        # Wait: in bm.py, at step t, reg[t..width-1] holds bits [t..width-1] of acc[t]!
        # Wait: before frame(t), reg is in frame s_{t+1} (or complement for t=16)!
        # So the physical wire reg[bitpos] equals ((acc[t] >> bitpos) & 1) ^ (1 if t==16 else signs[t+1])!
        # Wait: for t=16, init flipped r[17:], so reg[bitpos] = ((acc[16]>>bitpos)&1) ^ 1.
        # For t<16, frame(t+1) set frame to signs[t+1], and plus added in that frame, so reg[bitpos] = ((acc[t]>>bitpos)&1) ^ signs[t+1]!
        # Wait: let's check both raw (acc[t]>>bitpos)&1 and framed ((acc[t]>>bitpos)&1) ^ prev_frame!
        raw = (acc[t] >> bitpos) & 1
        prev_f = np.ones_like(v) if t == 16 else signs[t + 1]
        phys = raw ^ prev_f
        tgt = signs[t] ^ (0 if t == 16 else signs[t + 1]) # frame flip (for t=16, flip=True means ^1 -> signs[16]^1, same complexity)
        for label, bit in [('phys', phys), ('raw', raw)]:
            for nv in range(3, 8):
                cols = [B[6 - i] for i in range(nv)] + [bit]
                pats = {}
                ok = True
                for i in range(len(v)):
                    k = tuple(int(c[i]) for c in cols)
                    val = int(tgt[i])
                    if k in pats and pats[k] != val:
                        ok = False; break
                    pats[k] = val
                if ok:
                    print(f'  t={t} ({label}): needs v[6..{7-nv}] + bit{bitpos} (n={nv+1}, keys={len(pats)})')
                    break
            else:
                if label == 'phys':
                    print(f'  t={t} ({label}): NOT determined by (v, bit{bitpos})!')

print('\n=== 3. Direct Modular Head R_{t-1} = C_t(v) + U[t..19] - 2d*b ===')
# Check t=14 (R13, U[14..19] in 0..63), t=13 (R12, U[13..19] in 0..127), t=12 (R11, U[12..19] in 0..255)
for t in (14, 13, 12):
    R = acc[t - 1] >> (t - 1) # wait: after step t, we have R_{t-1}? Wait: acc[14] is BEFORE t=14, acc[13] is AFTER t=14!
    # Check: acc[t] is BEFORE step t, so after BM_HEAD (after t=14), we are at acc[13] (R13)!
    # Wait: let's compute exact U_hi = (acc[18] - ...) or just derive from U_hi in [0, 2^(20-t)-1]!
    Umax = (1 << (20 - t)) - 1
    N0 = 1 << (27 - t)  # N_t when U=0
    active_v = 0
    bad_sign = 0
    C_vals = []
    Q0_vals = []
    for vi in range(128):
        di = 257 + 2 * vi
        # Find odd Q0 such that N0 - Q0*di in [-di, di)
        q = N0 // di
        if q % 2 == 0:
            q = q + 1 if (N0 - q * di) >= 0 else q - 1
            # wait: N0 - q*di in [0, di). If q even, q+1 gives N0 - (q+1)di in [-di, 0)!
        assert q % 2 == 1
        c0 = N0 - q * di
        assert -di <= c0 < di
        C_vals.append(c0)
        Q0_vals.append(q)
        if c0 + Umax >= di:
            active_v += 1
            # Check for all u in [0, Umax]:
            for u in range(Umax + 1):
                s = c0 + u
                b = 1 if s >= di else 0
                r = s - 2 * di * b
                assert -di <= r < di
                if b != (1 if r < 0 else 0):
                    bad_sign += 1
    print(f'  t={t} (R_{t-1}, U_hi in 0..{Umax}): active_v={active_v}/128, Q0 in [{min(Q0_vals)},{max(Q0_vals)}], b==(active&sign) errors={bad_sign}')

print('\n=== 4. Exact actual Tape reverse costs for L=1..7, C=2..7 ===')
for C in range(2, 8):
    row_str = f'  C={C}:'
    for L in range(1, 8):
        n = L + 3 # src=[ONE, v0..v6, ONE] has free_prefix=1 -> L = n - 2 - 1 = n - 3
        c = Tape(36)
        # Keep only C free wires
        src = [ONE] + list(range(1, n - 1)) + [ONE]
        tgt = list(range(10, 10 + n))
        # ensure c.free has size C and disjoint from src, tgt
        used = set(tgt) | {x for x in src if isinstance(x, int)}
        c.free = [w for w in range(36) if w not in used][:C]
        c.live = 36 - C
        c.tag('T')
        plus(c, src, tgt)
        _, _, _, fwd_t, rev_t = c.summary()[0]
        row_str += f' L={L}({fwd_t:.0f}/{rev_t:.2f})'
    print(row_str)
