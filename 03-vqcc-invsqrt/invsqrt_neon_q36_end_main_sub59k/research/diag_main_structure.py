# SPDX-License-Identifier: Apache-2.0
"""Fast diagnostic of w21/w20/w19 dependencies, width=23/22 frame sizes, and bounded-conflict SAT."""
import time, numpy as np
from pathlib import Path
from prefix import anf

z = np.load(Path(__file__).resolve().parent / 'states_cache.npz')
v = z['v']
acc = {t: z[f'acc_{t}'] for t in range(11, 19)}
signs = {t: z[f'signs_{t}'] for t in range(11, 19)}
B = [(v >> i) & 1 for i in range(7)]  # B[0]=q15 .. B[6]=q21
w = {t + 9: 1 - signs[t] for t in range(11, 19)}

def check_det(name, cols, tgt):
    pats = {}
    bad = 0
    for i in range(len(tgt)):
        key = tuple(int(c[i]) for c in cols)
        val = int(tgt[i])
        if key in pats and pats[key] != val:
            bad += 1
        pats[key] = val
    print(f'{name:35s}: keys={len(pats):5d}, collisions={bad}', flush=True)
    return pats if bad == 0 else None

print('=== 1. Exact functional dependencies of w22, w21, w20 ===')
check_det('w22(v[6..1], w21)', [B[6],B[5],B[4],B[3],B[2],B[1],w[21]], w[22])
check_det('w21(v[6..0], w20)', [B[6],B[5],B[4],B[3],B[2],B[1],B[0],w[20]], w[21])
check_det('w21(v[6..1], w20)', [B[6],B[5],B[4],B[3],B[2],B[1],w[20]], w[21])
# Check w21 with R11 bits! After row(t=12) finishes, acc[11] is in reg[11..21]? Wait: check what acc[t] is!
for t in (14, 13, 12, 11):
    # Check bit widths of acc[t]
    lo, hi = int(acc[t].min()), int(acc[t].max())
    print(f'  acc[{t}]: min={lo}, max={hi}, sign_bit={((acc[t]>>10)&1)[:3]} vs signs[{t}][:3]={signs[t][:3]}')

# Check w20(v[6..0], acc[11] bits) - wait: acc[11] is R_11 BEFORE t=11; what is R_10 (AFTER t=11)?
d = 256 + 2 * v + 1
# Non-restoring step: if signs[11]==0 (R11>=0), R10 = 2*R11 - d + U[10]? Wait: acc[11] already includes U>>11!
# Specifically acc[t] = floor((2^27 + U)/2^t) - ...; let's check acc[11] vs 2*acc[12]
diff_check = acc[11] - (2 * acc[12] + np.where(signs[12] == 0, -d, d))
print(f'  acc[11] - (2*acc[12] +/- d) range: [{int(diff_check.min())}, {int(diff_check.max())}]')

# Check if w21 depends on (v, R11_top_bits) MORE simply than (v, w20)!
# Wait: R11 = acc[11] has sign bit signs[11] = 1 - w20!
# What bits of acc[11] are live at t=12 reverse (after t=11 reversed)?
# At t=12 reverse (after t=11 reversed), reg[11..21] holds acc[11] (11 bits: reg[21]=sign(acc[11]), reg[20]=bit9, ..., reg[11]=bit0)!
# Wait: reg[11..20] are the low 10 bits of acc[11] (in complement frame if reg[21]=1? No, reg[11..21] is raw 2's complement acc[11]!)
r11_bits = [(acc[11] >> b) & 1 for b in range(11)] # r11_bits[10] = signs[11] = 1 - w20
# Check how many v's have w21 depending on w20 at all!
v_both = 0; v_diff_w20 = 0
for vi in range(128):
    m = (v == vi)
    ws = set(w[21][m].tolist())
    if len(ws) > 1:
        v_both += 1
        # check if w20 splits it
        s0 = set(w[21][m & (w[20] == 0)].tolist())
        s1 = set(w[21][m & (w[20] == 1)].tolist())
        if len(s0) > 1 or len(s1) > 1:
            v_diff_w20 += 1
print(f'  w21: v with >1 value = {v_both}/128, unresolved by w20 = {v_diff_w20}')

# Check w20 vs (v, R10_all_bits): compute R10 for both U[10]=0 and U[10]=1!
# R10 = 2*acc[11] + (d if signs[11] else -d) + u10 (u10 in {0,1})
r10_0 = 2 * acc[11] + np.where(signs[11] == 0, -d, d)
r10_1 = r10_0 + 1
# Check collision between (v, r10) and w20!
seen = {}
col_w20 = 0
for i in range(len(v)):
    vi = int(v[i]); wv = int(w[20][i])
    for r10 in (int(r10_0[i]), int(r10_1[i])):
        k = (vi, r10)
        if k in seen and seen[k] != wv:
            col_w20 += 1
        seen[k] = wv
print(f'  w20 from (v, R10): collisions = {col_w20} (out of {len(seen)} states)')

print('\n=== 2. Check width=23 and width=22 frame functions ===')
# At width=23, reg has 23 bits (reg[0..22]).
# Before t=16, reg[16..22] holds low 7 bits of R_16 (acc[16] & 0x7f).
# Wait: what is the frame bit at step t?
# In #44: frame(t) computes (s_t ^ s_{t+1}) to switch frame on reg[14..22] (and s_16 for t=16 since init left complement frame)!
# At width=23, reg[22] is bit 6 of acc[16], bit 7 of acc[15], bit 8 of acc[14], bit 9 of acc[13]!
for t, bitpos in [(16, 6), (15, 7), (14, 8), (13, 9)]:
    top23 = (acc[t] >> bitpos) & 1
    tgt = signs[t] ^ (signs[t+1] if t < 16 else 0)
    # Minimal v prefix + top23 that determines tgt:
    for nv in range(3, 8):
        cols = [B[6-i] for i in range(nv)] + [top23]
        pats = {}
        ok = True
        for i in range(len(v)):
            k = tuple(int(c[i]) for c in cols)
            val = int(tgt[i])
            if k in pats and pats[k] != val:
                ok = False; break
            pats[k] = val
        if ok:
            print(f'  width=23 frame t={t} (s_{t}^s_{t+1}): needs v[6..{7-nv}] + bit{bitpos} (n={nv+1}, keys={len(pats)})')
            break
    else:
        print(f'  width=23 frame t={t}: NOT determined by (v, bit{bitpos})!')
    # Also check with 2 bits (bitpos and bitpos-1):
    top23_2 = (acc[t] >> (bitpos-1)) & 1
    for nv in range(3, 8):
        cols = [B[6-i] for i in range(nv)] + [top23, top23_2]
        pats = {}
        ok = True
        for i in range(len(v)):
            k = tuple(int(c[i]) for c in cols)
            val = int(tgt[i])
            if k in pats and pats[k] != val:
                ok = False; break
            pats[k] = val
        if ok:
            print(f'  width=23 frame t={t} (+bit{bitpos-1}): needs v[6..{7-nv}] + 2 bits (n={nv+2}, keys={len(pats)})')
            break

# Same for width=22 (reg[0..21]):
print('--- width=22 ---')
for t, bitpos in [(16, 5), (15, 6), (14, 7), (13, 8), (12, 9)]:
    top22 = (acc[t] >> bitpos) & 1
    tgt = signs[t] ^ (signs[t+1] if t < 16 else 0)
    for nv in range(3, 8):
        cols = [B[6-i] for i in range(nv)] + [top22]
        pats = {}
        ok = True
        for i in range(len(v)):
            k = tuple(int(c[i]) for c in cols)
            val = int(tgt[i])
            if k in pats and pats[k] != val:
                ok = False; break
            pats[k] = val
        if ok:
            print(f'  width=22 frame t={t}: needs v[6..{7-nv}] + bit{bitpos} (n={nv+1}, keys={len(pats)})')
            break
    else:
        print(f'  width=22 frame t={t}: NOT determined by (v, bit{bitpos})!')
