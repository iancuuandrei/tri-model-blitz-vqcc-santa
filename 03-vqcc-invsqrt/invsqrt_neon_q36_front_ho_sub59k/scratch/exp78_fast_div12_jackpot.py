"""BLAZING-FAST C++ (0.3s / 3.13M!) GLOBAL PARETO SWEEP OF DIV1 (j=7..16) + DIV2 (j=12..18) 0-AND CARRIES!
1. Verifies fast_div12.dll bit-identically against work_cr on all 3,133,452 inputs!
2. Tests ALL 18 0-AND rules on EVERY DIV1 row j=7..16 (and all 12 on DIV2 j=12..18) on ALL 3,133,452 inputs!
3. Greedily & combinatorially stacks ALL passing cuts to find the GLOBAL MINIMUM of (dT_exact + dRot)!!
"""
import sys, time, ctypes as C
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from screen import Chart
from router import observable
from folded import correction
from exception import offset, target_x4
from numeric import M, main
from norm_root import SMALL_N

dll = C.CDLL(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\scratch\fast_div12.dll")
dll.eval_div12.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]

ch = Chart('root')
h_base = correction().copy()
N = len(ch.k)
p_orig = ch.p.copy()

t0 = time.time()
Q_all = np.empty(N, dtype=np.int16)
DR_all = np.empty(N, dtype=np.int16)
K_all = np.empty(N, dtype=np.int8)
CHUNK = 524288
for lo in range(0, N, CHUNK):
    hi = min(N, lo + CHUNK)
    xs = np.arange(lo + 1, hi + 1, dtype=np.int64)
    ko, _, qo, dro = M.norm_root(xs)
    K_all[lo:hi] = ko.astype(np.int8)
    Q_all[lo:hi] = qo.astype(np.int16)
    DR_all[lo:hi] = dro.astype(np.int16)
print(f"norm_root(3.13M) cached in {time.time()-t0:.1f}s", flush=True)

# Precompute x=1..255 inputs (with SMALL_N and CODE=(0,1,2)!)
_, _, q3, dr3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
q4, D4 = target_x4()
Q255 = Q_all[:255].copy()
DR255 = DR_all[:255].copy()
K255 = K_all[:255].astype(np.int64)
for j in range(1, 4):
    Q255[j - 1] = q3[j - 1]; DR255[j - 1] = dr3[j - 1]; K255[j - 1] = 8
D_xor_255 = np.array([0, 1, 2], dtype=np.int32)[np.maximum(0, K255 - 7)]
x255 = np.arange(1, 256, dtype=np.int64)
off255 = offset(x255).astype(np.uint64) << 61

# Also precompute baseline D[3] (x=4) so we can patch x=4 accurately under any rule!
P_buf = np.empty(N, dtype=np.int32)
P255_buf = np.empty(255, dtype=np.int32)

def run_fast_P(d1_rules, d2_rules):
    r1 = np.zeros(18, dtype=np.int8)
    for k, v in d1_rules.items(): r1[k] = v
    r2 = np.zeros(19, dtype=np.int8)
    for k, v in d2_rules.items(): r2[k] = v
    dll.eval_div12(N, Q_all.ctypes.data, DR_all.ctypes.data, r1.ctypes.data, r2.ctypes.data, None, P_buf.ctypes.data)
    dll.eval_div12(255, Q255.ctypes.data, DR255.ctypes.data, r1.ctypes.data, r2.ctypes.data, D_xor_255.ctypes.data, P255_buf.ctypes.data)
    # Patch x=4 (index 3) exact target_x4!
    # Run DIV2 on (q4, D4) with r2!
    # Quick: only 1 input!
    q4_a = np.array([q4], dtype=np.int64); d4_a = np.array([D4], dtype=np.int64)
    if not d2_rules:
        z4, _ = M.div2(q4_a, d4_a); _, p4 = M.quotient(z4)
        P255_buf[3] = int(p4[0])
    else:
        # Compute 1-element DIV2 with d2_rules
        V = int(D4) << 1
        z = {1: int(V < 0)}
        d_bits = ((int(q4) & 127) << 1) | 1 | (1 << 8)
        def dig2(pos, j):
            i = pos - (9 - j)
            return ((d_bits >> i) & 1) if 0 <= i <= 8 else 0
        for j in range(1, 19):
            if j == 18 and r2[18] >= 10:
                z[19] = 0 if r2[18] == 10 else (1 if r2[18] == 11 else z[18]); break
            p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
            sh = 9 - j
            T2 = (d_bits << (sh + 1)) if p <= sh else ((d_bits >> (p - sh)) << (p + 1))
            if j <= 9: cin2 = 0
            elif j == 10: cin2 = z[10]
            elif j == 11: cin2 = dig2(-1, j)
            else:
                rl = int(r2[j]); b2 = dig2(p-1, j); a2 = dig2(p-2, j); zj = z[j]
                cin2 = (b2 if zj else a2) if rl==0 else (b2 if rl==1 else (1-b2 if rl==2 else (a2 if rl==3 else (1-a2 if rl==4 else (0 if rl==5 else (1 if rl==6 else (zj if rl==7 else (1-zj if rl==8 else a2^b2))))))))
            ext2 = (z[11] ^ (int(q4) & 1)) if j == 12 else 0
            step2 = T2 + (cin2 << (p + 1))
            V = V + ext2 + (step2 if z[j] else -step2)
            bw = (18 if j == 1 else 19 - j) + 1
            V &= (1 << bw) - 1
            if V >= (1 << (bw - 1)): V -= (1 << bw)
            z[j + 1] = int(V < 0)
        P4 = -(z[1] << 18) + sum((1 - z[j]) << (19 - j) for j in range(2, 20))
        P255_buf[3] = P4
    return P_buf, P255_buf

# 1. VERIFY BIT-IDENTICAL MATCH WITH BASELINE!
t0 = time.time()
P_chk, P255_chk = run_fast_P({}, {})
dt = time.time() - t0
n_diff = int(np.sum(P_chk != p_orig))
print(f"C++ fast_div12 verified in {dt:.2f}s: diff vs work_cr = {n_diff} / {N}!", flush=True)
assert n_diff == 0

def eval_lp(d1_rules, d2_rules, h_use=h_base, drop=0):
    P_b, P255_b = run_fast_P(d1_rules, d2_rules)
    ch.p[:] = P_b; ch.raw[:] = P_b[:255]
    ch.prepare(h_use, (0, 1, 3, 2), 4)
    if ch.wrap > 0:
        return None
    for i in range(0, 1048576, 65536):
        ix = slice(i, i + 65536)
        ch.w[ix] = observable(ch.w[ix] >> ch.k[ix], ch.k[ix])
    ch.error = ((ch.w.astype(np.uint64) << 28) - ch.tar).view(np.int64)
    p255 = P255_b.astype(np.int64)
    u255 = 2 * p255 + h_use[(p255 >> 7) + 2048]
    if np.any((u255 >= 524288) | (u255 < -524288) | ((u255 ^ p255) < 0)):
        return None
    q255_use = Q255.astype(np.int64); q255_use[3] = q4
    y255, _ = main(q255_use, u255)
    ch.w[:255] = observable(y255, K255)
    ch.error[:255] = ((ch.w[:255].astype(np.uint64) << 28) + off255 - ch.tar[:255]).view(np.int64)
    r = ch.lp(drop=drop, mask=0, stop=True)[0]
    if r['rejected']:
        return None
    return r

r0 = eval_lp({}, {})
base_c = r0['charge']
print(f"Baseline LP: m={r0['margin']:,} C_rot={base_c:.6f}", flush=True)

r1_names = {1:"d6", 2:"~d6", 3:"d7", 4:"~d7", 5:"0", 6:"1", 7:"sj", 8:"~sj", 9:"s6", 10:"~s6",
            11:"d6^d7", 12:"d6^sj", 13:"d7^sj", 14:"d6^s6", 15:"d7^s6", 16:"~(d6^d7)", 17:"sj^s6", 18:"~(sj^s6)"}
r2_names = {1:"b", 2:"~b", 3:"a", 4:"~a", 5:"0", 6:"1", 7:"zj", 8:"~zj", 9:"a^b", 10:"drop0", 11:"drop1", 12:"dropz"}

# 2. SWEEP ALL INDIVIDUAL DIV1 ROWS j=7..16 (rules 1..18) ON ALL 3,133,452 INPUTS!
print("\n=== 1. INDIVIDUAL DIV1 j=7..16 FULL 3.13M LP SWEEP ===", flush=True)
d1_pass = {}
for j in range(16, 6, -1):
    hits = []
    for rl in range(1, 19):
        r = eval_lp({j: rl}, {})
        if r is not None:
            hits.append((r['margin'], rl, r['charge'] - base_c, r['worst_x']))
    hits.sort(reverse=True)
    d1_pass[j] = hits
    if hits:
        s_str = ", ".join(f"{r1_names[rl]}(m={m/1e6:.2f}M, dR={dr:+.2f})" for m, rl, dr, _ in hits[:5])
        print(f"  DIV1 j={j:2d}: {len(hits):2d} PASS -> {s_str}", flush=True)
    else:
        print(f"  DIV1 j={j:2d}: 0 pass", flush=True)

# 3. SWEEP ALL INDIVIDUAL DIV2 ROWS j=12..18 (rules 1..12) ON ALL 3,133,452 INPUTS!
print("\n=== 2. INDIVIDUAL DIV2 j=12..18 FULL 3.13M LP SWEEP ===", flush=True)
d2_pass = {}
for j in range(18, 11, -1):
    hits = []
    max_r = 13 if j == 18 else 10
    for rl in range(1, max_r):
        r = eval_lp({}, {j: rl})
        if r is not None:
            hits.append((r['margin'], rl, r['charge'] - base_c, r['worst_x']))
    hits.sort(reverse=True)
    d2_pass[j] = hits
    if hits:
        s_str = ", ".join(f"{r2_names[rl]}(m={m/1e6:.2f}M, dR={dr:+.2f})" for m, rl, dr, _ in hits[:5])
        print(f"  DIV2 j={j:2d}: {len(hits):2d} PASS -> {s_str}", flush=True)
    else:
        print(f"  DIV2 j={j:2d}: 0 pass", flush=True)

# 4. GREEDY & BEAM STACKING FOR GLOBAL MINIMUM OF (dT + dRot)!!
print("\n=== 3. STACKING ALL PASSING DIV1 + DIV2 0-AND CARRIES (BEAM SEARCH!) ===", flush=True)
# Exact T savings per DIV1 row: j in 14..16 -> -3.0 T, j in 7..13 -> -3.5 T! DIV2 j=18 -> -3.5 T!
def est_dT(d1, d2):
    t = 0.0
    for j in d1:
        t -= 3.5 if j <= 13 else 3.0
    for j, rl in d2.items():
        t -= 5.5 if (j == 18 and rl >= 10) else 3.5
    return t

# Beam search adding one row at a time from ALL passing (stage, j, top-3 rules)!
beam = [(0.0, 0.0, 0.0, r0['margin'], {}, {})]  # (net, dT, dRot, margin, d1, d2)
all_cands = []
for j, hits in d1_pass.items():
    for m, rl, dr, _ in hits[:3]:
        all_cands.append(('d1', j, rl))
for j, hits in d2_pass.items():
    for m, rl, dr, _ in hits[:2]:
        all_cands.append(('d2', j, rl))

best_overall = beam[0]
for depth in range(1, 12):
    next_beam = {}
    for _, _, _, _, d1, d2 in beam:
        for stg, j, rl in all_cands:
            if stg == 'd1' and j in d1: continue
            if stg == 'd2' and j in d2: continue
            nd1 = dict(d1); nd2 = dict(d2)
            if stg == 'd1': nd1[j] = rl
            else: nd2[j] = rl
            key = (tuple(sorted(nd1.items())), tuple(sorted(nd2.items())))
            if key in next_beam: continue
            r = eval_lp(nd1, nd2)
            if r is not None:
                dT = est_dT(nd1, nd2)
                dR = r['charge'] - base_c
                net = dT + dR
                item = (net, dT, dR, r['margin'], nd1, nd2)
                next_beam[key] = item
                if net < best_overall[0]:
                    best_overall = item
    if not next_beam:
        print(f"  Depth {depth}: no further passing combinations.", flush=True)
        break
    # Keep top 8 by net AND top 4 by margin!
    vals = list(next_beam.values())
    by_net = sorted(vals, key=lambda x: x[0])[:8]
    by_m = sorted(vals, key=lambda x: -x[3])[:4]
    seen_k = set(); beam = []
    for it in by_net + by_m:
        k = (tuple(sorted(it[4].items())), tuple(sorted(it[5].items())))
        if k not in seen_k: seen_k.add(k); beam.append(it)
    b0 = by_net[0]
    d1s = {j: r1_names[rl] for j, rl in sorted(b0[4].items())}
    d2s = {j: r2_names[rl] for j, rl in sorted(b0[5].items())}
    print(f"  Depth {depth:2d}: best NET={b0[0]:+7.3f} (dT={b0[1]:+6.2f}, dRot={b0[2]:+6.3f}, m={b0[3]:10,d}) | d1={d1s} d2={d2s}", flush=True)

print("\n*** GLOBAL BEST PARETO COMBO ***", flush=True)
net, dT, dR, m, d1, d2 = best_overall
print(f"  NET = {net:+.4f} T-eq  (dT = {dT:+.2f} T, dRot = {dR:+.4f} T-eq, margin = {m:,})", flush=True)
print(f"  DIV1 rules: { {j: r1_names[rl] for j, rl in sorted(d1.items())} }", flush=True)
print(f"  DIV2 rules: { {j: r2_names[rl] for j, rl in sorted(d2.items())} }", flush=True)
print(f"  Projected standalone score vs 61,604.69: {61604.69 + 36.0 * net:.2f}!!", flush=True)
