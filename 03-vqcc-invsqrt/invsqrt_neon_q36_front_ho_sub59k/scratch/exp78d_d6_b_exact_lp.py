"""EXACT FULL 3,133,452-INPUT LP SWEEP OF DIV1 (j=7..16 d6/d7) + DIV2 (j=12..18 b/a/drop18) + FULL PARETO STACKING!
Fixes the -120M threshold bug (j=16 d6 had baseline-angle sl=-235M yet PASSED LP at m=+30.77M!)
by running FULL 3.13M LP directly on every d6 (DIV1 j=7..16) and b (DIV2 j=12..18), plus best alternates,
then beam-stacking ALL passing rows to minimize NET = (dT + dRot)!!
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

t0 = time.time()
ch = Chart('root')
h_base = correction().copy()
N = len(ch.k)

Q_all = np.empty(N, dtype=np.int16)
DR_all = np.empty(N, dtype=np.int16)
K_all = np.empty(N, dtype=np.int8)
for lo in range(0, N, 524288):
    hi = min(N, lo + 524288)
    xs = np.arange(lo + 1, hi + 1, dtype=np.int64)
    ko, _, qo, dro = M.norm_root(xs)
    K_all[lo:hi] = ko.astype(np.int8)
    Q_all[lo:hi] = qo.astype(np.int16)
    DR_all[lo:hi] = dro.astype(np.int16)

_, _, q3, dr3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
q4, D4 = target_x4()
Q255 = Q_all[:255].copy(); DR255 = DR_all[:255].copy(); K255 = K_all[:255].astype(np.int64)
for j in range(1, 4):
    Q255[j - 1] = q3[j - 1]; DR255[j - 1] = dr3[j - 1]; K255[j - 1] = 8
D_xor_255 = np.array([0, 1, 2], dtype=np.int32)[np.maximum(0, K255 - 7)]
x255 = np.arange(1, 256, dtype=np.int64)
off255 = offset(x255).astype(np.uint64) << 61

P_base = np.empty(N, dtype=np.int32)
P_buf = np.empty(N, dtype=np.int32)
P255_buf = np.empty(255, dtype=np.int32)
z1 = np.zeros(18, dtype=np.int8); z2 = np.zeros(19, dtype=np.int8)
dll.eval_div12(N, Q_all.ctypes.data, DR_all.ctypes.data, z1.ctypes.data, z2.ctypes.data, None, P_base.ctypes.data)

def eval_div12_255(r1, r2):
    dll.eval_div12(255, Q255.ctypes.data, DR255.ctypes.data, r1.ctypes.data, r2.ctypes.data, D_xor_255.ctypes.data, P255_buf.ctypes.data)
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
    P255_buf[3] = -(z[1] << 18) + sum((1 - z[j]) << (19 - j) for j in range(2, 20))

def eval_full_lp(d1_rules, d2_rules, h_use=None):
    if h_use is None: h_use = h_base
    r1 = np.zeros(18, dtype=np.int8)
    for k, v in d1_rules.items(): r1[k] = v
    r2 = np.zeros(19, dtype=np.int8)
    for k, v in d2_rules.items(): r2[k] = v
    dll.eval_div12(N, Q_all.ctypes.data, DR_all.ctypes.data, r1.ctypes.data, r2.ctypes.data, None, P_buf.ctypes.data)
    max_dp = int(np.max(np.abs(P_buf - P_base)))
    eval_div12_255(r1, r2)
    ch.p[:] = P_buf; ch.raw[:] = P_buf[:255]
    ch.prepare(h_use, (0, 1, 3, 2), 4)
    if ch.wrap > 0: return None, max_dp, ch.wrap
    for i in range(0, 1048576, 65536):
        ix = slice(i, i + 65536)
        ch.w[ix] = observable(ch.w[ix] >> ch.k[ix], ch.k[ix])
    ch.error = ((ch.w.astype(np.uint64) << 28) - ch.tar).view(np.int64)
    p255 = P255_buf.astype(np.int64)
    u255 = 2 * p255 + h_use[(p255 >> 7) + 2048]
    if np.any((u255 >= 524288) | (u255 < -524288) | ((u255 ^ p255) < 0)): return None, max_dp, -1
    q255_use = Q255.astype(np.int64); q255_use[3] = q4
    y255, _ = main(q255_use, u255)
    ch.w[:255] = observable(y255, K255)
    ch.error[:255] = ((ch.w[:255].astype(np.uint64) << 28) + off255 - ch.tar[:255]).view(np.int64)
    r = ch.lp(drop=0, mask=0, stop=True)[0]
    return (None if r['rejected'] else r), max_dp, 0

r0, _, _ = eval_full_lp({}, {})
base_c = r0['charge']
print(f"Setup ready in {time.time()-t0:.1f}s | Baseline: m={r0['margin']:,} C_rot={base_c:.6f}", flush=True)

r1_names = {1:"d6", 3:"d7", 5:"0", 6:"1", 7:"sj", 8:"~sj", 9:"s6", 10:"~s6"}
r2_names = {1:"b", 3:"a", 5:"0", 6:"1", 10:"drop0", 11:"drop1", 12:"dropz"}

print("\n=== 1. FULL 3.13M EXACT LP: DIV1 j=16..7 with rule=d6 (and d7 where dP<=4) ===", flush=True)
d1_pass = {}
for j in range(16, 6, -1):
    for rl in (1, 3):  # d6, d7
        t1 = time.time()
        r, mdp, wr = eval_full_lp({j: rl}, {})
        dt = time.time() - t1
        if r is not None:
            dr = r['charge'] - base_c
            d1_pass.setdefault(j, []).append((r['margin'], rl, dr, r['worst_x']))
            print(f"  *** PASS DIV1 j={j:2d} {r1_names[rl]:4s}: m={r['margin']:10,d} dRot={dr:+6.3f} x={r['worst_x']:7d} (max_dP={mdp:2d}, {dt:.1f}s) ***", flush=True)
        else:
            print(f"      FAIL DIV1 j={j:2d} {r1_names[rl]:4s} (max_dP={mdp:2d}, wr={wr}, {dt:.1f}s)", flush=True)

print("\n=== 2. FULL 3.13M EXACT LP: DIV2 j=18..12 with rule=b (and a, drop18) ===", flush=True)
d2_pass = {}
for j in range(18, 11, -1):
    rls = (1, 3, 10, 11, 12) if j == 18 else (1, 3)
    for rl in rls:
        t1 = time.time()
        r, mdp, wr = eval_full_lp({}, {j: rl})
        dt = time.time() - t1
        if r is not None:
            dr = r['charge'] - base_c
            d2_pass.setdefault(j, []).append((r['margin'], rl, dr, r['worst_x']))
            print(f"  *** PASS DIV2 j={j:2d} {r2_names[rl]:5s}: m={r['margin']:10,d} dRot={dr:+6.3f} x={r['worst_x']:7d} (max_dP={mdp:2d}, {dt:.1f}s) ***", flush=True)
        else:
            print(f"      FAIL DIV2 j={j:2d} {r2_names[rl]:5s} (max_dP={mdp:2d}, wr={wr}, {dt:.1f}s)", flush=True)

print(f"\nPassing DIV1: { {j: [(r1_names[rl], m) for m, rl, _, _ in v] for j, v in sorted(d1_pass.items())} }", flush=True)
print(f"Passing DIV2: { {j: [(r2_names[rl], m) for m, rl, _, _ in v] for j, v in sorted(d2_pass.items())} }", flush=True)

# 3. BEAM-STACK ALL PASSING DIV1 + DIV2 CUTS!
print("\n=== 3. BEAM-STACKING ALL PASSING DIV1 + DIV2 CUTS ===", flush=True)
def est_dT(d1, d2):
    t = 0.0
    for j in d1: t -= 3.5 if j <= 13 else 3.0
    for j, rl in d2.items(): t -= 5.5 if (j == 18 and rl >= 10) else 3.5
    return t

all_items = []
for j, hits in sorted(d1_pass.items(), reverse=True):
    hits.sort(reverse=True)
    all_items.append(('d1', j, hits[0][1]))
for j, hits in sorted(d2_pass.items(), reverse=True):
    hits.sort(reverse=True)
    for m, rl, _, _ in hits[:2]:
        all_items.append(('d2', j, rl))

beam = [(0.0, 0.0, 0.0, r0['margin'], {}, {})]
best_overall = beam[0]
for depth in range(1, len(all_items) + 1):
    next_beam = {}
    for _, _, _, _, d1, d2 in beam:
        for stg, j, rl in all_items:
            if stg == 'd1' and j in d1: continue
            if stg == 'd2' and j in d2: continue
            nd1 = dict(d1); nd2 = dict(d2)
            if stg == 'd1': nd1[j] = rl
            else: nd2[j] = rl
            key = (tuple(sorted(nd1.items())), tuple(sorted(nd2.items())))
            if key in next_beam: continue
            r, mdp, wr = eval_full_lp(nd1, nd2)
            if r is not None:
                dT = est_dT(nd1, nd2)
                dR = r['charge'] - base_c
                net = dT + dR
                it = (net, dT, dR, r['margin'], nd1, nd2)
                next_beam[key] = it
                if net < best_overall[0]: best_overall = it
    if not next_beam:
        print(f"  Depth {depth}: no further passing combinations.", flush=True)
        break
    vals = sorted(next_beam.values(), key=lambda x: x[0])
    beam = vals[:6]
    b0 = vals[0]
    d1s = {j: r1_names[rl] for j, rl in sorted(b0[4].items())}
    d2s = {j: r2_names[rl] for j, rl in sorted(b0[5].items())}
    print(f"  Depth {depth:2d}: best NET={b0[0]:+7.3f} (dT={b0[1]:+6.2f}, dRot={b0[2]:+6.3f}, m={b0[3]:10,d}) | d1={d1s} d2={d2s}", flush=True)

net, dT, dR, m, d1, d2 = best_overall
print("\n*** GLOBAL BEST PARETO COMBO ***", flush=True)
print(f"  NET = {net:+.4f} T-eq (dT={dT:+.2f} T, dRot={dR:+.4f} T-eq, margin={m:,})", flush=True)
print(f"  DIV1: { {j: r1_names[rl] for j, rl in sorted(d1.items())} }", flush=True)
print(f"  DIV2: { {j: r2_names[rl] for j, rl in sorted(d2.items())} }", flush=True)
print(f"  Projected standalone score (with -1.50 T already in hand): {61604.69 + 36.0 * (net - 1.50):.2f}!!", flush=True)
