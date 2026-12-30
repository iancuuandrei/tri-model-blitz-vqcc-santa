# SPDX-License-Identifier: Apache-2.0
"""Phase 1 probe: exact legal Q0(v) / R0(v) space across all 3,133,452 inputs,
algebraic/Boolean/piecewise/NAF complexity of R0(v) and Q0(v), and BM12+BM_TAIL+END budget."""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SKIP = ROOT / "architecture" / "council58" / "skip"
for p in (str(SKIP), str(SKIP / "vendor")):
    if p not in sys.path:
        sys.path.insert(0, p)

import exception, folded, idle, numeric, angles

N = 3133452
h_cor = folded.correction()
vs = np.arange(128, dtype=np.int64)
ds = 257 + 2 * vs

t0 = time.time()
u_min = np.full(128, 10**9, dtype=np.int64)
u_max = np.full(128, -10**9, dtype=np.int64)
for s in range(1, N + 1, 262144):
    xs = np.arange(s, min(s + 262144, N + 1), dtype=np.int64)
    k, q, P, _, _ = exception.adjust_pre_div2(xs)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    v = q - 128
    # Account for ANY possible folded_bit (u ^ fb changes u by at most +-1)
    np.minimum.at(u_min, v, u - 1)
    np.maximum.at(u_max, v, u + 1)

print(f"Scanned all {N:,} inputs in {time.time()-t0:.2f}s")
print(f"Global u range (with +-1 fb margin): [{u_min.min()}, {u_max.max()}]")

Q_lo = np.zeros(128, dtype=np.int64)
Q_hi = np.zeros(128, dtype=np.int64)
n_opts = np.zeros(128, dtype=np.int64)
for v in range(128):
    d = int(ds[v])
    lo_lim = max(-4096 * d, -(1 << 21))
    hi_lim = min(4096 * d, (1 << 21))
    opts = []
    for Q in range(60, 132):
        R0 = 32768 - Q * d
        if 4096 * R0 + int(u_min[v]) >= lo_lim and 4096 * R0 + int(u_max[v]) < hi_lim:
            opts.append(Q)
    assert opts, f"No valid Q for v={v} (u in [{u_min[v]}, {u_max[v]}])"
    Q_lo[v], Q_hi[v], n_opts[v] = min(opts), max(opts), len(opts)

print(f"\nQ_0(v) option counts across v=0..127:")
for cnt in sorted(set(n_opts.tolist())):
    idx = np.flatnonzero(n_opts == cnt)
    print(f"  {cnt} option(s): {len(idx):3d} values of v  (v range {idx[0]}..{idx[-1]})")

print("\nFirst 16 v (tightest region):")
for v in range(16):
    d = int(ds[v])
    opts = list(range(int(Q_lo[v]), int(Q_hi[v]) + 1))
    r0s = [32768 - Q * d for Q in opts]
    print(f"  v={v:3d} d={d:3d}: u=[{u_min[v]:7d},{u_max[v]:7d}] Q in {opts} -> R0 in {r0s}")

print("\nCheck v=0 exact (without -1/+1 slack vs with):")
xs0 = []
for s in range(1, N + 1, 262144):
    xs = np.arange(s, min(s + 262144, N + 1), dtype=np.int64)
    k, q, P, _, _ = exception.adjust_pre_div2(xs)
    m = (q == 128)
    if np.any(m):
        u = 2 * P[m] + h_cor[(P[m] >> 7) + 2048]
        xs0.append((int(u.min()), int(u.max())))
print("  v=0 actual raw u min/max:", min(a for a, _ in xs0), max(b for _, b in xs0))
print("  For Q=127, R0=129: 4096*129 + u_max =", 4096 * 129 + max(b for _, b in xs0), "vs 4096*257 =", 4096 * 257)

# Check how many v have Q_lo == Q_hi (forced), and check Q_lo..Q_hi range
print(f"\nQ_lo min/max = [{Q_lo.min()}, {Q_lo.max()}], Q_hi min/max = [{Q_hi.min()}, {Q_hi.max()}]")
print(f"Can Q_0(v) stay in [64..127] (6 bits)? min(Q_hi)={Q_hi.min()}, max(Q_lo)={Q_lo.max()}")
Q_lo_6 = np.maximum(Q_lo, 64)
Q_hi_6 = np.minimum(Q_hi, 127)
assert np.all(Q_lo_6 <= Q_hi_6)
print("  YES! [64..127] feasible for all 128 v!")

# Check: Can Q_0(v) be PIECEWISE CONSTANT on pairs / quads / etc.?
print("\n=== CHECK PIECEWISE-CONSTANT & LOW-DEGREE Q_0(v) ===")
for k in (1, 2, 3):
    w = 1 << k
    ok_blocks = 0
    bad = []
    for b in range(128 // w):
        lo = int(Q_lo_6[b*w:(b+1)*w].max())
        hi = int(Q_hi_6[b*w:(b+1)*w].min())
        if lo <= hi:
            ok_blocks += 1
        else:
            bad.append((b, lo, hi))
    print(f"  Constant on 2^{k}={w}-wide aligned blocks: {ok_blocks}/{128//w} blocks ok (bad={bad[:6]}...)")

# Check: What is the MINIMUM number of contiguous intervals where Q_0(v) is constant?
intervals = []
i = 0
while i < 128:
    lo, hi = int(Q_lo_6[i]), int(Q_hi_6[i])
    j = i + 1
    while j < 128:
        nlo = max(lo, int(Q_lo_6[j]))
        nhi = min(hi, int(Q_hi_6[j]))
        if nlo <= nhi:
            lo, hi = nlo, nhi
            j += 1
        else:
            break
    intervals.append((i, j - 1, lo, hi))
    i = j
print(f"\nMinimum greedy piecewise-constant intervals for Q_0(v): {len(intervals)} intervals!")
for iv in intervals[:10]:
    print(f"    v={iv[0]:3d}..{iv[1]:3d}: Q in [{iv[2]}, {iv[3]}]")
print("    ...")
for iv in intervals[-6:]:
    print(f"    v={iv[0]:3d}..{iv[1]:3d}: Q in [{iv[2]}, {iv[3]}]")

# Check: What if we split Q_0(v) = Q_approx(v) + eps(v)?
print("\n=== CHECK Q_0(v) = Q_approx(v) + eps(v) ===")
# 1) Single linear Q_approx(v) = a - b*v >> sh
for sh in (0, 1, 2):
    best = (999, None)
    for b in range(1, 20):
        for a in range(64 << sh, 160 << sh):
            qa = (a - b * vs) >> sh
            err_lo = Q_lo_6 - qa
            err_hi = Q_hi_6 - qa
            # min max |eps|
            eps = np.where(0 < err_lo, err_lo, np.where(0 > err_hi, err_hi, 0))
            span = int(eps.max() - eps.min())
            if span < best[0]:
                best = (span, (a, b, sh, int(eps.min()), int(eps.max())))
    print(f"  1-seg linear (sh={sh}): min eps span = {best[0]} -> params={best[1]}")

# 2) 2-seg linear (split on v[6]):
for sh in (0, 1, 2):
    spans = []
    for seg in (0, 1):
        sub_v = np.arange(64)
        lo_s = Q_lo_6[seg*64:(seg+1)*64]
        hi_s = Q_hi_6[seg*64:(seg+1)*64]
        best = (999, None)
        for b in range(0, 12):
            for a in range(60 << sh, 140 << sh):
                qa = (a - b * sub_v) >> sh
                eps = np.where(0 < lo_s - qa, lo_s - qa, np.where(0 > hi_s - qa, hi_s - qa, 0))
                sp = int(eps.max() - eps.min())
                if sp < best[0]:
                    best = (sp, (a, b, int(eps.min()), int(eps.max())))
        spans.append(best)
    print(f"  2-seg linear (sh={sh}): seg0={spans[0]}, seg1={spans[1]}")

# 3) 4-seg linear (split on v[5..6]) with power-of-2 / tiny slopes:
for sh in (1, 2, 3):
    spans = []
    for seg in range(4):
        sub_v = np.arange(32)
        lo_s = Q_lo_6[seg*32:(seg+1)*32]
        hi_s = Q_hi_6[seg*32:(seg+1)*32]
        best = (999, None)
        for b in range(0, (1 << (sh + 1)) + 1):
            for a in range(60 << sh, 140 << sh):
                qa = (a - b * sub_v) >> sh
                eps = np.where(0 < lo_s - qa, lo_s - qa, np.where(0 > hi_s - qa, hi_s - qa, 0))
                sp = int(eps.max() - eps.min())
                if sp < best[0]:
                    best = (sp, (a, b, int(eps.min()), int(eps.max())))
        spans.append(best)
    print(f"  4-seg linear (sh={sh}): {[s[0] for s in spans]} -> {[s[1] for s in spans]}")

# 4) CHECK EXACT ALGEBRAIC DEGREE OF R_0(v)[0..9] AND Q_0(v)[0..5]!
print("\n=== CHECK MINIMUM GF(2) DEGREE OF EACH BIT OF Q_0(v) AND R_0(v) ===")
# First pick a canonical Q_0(v) = round(32768/d) clamped to [Q_lo_6, Q_hi_6]
Q_mid = np.clip(np.round(32768.0 / ds).astype(np.int64), Q_lo_6, Q_hi_6)
R0_mid = (32768 - Q_mid * ds) & 1023

def anf_deg(vec):
    a = vec.copy().astype(np.uint8)
    for bit in range(7):
        step = 1 << bit
        for i in range(0, 128, 2 * step):
            a[i + step : i + 2 * step] ^= a[i : i + step]
    nz = np.flatnonzero(a)
    if len(nz) == 0:
        return 0, 0
    degs = [int(int(m).bit_count()) for m in nz]
    return max(degs), len(nz)

print("  Canonical Q_mid = round(32768/d):")
for b in range(6):
    deg, nterms = anf_deg((Q_mid >> b) & 1)
    print(f"    Q_0[{b}]: deg={deg}, ANF terms={nterms}")
for b in range(10):
    deg, nterms = anf_deg((R0_mid >> b) & 1)
    print(f"    R_0[{b}]: deg={deg}, ANF terms={nterms}")

# Check MINIMUM POSSIBLE GF(2) degree of Q_0[b] using don't-cares (where Q_lo_6[v] < Q_hi_6[v])!
print("\n=== CHECK MINIMUM POSSIBLE NAF / SIGNED-DIGIT WEIGHT OF Q_0(v) ===")
# Wait: for each v, what is the minimum NAF weight of Q in [Q_lo_6[v], Q_hi_6[v]]?
def naf_weight(n):
    w = 0
    while n > 0:
        if n & 1:
            z = 2 - (n & 3)
            n -= z
            w += 1
        n >>= 1
    return w

min_naf = [min(naf_weight(Q) for Q in range(int(Q_lo_6[v]), int(Q_hi_6[v]) + 1)) for v in range(128)]
print(f"  Per-v min NAF weight of Q_0(v): max={max(min_naf)}, mean={np.mean(min_naf):.2f}")

# Check: Can R_0(v) = (32768 - Q_0(v)*d) be made EVEN / divisible by 2 or 4 or 8?
for mod in (2, 4, 8):
    ok = sum(1 for v in range(128) if any(((32768 - Q * int(ds[v])) % mod) == 0 for Q in range(int(Q_lo_6[v]), int(Q_hi_6[v]) + 1)))
    print(f"  R_0(v) == 0 (mod {mod}) achievable for {ok}/128 values of v")
