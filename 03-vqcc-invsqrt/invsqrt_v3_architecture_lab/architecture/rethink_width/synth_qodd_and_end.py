import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, json
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(r"C:\Users\Andrei\.t3\scratch\2026-12-28-aveam-noi-o-implementare-de-e2da9e8f")
F36 = ROOT / "architecture" / "chair" / "fusion36"
sys.path.insert(0, str(F36))
sys.path.insert(0, str(F36 / "vendor"))

import oracle, angles, idle, numeric, folded, router, exception
import invsqrt_fc_narrow as NW
import build as f36_build

def section(t):
    print(f"\n{'='*72}\n{t}\n{'='*72}", flush=True)

h_cor = folded.correction()
N = 3133452
vs = np.arange(128, dtype=np.int64)
ds = 257 + 2 * vs

# 1. Compute exact reachable [u_min, u_max] per v across all 3,133,452 inputs
section("1. PIECEWISE-LINEAR 6-BIT Q0(v) IN [64..127] (ZERO U-DEPENDENCE!)")
u_min = np.full(128, 10**9, dtype=np.int64)
u_max = np.full(128, -10**9, dtype=np.int64)
for s in range(1, N + 1, 262144):
    xs = np.arange(s, min(s + 262144, N + 1), dtype=np.int64)
    k, q, P, _, _ = exception.adjust_pre_div2(xs)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    u_adj = u ^ idle.folded_bit(q, u, k)
    v = q - 128
    np.minimum.at(u_min, v, u_adj)
    np.maximum.at(u_max, v, u_adj)

Q_lo = np.zeros(128, dtype=np.int64)
Q_hi = np.zeros(128, dtype=np.int64)
for v in range(128):
    d = int(ds[v])
    opts = [Q for Q in range(64, 128)
            if (1<<27)+int(u_min[v])-Q*4096*d >= max(-4096*d, -(1<<21))
            and (1<<27)+int(u_max[v])-Q*4096*d < min(4096*d, 1<<21)]
    assert opts, f"no valid Q for v={v}"
    Q_lo[v], Q_hi[v] = min(opts), max(opts)

for nseg in (2, 4, 8):
    w = 128 // nseg
    seg_sols = []
    ok_all = True
    for seg in range(nseg):
        v0 = seg * w
        found = None
        for sh in (0, 1, 2, 3, 4):
            for sl in range(0, 1 << (sh + 1)):
                a_min = max((int(Q_lo[v0 + vl]) << sh) + sl * vl for vl in range(w))
                a_max = min(((int(Q_hi[v0 + vl]) + 1) << sh) - 1 + sl * vl for vl in range(w))
                if a_min <= a_max:
                    found = (sh, sl, a_min, a_max)
                    break
            if found: break
        if not found: ok_all = False
        seg_sols.append(found)
    print(f"Piecewise-linear 6-bit Q0(v) with {nseg} segments: feasible={ok_all}")
    if ok_all:
        for seg, sol in enumerate(seg_sols):
            print(f"  seg {seg} (v={seg*w:3d}..{(seg+1)*w-1:3d}): shift={sol[0]}, slope=-{sol[1]}/{1<<sol[0]}, a in [{sol[2]},{sol[3]}]")

# Also check power-of-two / 2-term slopes (sl in {0, 1, 2, 3, 4, 5, 6, 8}) on 4 and 8 segments!
# Check the 4-segment exact formula if feasible:
print("\nExact 4-segment formula check:")
for nseg in (4, 8):
    w = 128 // nseg
    sols = []
    ok = True
    for seg in range(nseg):
        v0 = seg * w
        found = None
        for sh in (0, 1, 2, 3):
            for sl in (1, 2, 3, 4, 5, 6, 7, 8):
                a_min = max((int(Q_lo[v0 + vl]) << sh) + sl * vl for vl in range(w))
                a_max = min(((int(Q_hi[v0 + vl]) + 1) << sh) - 1 + sl * vl for vl in range(w))
                if a_min <= a_max:
                    found = (sh, sl, a_min, a_max)
                    break
            if found: break
        if not found: ok = False
        sols.append(found)
    print(f"  nseg={nseg}, max shift=3: feasible={ok}")
    if ok:
        # Build Q_pwl(v) and verify!
        Q_pwl = np.zeros(128, dtype=np.int64)
        for seg, (sh, sl, amin, amax) in enumerate(sols):
            a = amin
            for vl in range(w):
                Q_pwl[seg * w + vl] = (a - sl * vl) >> sh
        assert np.all((Q_pwl >= Q_lo) & (Q_pwl <= Q_hi))
        print(f"  VERIFIED Q_pwl in [Q_lo, Q_hi] for all 128 v! Q_pwl range [{Q_pwl.min()}, {Q_pwl.max()}]")
        for seg, (sh, sl, amin, amax) in enumerate(sols):
            print(f"    seg {seg}: Q = ({amin} - {sl}*v_lo) >> {sh}  (range a=[{amin},{amax}])")

# 2. Check END/unscale WITHOUT v[2] (33 live) AND WITHOUT v[1..2] (32 live)!
section("2. END/UNSCALE COMPATIBILITY WITH 33-LIVE (NO v[2]) AND 32-LIVE (NO v[1..2])")
x255 = np.arange(1, 256, dtype=np.int64)
k_e, q_e, P_e, D_e, k_orig = exception.adjust_pre_div2(x255)
u_e = 2 * P_e + h_cor[(P_e >> 7) + 2048]
y_e, r_e = idle.adjusted(q_e, u_e, k_e)
v_e = q_e - 128
from rare import cols
from class_opt import one_product
for label, v_bits_keep in [("Control (v[0..2], 34 live)", 3), ("Drop v[2] (v[0..1], 33 live)", 2), ("Drop v[1..2] (v[0], 32 live)", 1)]:
    post = cols(y_e, 25) + cols(v_e, v_bits_keep) + cols(r_e, 2)
    # Check distinctness on x=1..255
    keys = np.zeros(len(x255), dtype=np.int64)
    for bi, col in enumerate(post):
        keys |= (col.astype(np.int64) << bi)
    n_uniq = len(np.unique(keys))
    p9 = one_product([w[:63] for w in post], (k_e[:63] != 9).astype(int))
    print(f"  {label:32s}: {len(post)} signal bits, {n_uniq}/255 distinct, p9 1-prod found={p9 is not None}")

# 3. Check Q34 / Q35 / Q36 carry-bank costs across ALL fusion36 stages!
section("3. EXACT Q34 vs Q35 vs Q36 CARRY-BANK COST MODEL FOR ALL STAGES")
cfg = oracle.config("root")
cfg.setdefault("complement", False)
c, data = f36_build.make(cfg, "root")
by_stage = defaultdict(list)
for row in data["rows"]:
    st, tgt, src, cin, ff, Cr, ft, rt = row
    n = len(tgt)
    L = max(0, n - 2 - NW.free_prefix(src, n, cin))
    by_stage[st].append((n, L, ff, Cr, ft, rt))

def best_rev_cost(L, C):
    if L == 0: return 0.0
    p = NW.plan(L, C)
    if p[0] is not None:
        return p[1]
    if C == 2 and L <= 7:
        return {5: 8.125, 6: 10.125, 7: 12.125}.get(L, 999.0)
    if C == 4 and L == 11: return 16.0
    if C == 4 and L == 12: return 17.5
    if C == 3 and L == 11: return 22.0 # hybrid/cuccaro!
    if C == 3 and L == 12: return 24.0
    if C == 2 and L >= 8: return 2 * L + 1.0
    return 2 * L + 2.0

for st in ("DIV1", "DIV2", "FIVE", "BM", "BM_TAIL"):
    rows = by_stage[st]
    d36p1 = d35 = d34 = 0.0
    actual_rt = sum(r[5] for r in rows)
    for (n, L, ff, Cr, ft, rt) in rows:
        base = best_rev_cost(L, Cr)
        d36p1 += (best_rev_cost(L, Cr + 1) - base)
        d35   += (best_rev_cost(L, Cr - 1) - base)
        d34   += (best_rev_cost(L, Cr - 2) - base)
    print(f"  {st:8s} ({len(rows):2d} rows, actual rev={actual_rt:6.2f}): Δ(C+1)={d36p1:+6.2f} T, Δ(C-1)={d35:+6.2f} T, Δ(C-2)={d34:+6.2f} T")
    if st in ("BM", "BM_TAIL"):
        # Note: fusion36 uses _roll5_two_clean/NW at C=3: actual BM row is 10.25 (vs NW.plan 10.5)!
        # Check exact diff vs actual!
        print(f"    rows (n,L,C_rev,fwd,rev): {[(n,L,Cr,ft,rt) for n,L,ff,Cr,ft,rt in rows[:4]]} ...")

# 4. CHECK IDLE.PY (folded_bit) WHEN BM_HEAD (t=16..13) AND t=12 ARE REMOVED!
section("4. CHECK IDLE.PY MARGIN USING ONLY POST-11..POST-2 + SEED + V + K TAPS")
# Wait: what is the margin if we drop init/orient16..14/post16..12 from idle.TAPS?
rng = np.random.default_rng(19)
xs_s = np.unique(np.concatenate([
    np.arange(1, 32768, dtype=np.int64),
    np.array(angles.WITNESS, dtype=np.int64),
    rng.integers(32768, N + 1, 100000, dtype=np.int64),
]))
k_s, q_s, P_s, _, _ = exception.adjust_pre_div2(xs_s)
u_s = 2 * P_s + h_cor[(P_s >> 7) + 2048]
ta_s, to_s = numeric.reference(xs_s)
off_s = exception.offset(xs_s).astype(np.uint64) << 61

# Check raw u (NO idle taps at all) vs ONLY seed+v+k+post11..post2 vs full idle!
def eval_fb(u_use, label):
    y_t, _ = numeric.main(q_s, u_use)
    w_t = router.observable(y_t, k_s)
    e_t = ((w_t.astype(np.uint64) << 28) + off_s - ta_s).view(np.int64) + cfg["bias"] + ((w_t[:, None] >> np.arange(33)) & 1) @ np.array(cfg["delta"], dtype=np.int64)
    sl = to_s - np.abs(e_t)
    print(f"  {label:42s}: min_slack={int(sl.min()):12d}, fails={int((sl<=0).sum()):4d}, worst_x={int(xs_s[np.argmin(sl)])}")

eval_fb(u_s ^ idle.folded_bit(q_s, u_s, k_s), "Control fusion36 (full idle.TAPS)")
eval_fb(u_s, "No idle taps at all (raw u)")
# Check if we keep ONLY taps in {const, seed, v, k, post11..post2} (all exist in Centered BM_12!)
# Even better: check if Q_0(v) + U[12..19] + post11..post2 can replicate or beat fusion36!
# First test just truncating idle.TAPS to keys available in BM_12:
def fb_bm12_only(q_a, u_a, k_a):
    d = 2 * q_a + 1
    out = np.zeros_like(u_a)
    for key, arr in [("const", 1), ("seed", u_a), ("v", q_a), ("k", np.minimum(k_a, 7))]:
        for i in idle.TAPS.get(key, ()):
            out ^= (arr >> i) & 1
    rem = (1 << 27) + u_a - 3 * d * (1 << 17)
    for t in (16, 15, 14):
        s = (rem >= 0).astype(np.int64)
        rem = rem - (2 * s - 1) * (d << t)
    for t in range(13, 0, -1):
        rem = rem - np.where(rem < 0, -d, d) * (1 << t)
        if t <= 11:
            for i in idle.TAPS.get("post" + str(t), ()):
                out ^= (rem >> i) & 1
    return out

eval_fb(u_s ^ fb_bm12_only(q_s, u_s, k_s), "Truncated old TAPS (no re-optimization)")
