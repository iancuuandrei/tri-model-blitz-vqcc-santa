import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\Users\Andrei\.t3\scratch\2026-12-28-aveam-noi-o-implementare-de-e2da9e8f")
F36 = ROOT / "architecture" / "chair" / "fusion36"
sys.path.insert(0, str(F36))
sys.path.insert(0, str(F36 / "vendor"))

import oracle, angles, idle, numeric, folded, router, exception
from vendor import imodel as M

def section(t):
    print(f"\n{'='*72}\n{t}\n{'='*72}", flush=True)

h_cor = folded.correction()

# 1. Design Q0(v) and r0(v) = 2^15 - Q0(v)*d for v in 0..127
section("1. CENTERED BM_12 MATHEMATICAL VERIFICATION (ALL 3,133,452 INPUTS)")
vs = np.arange(128, dtype=np.int64)
ds = 257 + 2 * vs
# Optimal nearest integer Q0(v) = floor((2^15 + d//2) / d)
Q0 = (32768 + ds // 2) // ds
r0 = 32768 - Q0 * ds
print(f"Q0(v) range: [{Q0.min()}, {Q0.max()}], Q0[0]={Q0[0]}, Q0[1]={Q0[1]}, Q0[127]={Q0[127]}")
print(f"r0(v) range: [{r0.min()}, {r0.max()}]")
# Check if Q0[0] can be 127 (so Q0 in [64, 127], strictly 6 bits!)
Q0_6b = np.minimum(Q0, 127)
r0_6b = 32768 - Q0_6b * ds
print(f"If Q0[0]=127: r0_6b[0]={r0_6b[0]} (d[0]=257, need |r0*4096 + U| < 257*4096 = 1,052,672)")

# Full-domain verification in batches!
N = 3133452
max_ratio_opt = 0.0
max_ratio_6b = 0.0
u_range_v0 = [10**9, -10**9]
mismatches_y19 = 0
mismatches_yhi = 0
mismatches_r = 0
mismatches_6b = 0
# Also check exact care-state counts for END recode/restore!
care_end_v01 = set() # (y25[18..24], v[0..1]) -> (v[2..6], s12)
care_end_v0 = set()  # (y25[17..24], v[0]) -> (v[1..6], s12)
conf_v01 = 0
conf_v0 = 0
map_v01 = {}
map_v0 = {}

for s in range(1, N + 1, 262144):
    xs = np.arange(s, min(s + 262144, N + 1), dtype=np.int64)
    k, q, P, _, _ = exception.adjust_pre_div2(xs)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    u_adj = u ^ idle.folded_bit(q, u, k)
    y_ref, r_ref = numeric.main(q, u_adj)
    v = q - 128
    d = 2 * q + 1

    m0 = v == 0
    if np.any(m0):
        u_range_v0[0] = min(u_range_v0[0], int(u_adj[m0].min()))
        u_range_v0[1] = max(u_range_v0[1], int(u_adj[m0].max()))

    # Check |R12| < 2^12 * d
    R12 = (r0[v] << 12) + u_adj
    ratio = np.max(np.abs(R12) / (4096.0 * d))
    max_ratio_opt = max(max_ratio_opt, float(ratio))
    # Also check R12 in [-2^21, 2^21 - 1] (22-bit signed!)
    assert R12.min() >= -(1 << 21) and R12.max() < (1 << 21)

    R12_6b = (r0_6b[v] << 12) + u_adj
    max_ratio_6b = max(max_ratio_6b, float(np.max(np.abs(R12_6b) / (4096.0 * d))))

    # Run non-restoring BM from t = 11 down to 0, starting at R12!
    rem = R12.copy()
    s12 = (rem >= 0).astype(np.int64)
    q_low = s12.copy()
    for t in range(11, -1, -1):
        st = (rem >= 0).astype(np.int64)
        rem = rem - (2 * st - 1) * (d << t)
        if t < 11:
            q_low = (q_low << 1) | st
    # Wait: let's track all 12 signs t=11..0 + final sign of rem!
    # Wait: in numeric.main, h = v // (2*d), rem_after_t0 = v - (2*h+1)*d, y_pre_tail = 2*h + (rem >= 0)!
    # After 12 steps t=11..0, rem = R12 - sum_{t=0}^{11} (2*st - 1) * d * 2^t
    # = (2^27 + u_adj) - (Q0*2^12 + sum (2*st-1)*2^t)*d
    # Notice sum_{t=0}^{11} (2*st-1)*2^t = 2*(q_12bit) - 4095!
    # Let's recompute q_12bit cleanly:
    rem = R12.copy()
    q12 = np.zeros_like(rem)
    for t in range(11, -1, -1):
        st = (rem >= 0).astype(np.int64)
        q12 = (q12 << 1) | st
        rem = rem - (2 * st - 1) * (d << t)
    s0_final = (rem >= 0).astype(np.int64)
    # Then 2*h + 1 = Q0*4096 + 2*q12 - 4095 -> h = (Q0 - 1)*2048 + q12!
    # So y_pre_tail = 2*h + s0_final = (Q0 - 1)*4096 + 2*q12 + s0_final!
    # Wait: q12 is 12 bits (0..4095), so 2*q12 + s0_final is 13 bits (0..8191)!
    # With 7 tail bits (y_tail in 0..127), total y = (Q0 - 1)*2^19 + (2*q12 + s0_final)*2^7 + y_tail!
    # Wait: (2*q12 + s0_final)*2^7 + y_tail is 20 bits! Its top bit (bit 19) is q12 >> 11 = s12!
    # Run BM_TAIL!
    y_tail = np.zeros_like(rem)
    for i in range(1, 8):
        si = (rem < 0).astype(np.int64)
        if i == 2:
            ref = si
        a = (d >> (i - 1)) & 1
        b = (d >> max(0, i - 2)) & 1
        ci = si if i == 1 else (1 - si if i == 2 else (np.where(si == ref, b, a) if i <= 3 else (a if i <= 6 else (d >> 7) & 1)))
        p = int(i == 7)
        rem -= (1 - 2 * si) * (((d >> (i + p)) + ci) << p)
        rem = M._wrap(rem, 10 - i)
        y_tail = (y_tail << 1) | (rem >= 0).astype(np.int64)

    y_rel20 = (((q12 << 1) | s0_final) << 7) | y_tail
    y25_ref = y_ref & ((1 << 25) - 1)
    mismatches_y19 += int(np.sum((y_rel20 & ((1 << 19) - 1)) != (y25_ref & ((1 << 19) - 1))))
    y_hi_pred = ((Q0[v] - 1) + (y_rel20 >> 19)) & 63
    mismatches_yhi += int(np.sum(y_hi_pred != (y25_ref >> 19)))
    mismatches_r += int(np.sum(rem != r_ref))

    # Check 6-bit Q0 (Q0[0]=127) too!
    if np.any(m0):
        rem6 = R12_6b[m0].copy()
        d0 = d[m0]
        q12_6 = np.zeros_like(rem6)
        for t in range(11, -1, -1):
            st = (rem6 >= 0).astype(np.int64)
            q12_6 = (q12_6 << 1) | st
            rem6 = rem6 - (2 * st - 1) * (d0 << t)
        # check against y_ref >> 7
        y_pre_6 = ((Q0_6b[0] - 1) << 12) + (q12_6 << 1) + (rem6 >= 0).astype(np.int64)
        mismatches_6b += int(np.sum(y_pre_6 != (y_ref[m0] >> 7)))

    # Check full-domain 0-conflict maps for END recode/restore!
    keys1 = ((y25_ref >> 18) << 2) | (v & 3)
    vals1 = ((v >> 2) << 1) | (y_rel20 >> 19)
    uk1, idx1 = np.unique(keys1, return_index=True)
    # Wait: check all elements for conflicts via sort
    for k_arr, v_arr, mp, name in [(keys1, vals1, map_v01, "v01"),
                                   (((y25_ref >> 17) << 1) | (v & 1), ((v >> 1) << 1) | (y_rel20 >> 19), map_v0, "v0")]:
        pairs = np.unique((k_arr << 8) | v_arr)
        for pr in pairs:
            kk = int(pr >> 8)
            vv = int(pr & 255)
            if kk in mp and mp[kk] != vv:
                if name == "v01": conf_v01 += 1
                else: conf_v0 += 1
            else:
                mp[kk] = vv

print(f"ALL 3,133,452 INPUTS VERIFIED:")
print(f"  max |R12| / (2^12 * d) [optimal Q0]: {max_ratio_opt:.6f} (< 1.0!)")
print(f"  max |R12| / (2^12 * d) [6-bit Q0]:   {max_ratio_6b:.6f} (v=0 U range: {u_range_v0})")
print(f"  mismatches y25[0..18]:  {mismatches_y19}")
print(f"  mismatches y25[19..24]: {mismatches_yhi}")
print(f"  mismatches r:           {mismatches_r}")
print(f"  mismatches 6-bit Q0:    {mismatches_6b}")
print(f"  END map (y25[18..24], v[0..1]) -> (v[2..6], s12): {len(map_v01)} care states, {conf_v01} conflicts")
print(f"  END map (y25[17..24], v[0])    -> (v[1..6], s12): {len(map_v0)} care states, {conf_v0} conflicts")

# 2. Analyze Boolean complexity (ANF degree, term count, support) of Q0(v) and r0(v)!
section("2. BOOLEAN STRUCTURE OF Q0(v) AND r0(v) ON 7-BIT v[0..6]")
def anf(truth_bits, n):
    """Mobius transform over GF(2)^n."""
    f = truth_bits.copy() & 1
    for i in range(n):
        step = 1 << i
        for j in range(0, 1 << n, 2 * step):
            f[j + step : j + 2 * step] ^= f[j : j + step]
    degs = [bin(m).count("1") for m in range(1 << n) if f[m]]
    return max(degs) if degs else 0, len(degs), f

print("Q0_6b(v) - 64 (6 bits, v in 0..127):")
for b in range(6):
    tb = ((Q0_6b - 64) >> b) & 1
    dmax, nterms, _ = anf(tb, 7)
    print(f"  Q0[{b}]: deg={dmax}, anf_terms={nterms:3d}, ones={int(tb.sum()):3d}/128")

print("\nCompare Q0_opt(v) (7 bits, Q0[0]=128):")
for b in range(7):
    tb = (Q0 >> b) & 1
    dmax, nterms, _ = anf(tb, 7)
    print(f"  Q0_opt[{b}]: deg={dmax}, anf_terms={nterms:3d}, ones={int(tb.sum()):3d}/128")

print("\nr0_6b(v) & 1023 (10-bit two's complement of 2^15 - Q0_6b * d):")
r0_u10 = r0_6b & 1023
for b in range(10):
    tb = (r0_u10 >> b) & 1
    dmax, nterms, _ = anf(tb, 7)
    print(f"  r0[{b}]: deg={dmax}, anf_terms={nterms:3d}, ones={int(tb.sum()):3d}/128")

# WAIT A SECOND! Check if we DON'T use nearest integer Q0(v), what if we pick ANY valid Q0(v)
# such that |2^15 - Q0(v)*d| + 128 < d (i.e. |2^15 - Q0(v)*d| <= d - 129) to MINIMIZE Boolean complexity of Q0(v)!!
section("3. FREEDOM IN Q0(v)!! HOW MANY VALID CHOICES DOES EACH v HAVE?!")
lo_q = np.ceil((32768 - (ds - 129)) / ds).astype(np.int64)
hi_q = np.floor((32768 + (ds - 129)) / ds).astype(np.int64)
choices = hi_q - lo_q + 1
print(f"Valid Q0(v) interval sizes across v=0..127: min={choices.min()}, max={choices.max()}")
print(f"  count with 1 choice: {int(np.sum(choices==1))}, 2 choices: {int(np.sum(choices==2))}")
print("  v with only 1 choice:", vs[choices == 1].tolist())
# WAIT! Check ACTUAL reachable U range per v across all 3,133,452 inputs!
u_min_v = np.full(128, 10**9, dtype=np.int64)
u_max_v = np.full(128, -10**9, dtype=np.int64)
for s in range(1, N + 1, 262144):
    xs = np.arange(s, min(s + 262144, N + 1), dtype=np.int64)
    k, q, P, _, _ = exception.adjust_pre_div2(xs)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    u_adj = u ^ idle.folded_bit(q, u, k)
    v = q - 128
    np.minimum.at(u_min_v, v, u_adj)
    np.maximum.at(u_max_v, v, u_adj)

# Exact valid Q0(v) given ACTUAL reachable [u_min_v, u_max_v]!
# Need: -4096*d < (32768 - Q*d)*4096 + u_min  AND  (32768 - Q*d)*4096 + u_max < 4096*d
# => Q*d*4096 < 2^27 + u_min + 4096*d - 1  AND  Q*d*4096 > 2^27 + u_max - 4096*d
# Actually strictly: -4096*d <= R12 < 4096*d (two's complement non-restoring allows -4096*d!)
lo_act = ((1 << 27) + u_max_v - 4096 * ds) // (4096 * ds) + 1
hi_act = ((1 << 27) + u_min_v + 4096 * ds - 1) // (4096 * ds)
# Also enforce |R12| < 2^21 (22-bit signed!)
lo_22 = ((1 << 27) + u_max_v - (1 << 21)) // (4096 * ds) + 1
hi_22 = ((1 << 27) + u_min_v + (1 << 21) - 1) // (4096 * ds)
lo_act = np.maximum(lo_act, lo_22)
hi_act = np.minimum(hi_act, hi_22)
ch_act = hi_act - lo_act + 1
print(f"\nUsing ACTUAL reachable U range per v (u_min={u_min_v.min()}, u_max={u_max_v.max()}):")
print(f"  Valid Q0(v) interval sizes: min={ch_act.min()}, max={ch_act.max()}, sum={ch_act.sum()}")
print(f"  count with 1 choice: {int(np.sum(ch_act==1))}, 2 choices: {int(np.sum(ch_act==2))}, 3 choices: {int(np.sum(ch_act==3))}")
print("  v with 1 choice:", vs[ch_act == 1].tolist())
# CHECK IF AN EVEN-ONLY OR ODD-ONLY Q0(v) EXISTS!
can_all_even = bool(np.all((lo_act % 2 == 0) | (lo_act + 1 <= hi_act)))
can_all_odd = bool(np.all((lo_act % 2 == 1) | (lo_act + 1 <= hi_act)))
print(f"  Can ALL Q0(v) be EVEN (5 bits!!)? {can_all_even}")
print(f"  Can ALL Q0(v) be ODD  (5 bits!!)? {can_all_odd}")
if not can_all_even:
    bad_e = vs[~((lo_act % 2 == 0) | (lo_act + 1 <= hi_act))]
    print(f"    v failing all-even ({len(bad_e)}): {bad_e.tolist()} with Q={lo_act[bad_e].tolist()}")
if not can_all_odd:
    bad_o = vs[~((lo_act % 2 == 1) | (lo_act + 1 <= hi_act))]
    print(f"    v failing all-odd ({len(bad_o)}): {bad_o.tolist()} with Q={lo_act[bad_o].tolist()}")

# Check if a PIECEWISE-LINEAR or LOW-DEGREE Q0(v) lies inside [lo_act, hi_act]!
# Print lo_act, hi_act for all v=0..127 (compact)
# Check how many bits of v Q0(v) really needs! E.g. does Q0(v) depend on v[0]?
print("\nCan Q0(v) ignore low bits of v (i.e. Q0 depends only on v >> k)?")
for kdrop in range(1, 5):
    blk = 1 << kdrop
    ok = True
    for g in range(0, 128, blk):
        if lo_act[g:g+blk].max() > hi_act[g:g+blk].min():
            ok = False
            break
    print(f"  Ignore v[0..{kdrop-1}] ({7-kdrop}-bit input to Q0): feasible? {ok}")
    if not ok:
        bad = [g for g in range(0, 128, blk) if lo_act[g:g+blk].max() > hi_act[g:g+blk].min()]
        print(f"    failing groups ({len(bad)}): {bad[:12]}")

# Check: CAN Q0(v) BE COMPUTED FROM JUST v[1..6] (6 bits) OR v[2..6] (5 bits) WITH ONE CORRECTION?
# Even better: check min GF(2) degree of each bit of Q0(v) allowed by [lo_act, hi_act]!
# First check greedy even / greedy odd / greedy round-to-multiple-of-2 / 4!
for label, q_cand in [
    ("Q0_even_prefer", np.where(lo_act % 2 == 0, lo_act, np.minimum(lo_act + 1, hi_act))),
    ("Q0_odd_prefer",  np.where(lo_act % 2 == 1, lo_act, np.minimum(lo_act + 1, hi_act))),
    ("Q0_lo", lo_act),
    ("Q0_hi", hi_act),
]:
    print(f"\n  {label} (range [{q_cand.min()}, {q_cand.max()}], even={int(np.sum(q_cand%2==0))}, odd={int(np.sum(q_cand%2==1))}):")
    degs = []
    for b in range(7):
        dm, nt, _ = anf((q_cand >> b) & 1, 7)
        degs.append((b, dm, nt))
    print("   ", degs)
