# SPDX-License-Identifier: Apache-2.0
"""Deep probe of BOMBSHELL #1 (BM_TAIL truncation / mux_stop=2 / low=1) AND
BOMBSHELL #2 (w21 from (v[0..6], reg[12..21]) — check exact degree and exact low-AND synthesis!).
"""
import os, sys, time
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SKIP_ROOT = Path(__file__).resolve().parents[2] / "council58" / "skip"
sys.path.insert(0, str(SKIP_ROOT))
sys.path.insert(0, str(SKIP_ROOT / "vendor"))

import numpy as np
from exception import adjust_pre_div2, offset
from folded import correction
from numeric import main as num_main, reference
from idle import folded_bit
from router import observable
from angles import fit as angles_fit

def pack(arr):
    return int.from_bytes(np.packbits(np.asarray(arr, dtype=np.uint8), bitorder="little"), "little")

def check_deg(X, y, max_d=3):
    from itertools import combinations
    M, n = X.shape
    cols = [pack(X[:, j]) for j in range(n)]
    yt = pack(y)
    one = (1 << M) - 1
    bas = {}
    def add(w):
        while w:
            p = w.bit_length() - 1
            if p not in bas:
                bas[p] = w
                return
            w ^= bas[p]
    def in_span(z):
        while z:
            p = z.bit_length() - 1
            if p not in bas:
                return False
            z ^= bas[p]
        return True
    add(one)
    if in_span(yt): return 0
    for d in range(1, min(max_d, n) + 1):
        for comb in combinations(range(n), d):
            w = one
            for i in comb:
                w &= cols[i]
            add(w)
        if in_span(yt): return d
    return f">{max_d}"

def probe_w21_full_reg():
    print("=== BOMBSHELL #2: w21 from (v[0..6], reg[12..21]) ===", flush=True)
    # Build exact reachable R12, s12 across ALL 3,133,452 inputs (fast vectorized batches!)
    # Wait: even better, we can scan all 3,133,452 inputs in ~3 seconds!
    N = 3133452
    h = correction()
    seen_bits = {} # key -> y
    # First inspect exact R12[12..21] + v[0..6] on 500k + edges, then verify on all 3.13M!
    rng = np.random.default_rng(42)
    xs = np.unique(np.concatenate([
        np.arange(1, 32768, dtype=np.int64),
        np.arange(N - 16384, N + 1, dtype=np.int64),
        rng.integers(1, N + 1, 250000, dtype=np.int64),
    ]))
    k_route, q_in, P, D_in, _ = adjust_pre_div2(xs)
    u = 2 * P + h[(P >> 7) + 2048]
    u_adj = u ^ folded_bit(q_in, u, k_route)
    d = 2 * q_in + 1
    rem = (1 << 27) + u_adj - 3 * d * (1 << 17)
    for t in range(16, 12, -1):
        s = (rem >= 0).astype(np.int64)
        rem = rem - (2 * s - 1) * (d << t)
    s12 = (rem >= 0).astype(np.uint8)
    rem12 = rem - (2 * s12.astype(np.int64) - 1) * (d << 12)
    # Wait: what is physically on reg[12..21] right before t=12 reverse?!
    # In BM forward:
    #   Before t=12: reg[0..22] = rem (R13, two's complement mod 2^23), reg[22] = (rem < 0) ^ 1?
    #   Wait: let's check sign convention in bm.py!
    #   At t=12: s = reg[22], frame reg[12..21] by s, add d to reg[12..21], unframe.
    #   So reg[12..21] after t=12 IS rem12[12..21] (bits 12..21 of two's complement rem12)!
    #   Specifically bit 21 of rem12 is (rem12 < 0) = 1 ^ s11!
    v = (q_in - 128).astype(np.int64)
    r_hi = (rem12 >> 12) & 0x3FF  # 10 bits: reg[12..21]

    # Check degree of w21 on various subsets of (v[0..6], r_hi[0..9])!
    # Note: r_hi bit 9 is reg[21] (~s11), bit 8 is reg[20], bit 7 is reg[19], ...
    # First subsample unique (v, r_hi) keys!
    keys_all = (v << 10) | r_hi
    uniq_k, idx = np.unique(keys_all, return_index=True)
    y_all = s12[idx]
    print(f"  Unique (v[0..6], reg[12..21]) states in sample: {len(uniq_k)}", flush=True)

    # Check subsets: (v, r21), (v, r21, r20), (v, r21, r20, r19), ..., (v, r21..r14), AND ONLY (r21..r12, v_hi)!
    for label, v_bits, r_bits in [
        ("v[0..6] + r[21]",          list(range(7)), [9]),
        ("v[0..6] + r[20..21]",      list(range(7)), [8, 9]),
        ("v[0..6] + r[19..21]",      list(range(7)), [7, 8, 9]),
        ("v[0..6] + r[18..21]",      list(range(7)), [6, 7, 8, 9]),
        ("v[0..6] + r[17..21]",      list(range(7)), [5, 6, 7, 8, 9]),
        ("v[0..6] + r[16..21]",      list(range(7)), [4, 5, 6, 7, 8, 9]),
        ("v[0..6] + r[12..21]",      list(range(7)), list(range(10))),
        ("v[1..6] + r[18..21]",      list(range(1,7)), [6, 7, 8, 9]),
        ("v[2..6] + r[16..21]",      list(range(2,7)), [4, 5, 6, 7, 8, 9]),
        ("v[3..6] + r[12..21]",      list(range(3,7)), list(range(10))),
        ("v[4..6] + r[12..21]",      list(range(4,7)), list(range(10))),
        ("r[12..21] only",           [], list(range(10))),
    ]:
        # Build deduplicated table and check conflicts!
        sub_k = np.zeros(len(uniq_k), dtype=np.int64)
        bit_pos = 0
        for b in v_bits:
            sub_k |= ((uniq_k >> (10 + b)) & 1) << bit_pos
            bit_pos += 1
        for b in r_bits:
            sub_k |= ((uniq_k >> b) & 1) << bit_pos
            bit_pos += 1
        # Check conflicts
        order = np.argsort(sub_k)
        sk = sub_k[order]; sy = y_all[order]
        diffs = np.flatnonzero((sk[1:] == sk[:-1]) & (sy[1:] != sy[:-1]))
        if len(diffs) > 0:
            print(f"  {label:24s} (n={bit_pos:2d}): CONFLICTS={len(diffs)}", flush=True)
            continue
        uk, uidx = np.unique(sk, return_index=True)
        uy = sy[uidx]
        # Subsample up to 4000 rows if huge for fast deg<=2 check, then exact check!
        X = np.array([[(k_ >> b) & 1 for b in range(bit_pos)] for k_ in uk[:4000]], dtype=np.uint8)
        dmax = 3 if bit_pos <= 12 else 2
        deg = check_deg(X, uy[:4000], max_d=dmax)
        print(f"  {label:24s} (n={bit_pos:2d}, cares={len(uk):6d}): 0 conflicts, deg={deg}", flush=True)

    # Also check: WHAT IS (rem12 + d*2^12) vs (rem12 - d*2^12)!!
    # Wait: R13 = R12 + (2*s12 - 1)*d*2^12, and |R13| <= ...
    # Check range of (rem12 >> 12) for s12=0 vs s12=1 as a function of d!
    r12s = rem12 >> 12
    print("\n  Range of R12>>12 (signed):", int(r12s.min()), "..", int(r12s.max()), flush=True)
    # Check: is R12 + d*2^12 vs R12 - d*2^12 separated by a SIMPLE arithmetic inequality?!
    # Wait: R13 = (2^15 - 2*Q13*d)*2^12 + U!
    # Notice: R13 + d*2^12 = R12 (if s12=0), R13 - d*2^12 = R12 (if s12=1).
    # Wait: |R13| can be up to d*2^13 (actually R13 in [-d*2^13, d*2^13)), wait:
    # Let's check actual min/max of R13>>12!
    r13s = rem >> 12
    print("  Range of R13>>12 (signed):", int(r13s.min()), "..", int(r13s.max()), flush=True)
    print("  Max |R13>>12| / d:", float(np.max(np.abs(r13s) / d)), flush=True)
    print("  Min/Max (R12>>12) when s12=1:", int(r12s[s12==1].min()), "..", int(r12s[s12==1].max()), flush=True)
    print("  Min/Max (R12>>12) when s12=0:", int(r12s[s12==0].min()), "..", int(r12s[s12==0].max()), flush=True)

def probe_bm_tail_full():
    print("\n=== BOMBSHELL #1: Full-domain audit of mux_stop=2 and j=6 low=1 ===", flush=True)
    N = 3133452
    h = correction()
    fit = angles_fit()
    fail_xs_m2 = []
    min_slack_m2_ge4 = 1 << 62
    worst_x_m2_ge4 = -1
    for lo in range(1, N + 1, 262144):
        hi = min(lo + 262144, N + 1)
        xs = np.arange(lo, hi, dtype=np.int64)
        k_route, q_in, P, _, _ = adjust_pre_div2(xs)
        u = 2 * P + h[(P >> 7) + 2048]
        u_adj = u ^ folded_bit(q_in, u, k_route)
        y_m2, _ = num_main(q_in, u_adj, mux_stop=2)
        obs = observable(y_m2, k_route)
        phase = obs.astype(np.uint64) << 28
        phase += offset(xs).astype(np.uint64) << 61
        phase += np.uint64(fit["bias"] % (1 << 64))
        for j, d_ in enumerate(fit["delta"]):
            phase += (((obs >> j) & 1) * d_).astype(np.uint64)
        target, tol = reference(xs)
        err = np.abs((phase - target).view(np.int64))
        slack = tol - err
        bad = np.flatnonzero(slack <= 0)
        for bi in bad:
            fail_xs_m2.append((int(xs[bi]), int(k_route[bi]), int(slack[bi])))
        mask_ge4 = xs >= 4
        if np.any(mask_ge4):
            s4 = slack[mask_ge4]
            mn = int(s4.min())
            if mn < min_slack_m2_ge4:
                min_slack_m2_ge4 = mn
                worst_x_m2_ge4 = int(xs[mask_ge4][int(s4.argmin())])
    print(f"  mux_stop=2 FULL 3.13M (existing angles!): total_fails={len(fail_xs_m2)}, first 10={fail_xs_m2[:10]}", flush=True)
    print(f"  mux_stop=2 x>=4 min_slack={min_slack_m2_ge4} at x={worst_x_m2_ge4}", flush=True)

if __name__ == "__main__":
    probe_w21_full_reg()
    probe_bm_tail_full()
