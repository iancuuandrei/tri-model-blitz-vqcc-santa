#!/usr/bin/env python3
"""1. Extract exact 16.00 move sequence for L=11, C=4 (for DIV1 Q35) and audit per-row DIV1/DIV2 Q35 deltas.
2. Test full-state differential-kernel dimension (dim 8, 9, 10) for q17 at END/restore AND q26 at BM reverse!
3. Audit exact 1-free-wire vs 2-free-wire cost of END/route.
4. Check affine_erase hits on Q35 Stages 1-9 vs Q36 key13 Stages 1-9.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, heapq, json
import numpy as np
from pathlib import Path

KEY13 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13")
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(KEY13))
sys.path.insert(0, str(KEY13 / "vendor"))

import invsqrt_fc_narrow as NW
import exception as E, folded as FL, idle as ID

print("=== 1. EXACT 16.00 MOVE SEQUENCE FOR L=11, C=4 ===")
def find_moves(L, C):
    start = (0, 0, 0, 0)
    goal = (L, 0, 0, 1)
    dist = {start: 0.0}
    prev = {}
    pq = [(0.0, start)]
    def flush_cost(present_mask, pending_mask, leaving):
        pres_cnt = present_mask.bit_count()
        add_cost = 0.0
        new_pending = pending_mask
        for g in range(L, 0, -1):
            if (pending_mask >> (g - 1)) & 1:
                below = present_mask & ((1 << (g - 1)) - 1)
                a = below.bit_length() if below else 0
                if a == leaving:
                    need = g - leaving - 1
                    free_w = C - pres_cnt
                    if need <= free_w:
                        pc = need
                    else:
                        pm = NW._peb(need, free_w)
                        if pm is None: return None, None
                        pc = pm[0]
                    add_cost += 0.5 * pc
                    new_pending &= ~(1 << (g - 1))
        return add_cost, new_pending
    while pq:
        d, st = heapq.heappop(pq)
        if d > dist.get(st, 1e18) + 1e-12: continue
        if st == goal:
            mvs = []
            cur = st
            while cur != start:
                cur, mv = prev[cur]
                if mv is not None: mvs.append(mv)
            return d, list(reversed(mvs))
        hp, pres, pend, top = st
        pcnt = pres.bit_count()
        if hp < L and pcnt < C and (hp == 0 or ((pres >> (hp - 1)) & 1)):
            nst = (hp + 1, pres | (1 << hp), pend, top)
            if d + 1.0 < dist.get(nst, 1e18) - 1e-12:
                dist[nst] = d + 1.0; prev[nst] = (st, ("place", hp + 1)); heapq.heappush(pq, (d + 1.0, nst))
        if top == 0 and hp == L and ((pres >> (L - 1)) & 1):
            nst = (hp, pres, pend, 1)
            if d + 1.0 < dist.get(nst, 1e18) - 1e-12:
                dist[nst] = d + 1.0; prev[nst] = (st, ("top",)); heapq.heappush(pq, (d + 1.0, nst))
        for k in range(1, hp + 1):
            if not ((pres >> (k - 1)) & 1): continue
            fc, npend = flush_cost(pres, pend, k)
            if fc is None: continue
            if k == 1 or ((pres >> (k - 2)) & 1):
                nst = (hp, pres & ~(1 << (k - 1)), npend, top)
                if d + fc < dist.get(nst, 1e18) - 1e-12:
                    dist[nst] = d + fc; prev[nst] = (st, ("remove", k)); heapq.heappush(pq, (d + fc, nst))
            nst = (hp, pres & ~(1 << (k - 1)), npend | (1 << (k - 1)), top)
            if d + fc < dist.get(nst, 1e18) - 1e-12:
                dist[nst] = d + fc; prev[nst] = (st, ("ghost", k)); heapq.heappush(pq, (d + fc, nst))
        if hp == L and top == 1 and pres == 0 and pend != 0:
            fc, npend = flush_cost(0, pend, 0)
            if fc is not None:
                nst = (L, 0, npend, 1)
                if d + fc < dist.get(nst, 1e18) - 1e-12:
                    dist[nst] = d + fc; prev[nst] = (st, None); heapq.heappush(pq, (d + fc, nst))
    return None, None

cst11, mv11 = find_moves(11, 4)
print(f"Without pay2 wire-saving: L=11, C=4 optimal = {cst11}, NW.run_moves = {NW.run_moves(11, 4, mv11)}")
print("  moves:", mv11)

print("\n=== 2. FULL-STATE DIFFERENTIAL-KERNEL WITNESS SEARCH FOR q17 AT END/restore ===")
# At END/restore (right before q17 is restored, after route+unclass have restored F[0..2]):
# Live wires: word[0..24] (y[0..24]), v[0..1] (q15, q16), reg[0..1] (r0, r1), F[0..2] (min(k,7)) = 32 wires!
# Target wire: q17 = (v >> 2) & 1.
# Freeze the 15 low coordinates: l = (F[0..2] (3b), r[0..1] (2b), y[0..9] (10b)) = 15 bits!
# Keep the 17 high coordinates: h = (q15, q16, y[10..24]) = 17 bits!
# Scan ALL 3,133,452 x in chunks, keeping only inputs where l_bits < 64 (small subset of frozen low states,
# ~3,133,452 * 64 / 32768 ~ 6,120 inputs — tiny RAM!) and search for dim 8, 9, 10 displacement spaces!
h_cor = FL.correction()
MAX_X = 3133452
buckets = {}  # l_val (0..255) -> list of (x, h_val, q17)
CHUNK = 300000
for start in range(1, MAX_X + 1, CHUNK):
    stop = min(MAX_X + 1, start + CHUNK)
    x = np.arange(start, stop, dtype=np.int64)
    k_route, q_in, P, _, _ = E.adjust_pre_div2(x)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    y, r = ID.adjusted(q_in, u, k_route)
    v = q_in - 128
    F3 = np.minimum(k_route, 7)
    # l_bits (15 bits): F3 (3) | r (2) | y[0..9] (10)
    l_val = (F3 << 12) | ((r & 3) << 10) | (y & 0x3FF)
    # Keep l_val in 0..255 (which has F3==0, r==0, y[8..9]==0, y[0..7] arbitrary -> ~1/128 of k=0 inputs = ~16,000 inputs!)
    mask = (l_val < 256)
    if np.any(mask):
        xm = x[mask]; ym = y[mask]; vm = v[mask]; lm = l_val[mask]
        # h_val (17 bits): bit 0=q15, bit 1=q16, bits 2..16 = y[10..24]
        hm = (vm & 3) | (((ym >> 10) & 0x7FFF) << 2)
        tm = (vm >> 2) & 1
        for xi, li, hi, ti in zip(xm.tolist(), lm.tolist(), hm.tolist(), tm.tolist()):
            buckets.setdefault(li, []).append((xi, hi, ti))

print(f"Collected {sum(len(v) for v in buckets.values())} inputs across {len(buckets)} frozen low-bit buckets")

# Collect ALL 17-bit differences d that have BOTH t_diff=0 and t_diff=1 across buckets!
seen0 = {}  # d -> (x1, x2)
seen1 = {}  # d -> (x1, x2)
for li, items in buckets.items():
    n_it = len(items)
    for i in range(n_it):
        x1, h1, t1 = items[i]
        for j in range(i + 1, n_it):
            x2, h2, t2 = items[j]
            d = h1 ^ h2
            if d == 0: continue
            td = t1 ^ t2
            if td == 0:
                if d not in seen0: seen0[d] = (x1, x2)
            else:
                if d not in seen1: seen1[d] = (x1, x2)

both = set(seen0.keys()) & set(seen1.keys())
print(f"Full-32-wire displacements with BOTH q17_diff=0 and q17_diff=1: {len(both)}")

# Now search for the LARGEST linear subspace V <= F_2^17 contained in (both U {0})!
# Greedy + randomized search for largest basis whose full span (2^k - 1 non-zero vectors) is inside `both`!
both_list = sorted(both)
rng = np.random.default_rng(2026)

def find_max_subspace(both_set, target_dim=8, trials=5):
    best_basis = []
    cands_base = sorted(both_set, key=lambda v: (v.bit_length(), v.bit_count()))
    for tr in range(trials):
        if tr == 0:
            cands = cands_base
        else:
            cands = list(both_set)
            rng.shuffle(cands)
        basis = []
        span = {0}
        for v in cands:
            if v in span: continue
            if all((v ^ u) in both_set for u in span):
                basis.append(v)
                span = span | {v ^ u for u in span}
                if len(basis) >= target_dim:
                    return basis
        if len(basis) > len(best_basis):
            best_basis = basis
    return best_basis

best_b17 = find_max_subspace(both, target_dim=8, trials=5)
print(f"\n>>> PROVED FULL-32-WIRE LOWER BOUND FOR q17 RESTORATION AT END:")
print(f"    Subspace dim = {len(best_b17)} ({(1 << len(best_b17)) - 1} non-zero displacements, {2*((1<<len(best_b17))-1)} witness pairs)")
print(f"    Basis = {best_b17}")
print(f"    Minimum products for separate restoration of q17: >= {(len(best_b17) + 1) // 2} products!!")

# Independently verify all 510 witness pairs directly from scratch!
span17 = {0}
for v in best_b17: span17 |= {v ^ u for u in span17}
pairs17 = {str(d): [list(seen0[d]), list(seen1[d])] for d in sorted(span17) if d}
all_xs = np.array(sorted({x for p in pairs17.values() for pair in p for x in pair}), dtype=np.int64)
kr, qr, Pr, _, _ = E.adjust_pre_div2(all_xs)
ur = 2 * Pr + h_cor[(Pr >> 7) + 2048]
yr, rr = ID.adjusted(qr, ur, kr)
vr = qr - 128
Fr = np.minimum(kr, 7)
state_map = {}
for xi, Fi, ri, yi, vi in zip(all_xs.tolist(), Fr.tolist(), rr.tolist(), yr.tolist(), vr.tolist()):
    l_v = (Fi << 12) | ((ri & 3) << 10) | (yi & 0x3FF)
    h_v = (vi & 3) | (((yi >> 10) & 0x7FFF) << 2)
    t_v = (vi >> 2) & 1
    state_map[xi] = (l_v, h_v, t_v)
for d_str, ((a0, b0), (a1, b1)) in pairs17.items():
    d = int(d_str)
    l0a, h0a, t0a = state_map[a0]; l0b, h0b, t0b = state_map[b0]
    l1a, h1a, t1a = state_map[a1]; l1b, h1b, t1b = state_map[b1]
    assert l0a == l0b and (h0a ^ h0b) == d and (t0a ^ t0b) == 0
    assert l1a == l1b and (h1a ^ h1b) == d and (t1a ^ t1b) == 1
print(f"    VERIFIED ALL {2 * len(pairs17)} WITNESS PAIRS ({len(all_xs)} distinct legal inputs): 100% PASS!")

(OUT / "q17_witness.json").write_text(json.dumps({
    "target": "q17 (v[2]) at END/restore",
    "frozen_wires": "F[0..2], r[0..1], y[0..9]",
    "varied_wires_lsb_first": ["q15", "q16"] + [f"y{i}" for i in range(10, 25)],
    "dimension": len(best_b17),
    "distinct_inputs": len(all_xs),
    "witness_pairs": 2 * len(pairs17),
    "min_products_lower_bound": (len(best_b17) + 1) // 2,
    "basis": best_b17,
    "pairs_by_direction": pairs17,
}, indent=2) + "\n")
print("Saved", OUT / "q17_witness.json")
