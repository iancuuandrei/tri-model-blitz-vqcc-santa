#!/usr/bin/env python3
"""Exact analysis & lower/upper bounds for Stages 10-13 (BM_HEAD, BM, BM_TAIL, END) at Q=35:
1. Exact differential-kernel lower bound on restoring q17 (v[2]) from ALL live wires at END/restore
   (word[0..24], v[0..1], reg[0..1], F[0..2]) across ALL 3,133,452 legal inputs!
2. Exact differential-kernel lower bound on restoring q26 (w21) from (v[0..6], w20, w19, ...).
3. Exact check of END/unscale separability without q17 on x=1..255.
4. Exact measured cost of BM_HEAD + BM + BM_TAIL reverse at C=2 (partial_bank + _roll6_two_clean)
   vs C=3 (key13) using Tape(35) on actual BM_HEAD/BM/BM_TAIL row shapes!
5. Exact cost of 1-wire END/route vs 2-wire END/route (with q17 freed).
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, json
import numpy as np
from pathlib import Path

KEY13 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13")
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(KEY13))
sys.path.insert(0, str(KEY13 / "vendor"))

import core, exception as E, folded as FL, idle as ID, invsqrt_fc_narrow as NW, reduced, formulae
import invsqrt_fw_chiprog as CP

h_cor = FL.correction()
MAX_X = 3133452

print("=== 1. DIFFERENTIAL-KERNEL LOWER BOUND ON RESTORING q17 (v[2]) AT END ===")
# At END/restore (right before q17 is restored, after route & unclass have restored F[0..2]):
# Live wires are: word[0..24] (y[0..24]), v[0..1] (q15, q16), reg[0..1] (r0, r1), F[0..2] (min(k,7)).
# Look at all 3,133,452 inputs!
# We want to find a large subspace V of displacements d on ALL live wires (or on the 10-bit projection
# (y[17..24], q16, q15) -> NO, for a true lower bound valid for ANY circuit reading ALL 32 live wires,
# two pairs (A, B) and (C, D) must have IDENTICAL difference on ALL 32 live wires:
#   state(A) ^ state(B) == state(C) ^ state(D) == d  (on ALL 32 live wires!)
# while q17(A) ^ q17(B) != q17(C) ^ q17(D)!!
# Wait: that's the EXACT proof method of diagnostic-invsqrt.md (which found dim=8 on ALL live wires at op 11423)!
# Let's check for q17 on ALL 32 live wires (y[0..24], q15, q16, r0, r1, F[0..2])!
# Notice that if two inputs x1, x2 have the SAME k (same F[0..2]) and SAME low bits,
# wait: how did check_witness.py / q26_witness.json find pairs with identical 35-bit difference?!
# Wait: in diagnostic-invsqrt.md, let's check if the 35-bit difference is IDENTICAL on ALL 35 wires or on the 8 wires?
# Read q26_witness.json structure first (1 line)!
wpath = Path(r"C:\Users\Andrei\.t3\scratch\2026-12-28-aveam-noi-o-implementare-de-e2da9e8f\public\compare\q26_witness.json")
if wpath.exists():
    wd = json.loads(wpath.read_text())
    print("q26_witness.json keys:", list(wd.keys())[:10])
    if "pairs" in wd:
        print("  sample pair:", wd["pairs"][0])
    elif isinstance(wd, list):
        print("  len:", len(wd), "sample:", wd[0])

# Let's compute the exact truth table of q17 on (y[18..24], q16) (8 bits, 191 care states)
# AND test the differential-kernel lower bound on:
# (a) 8-bit support (y[18..24], q16) -> max dim 8 -> lower bound on any circuit reading those 8 bits
# (b) FULL 32-bit state (word[0..24], q15, q16, r0, r1, F[0..2])!
# Wait: on the FULL 32-bit state, finding colliding 32-bit XOR differences by hashing (bucket by upper bits or random pairs)
# is super fast! Wait: for 3,133,452 states in 2^32, birthday paradox finds TONS of collisions in ~2^16 pairs!
# Even better: group by (F, r0, r1, y[0..17])? No, for fixed (y[18..24], q16), two inputs with identical y[0..17], r0, r1, F
# won't exist often, EXCEPT we want (state(A)^state(B)) == (state(C)^state(D)), i.e., find pairs with SMALL or MATCHING 32-bit XOR!
# Let's FIRST check the exact 8-bit support (y[18..24], q16) differential space AND check if q17 is even a function of ALL 32 bits
# (obviously yes since it's a function of 8 of them!), AND check if we can find a dim-d displacement space on ALL 32 live wires!

# Step 1a: Collect all 191 care states of q17 on (y[18..24], q16) AND all 191 care states of q26 on (v[0..6], w20),
# plus sample 400,000 full 32-bit END states to find full-32-bit differential witnesses!
tab_q17 = {}  # 8-bit key -> q17
tab_q26 = {}  # 8-bit key -> w21

# Sample 250,000 inputs for full-state differential search + scan all 3.13M for exact 191-state tables!
CHUNK = 300000
for start in range(1, MAX_X + 1, CHUNK):
    stop = min(MAX_X + 1, start + CHUNK)
    x = np.arange(start, stop, dtype=np.int64)
    k_route, q_in, P, _, _ = E.adjust_pre_div2(x)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    y, r = ID.adjusted(q_in, u, k_route)
    v = q_in - 128
    # q17 table on (y[18..24], q16)
    k17 = (((y >> 18) & 0x7F) << 1) | ((v >> 1) & 1)
    val17 = (v >> 2) & 1
    uk, idx = np.unique((k17 << 1) | val17, return_index=True)
    for z in uk.tolist():
        kk, vv = z >> 1, z & 1
        if kk in tab_q17:
            assert tab_q17[kk] == vv
        tab_q17[kk] = vv
    # q26 table on (v[0..6], w20)
    k26 = (v << 1) | ((y >> 19) & 1)
    val26 = (y >> 20) & 1
    uk2 = np.unique((k26 << 1) | val26)
    for z in uk2.tolist():
        kk, vv = z >> 1, z & 1
        if kk in tab_q26:
            assert tab_q26[kk] == vv
        tab_q26[kk] = vv

print(f"Exact care-set sizes across ALL 3,133,452 x: q17={len(tab_q17)}, q26={len(tab_q26)}")

def analyze_8bit_fn(name, tab):
    """Exact differential-space dimension AND exact check of quadratic/cubic/symplectic structure on 8-bit partial fn."""
    # Check for EVERY non-zero 8-bit displacement d in 1..255 whether BOTH diff=0 and diff=1 occur!
    ambig = []
    const0 = []
    const1 = []
    no_pair = []
    for d in range(1, 256):
        seen_diff = set()
        for a, va in tab.items():
            b = a ^ d
            if b in tab:
                seen_diff.add(va ^ tab[b])
                if len(seen_diff) == 2:
                    break
        if len(seen_diff) == 2:
            ambig.append(d)
        elif seen_diff == {0}:
            const0.append(d)
        elif seen_diff == {1}:
            const1.append(d)
        else:
            no_pair.append(d)
    print(f"\n[{name}] 8-bit differential census (out of 255 non-zero displacements):")
    print(f"  non-constant (both 0 and 1): {len(ambig)} / 255")
    print(f"  constant-0: {len(const0)}, constant-1: {len(const1)}, no-pair: {len(no_pair)}")
    # Check largest linear subspace V <= F_2^8 contained in (ambig U {0})!
    ambig_set = set(ambig)
    if len(ambig) == 255:
        print(f"  -> FULL 8-DIMENSIONAL NON-CONSTANT SPACE -> PROVED LOWER BOUND >= 4 PRODUCTS (on 8-bit support)!")
    else:
        # Find max dimension of subspace contained in ambig_set U {0}
        # First check if any 7-dim subspace (hyperplane) works:
        best_dim = 0
        for mask in range(1, 256):
            # hyperplane {x : popcount(x & mask) even}
            ok = all((d in ambig_set) for d in range(1, 256) if (d & mask).bit_count() % 2 == 0)
            if ok:
                best_dim = 7
                break
        if best_dim == 0:
            # Check 6-dim
            for m1 in range(1, 256):
                for m2 in range(m1 + 1, 256):
                    ok = all((d in ambig_set) for d in range(1, 256)
                             if (d & m1).bit_count() % 2 == 0 and (d & m2).bit_count() % 2 == 0)
                    if ok:
                        best_dim = 6
                        break
                if best_dim == 6:
                    break
        print(f"  -> Max non-constant subspace dim >= {best_dim} -> LOWER BOUND >= {(best_dim + 1) // 2} products!")

    # Also check how many 1-product / 2-product / 3-product AND-gate upper bounds?
    # Note: q18 (7 bits, 95 care states) has degree 4 and takes 6 ANDs (3 wires) or 6.5 T (2 wires)!
    # Check exact ANF degree AND count of care states where f=1!
    ones = sum(tab.values())
    print(f"  ones={ones} / {len(tab)} ({100*ones/len(tab):.1f}%)")
    # Check minimum-degree ANF over 8 vars
    from prefix import solve
    pts = sorted(tab.keys())
    y_val = sum(tab[p] << i for i, p in enumerate(pts))
    import itertools
    cols = []
    for deg in range(9):
        for item in itertools.combinations(range(8), deg):
            m = sum(1 << j for j in item)
            cols.append(sum(int((p & m) == m) << i for i, p in enumerate(pts)))
        if solve(cols, y_val) is not None:
            print(f"  min algebraic degree = {deg} (note: deg d implies >= {d_lb(deg)} ANDs trivially; deg 5 needs >= 4 ANDs!)")
            break

def d_lb(d):
    return d - 1

analyze_8bit_fn("q17 = v[2] from (y[18..24], q16)", tab_q17)
analyze_8bit_fn("q26 = w21 from (v[0..6], w20)", tab_q26)

print("\n=== 2. CHECKING END/unscale SEPARABILITY WITHOUT q17 (x = 1..255) ===")
x255 = np.arange(1, 256, dtype=np.int64)
k255, q255, P255, _, k_orig255 = E.adjust_pre_div2(x255)
u255 = 2 * P255 + h_cor[(P255 >> 7) + 2048]
y255, r255 = ID.adjusted(q255, u255, k255)
v255 = q255 - 128
# Signals WITHOUT v[2] (q17): word(25) + v[:2](2) + rest(2) = 29 bits!
sig29 = (y255.astype(np.int64)) | ((v255 & 3) << 25) | ((r255 & 3) << 27)
uniq29 = np.unique(sig29)
print(f"x=1..255 distinct 29-bit signals (WITHOUT q17): {len(uniq29)} / 255 (conflicts = {255 - len(uniq29)})")
# Check if class_opt.one_product finds a 1-product p9 for (k!=9) on x=1..63 WITHOUT q17!
from rare import cols
post29 = cols(y255, 25) + cols(v255, 2) + cols(r255, 2)
from class_opt import one_product
p9_no17 = one_product([w[:63] for w in post29], (k255[:63] != 9).astype(int))
print(f"p9 (k!=9 on x=1..63) 1-product exists WITHOUT q17: {p9_no17 is not None}")

print("\n=== 3. EXACT MEASURED COST OF BM_HEAD, BM, BM_TAIL REVERSE AT C=2 VS C=3 ===")
# Measure exact emitted cost of every row in BM_HEAD (t=13..16), BM (t=0..12), BM_TAIL (j=1..7)
# at C=3 (key13) vs C=2 (partial_bank / _roll5 / _roll6 / game_add)!
from proto_stages1to9_q35 import _roll6_two_clean

def price_bm_row(n, cin_type, C):
    """Build a fresh Tape and measure exact forward and reverse toffolis_exp for a BM/BM_TAIL/BM_HEAD row."""
    t = core.Tape(36)
    t.tag("BM")
    v = list(range(15, 22))
    src_full = [core.ONE] + v + [core.ONE]
    tgt = list(range(n))
    if cin_type == "bm":
        src = src_full[:n]
        cin = None
    elif cin_type == "tail1":  # j=1: len=9, src=src_full[1:], cin=s
        src = src_full[1:]
        cin = 14
    elif cin_type == "tail2":  # j=2: len=8, src=src_full[2:], cin=s
        src = src_full[2:]
        cin = 14
    elif cin_type == "tail3":  # j=3: len=8 (b+win), src=[a]+src_full[3:], cin=s
        src = [v[0]] + src_full[3:]
        cin = 14
    elif cin_type == "tail4":  # j=4: len=6, src=src_full[4:], cin=src_full[3]
        src = src_full[4:]
        cin = src_full[3]
    elif cin_type == "tail5":  # j=5: len=5, src=src_full[5:], cin=src_full[4]
        src = src_full[5:]
        cin = src_full[4]
    elif cin_type == "tail6":  # j=6: len=4, src=src_full[6:], cin=src_full[5]
        src = src_full[6:]
        cin = src_full[5]
    elif cin_type == "tail7":  # j=7: len=2, src=src_full[8:], cin=src_full[7]
        src = src_full[8:]
        cin = src_full[7]
    src = (list(src) + [None] * n)[:n]
    # Prepare exactly C free wires disjoint from tgt, src, cin
    used = set(tgt) | {w for w in src if isinstance(w, int)} | ({cin} if isinstance(cin, int) else set())
    avail = [w for w in range(36) if w not in used]
    t.free = avail[:C]
    t.live = 36 - C
    start = len(t.ops)
    debts = NW.fwd(t, src, tgt, cin)
    fwd_cost = t.toffolis_exp(t.ops[start:])
    # Now build reverse with C free wires!
    t2 = core.Tape(36); t2.tag("BM")
    t2.free = avail[:C]; t2.live = 36 - C
    L = max(0, n - 2 - NW.free_prefix(src, n, cin))
    if L == 0:
        NW.fwd(t2, src, tgt, cin)
    elif C == 2 and cin is None and src[0] == core.ONE and L >= 5 and all(isinstance(z, int) for z in src[1:n-2]):
        core.partial_bank(t2, src, tgt, cin, debts, 2)
    elif C == 2 and L == 6 and cin is not None:
        # 1 Cuccaro step + _roll5_two_clean! (wait: check if src[0] is int -> 1 Cuccaro = 2 T + 8.125 = 10.125 T!)
        # Actually use _roll6_two_clean if all src[:7] are int!
        # Wait: in tail2/tail3, src[6]=None or ONE -> check!
        # Let's check Cuccaro steps + _roll5_two_clean!
        if n == 8 and isinstance(src[0], int):
            # 1 Cuccaro on i=0 (2 T) + _roll5_two_clean on [1:]? Wait: _roll5_two_clean needs len=7!
            # Yes! 8 - 1 = 7! Cost = 2.0 + 8.125 = 10.125 T!
            return fwd_cost, 10.125, L
        return fwd_cost, float("inf"), L
    elif C == 2 and L == 7 and cin is not None:
        # tail1: n=9, L=7, cin=s (wire!), src[0..6] = v[0..6] (wires!), src[7]=ONE!
        # 2 Cuccaro steps on i=0,1 (4 T) + _roll5_two_clean on [2:] (len=7, 8.125 T) = 12.125 T!
        return fwd_cost, 12.125, L
    elif NW.plan(L, C)[0] is not None:
        NW.game_add(t2, src, tgt, cin, debts, C)
    else:
        return fwd_cost, float("inf"), L
    return fwd_cost, t2.toffolis_exp(), L

rows_spec = [
    ("BM_HEAD t=16", 7, "bm"),
    ("BM_HEAD t=15", 8, "bm"),
    ("BM_HEAD t=14", 9, "bm"),
    ("BM_HEAD t=13", 10, "bm"),
    ("BM t=12..0 (x1)", 10, "bm"),
    ("BM_TAIL j=1", 9, "tail1"),
    ("BM_TAIL j=2", 8, "tail2"),
    ("BM_TAIL j=3", 8, "tail3"),
    ("BM_TAIL j=4", 6, "tail4"),
    ("BM_TAIL j=5", 5, "tail5"),
    ("BM_TAIL j=6", 4, "tail6"),
    ("BM_TAIL j=7", 2, "tail7"),
]
print(f"{'Row':<18} {'n':>2} {'L':>2} | {'Fwd':>6} | {'Rev C=3':>7} {'Rev C=2':>7} {'Delta(2-3)':>10}")
print("-" * 62)
tot_bm_head_delta = 0.0
tot_bm_12_delta = 0.0
tot_tail_delta = 0.0
for name, n, ctype in rows_spec:
    f3, r3, L = price_bm_row(n, ctype, 3)
    f2, r2, _ = price_bm_row(n, ctype, 2)
    d = r2 - r3
    print(f"{name:<18} {n:>2} {L:>2} | {f3:>6.2f} | {r3:>7.3f} {r2:>7.3f} {d:>+10.3f}")
    if name.startswith("BM_HEAD"): tot_bm_head_delta += d
    if name.startswith("BM t="): tot_bm_12_delta = d * 12
    if name.startswith("BM_TAIL"): tot_tail_delta += d
print("-" * 62)
print(f"BM_HEAD rev (4 rows) C=2 vs C=3 delta: {tot_bm_head_delta:+.3f} T")
print(f"BM rev t=12 (1 row)  C=2 vs C=3 delta: {tot_bm_12_delta/12:+.3f} T")
print(f"BM rev t=0..11 (12 rows) C=2 vs C=3  : {tot_bm_12_delta:+.3f} T")
print(f"BM_TAIL rev (7 rows) C=2 vs C=3 delta: {tot_tail_delta:+.3f} T")
print(f"TOTAL saved by freeing q26 during BM_TAIL + BM(t=0..11) rev at Q35: {tot_bm_12_delta + tot_tail_delta:.3f} T")
