# SPDX-License-Identifier: Apache-2.0
"""Exact Boolean algebra & ANF probe for j6_1 DIV1 rows j=6, j=7, j=8 and R^(9)."""
import os, sys, json
for e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[e] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "council58/engine"))
sys.path.insert(0, str(HERE.parent / "council58/engine/vendor"))
sys.path.insert(0, str(HERE.parent / "o35_div1"))
import core, div1_opt

def anf_from_tt(tt, names):
    n = len(names)
    a = list(tt)
    for i in range(n):
        step = 1 << i
        for j in range(1 << n):
            if j & step:
                a[j] ^= a[j ^ step]
    terms = []
    for m, v in enumerate(a):
        if v:
            if m == 0:
                terms.append("1")
            else:
                terms.append("*".join(names[i] for i in range(n) if (m >> i) & 1))
    return " ^ ".join(terms) if terms else "0"

def maj(a, b, c):
    return (a & b) ^ (a & c) ^ (b & c)

print("=== verified_3133452_curves.json ===")
d = json.loads((HERE / "verified_3133452_curves.json").read_text())
for r in d:
    m = r["meta"]
    print(f"  {r['name']:32s} | L={m['L']} B={m['B']} sq=({m['sq_int_pairs']:2d},{m['sq_half_pairs']}) | "
          f"M={r['physical_margin']:10,d} | ph={r['phase']:7.3f} | sc={r['backend_scale_hi_rank']} | "
          f"cx={r['cnot_count']:2d} | ctot<={m['max_ctot']:2d} hi<={m['max_high_4bit']:2d}")

print("\n=== game_add_opt costs for (L, C) ===")
for L in (7, 8, 9, 10, 11):
    row = []
    for C in (4, 5, 6, 7, 8):
        if C > L: continue
        c = core.Tape(35)
        n = L + 2
        tgt = list(range(n))
        src = list(range(n, 2 * n - 1)) + [None]
        cin = 2 * n - 1
        c.free = list(range(2 * n, 2 * n + C))
        c.live = 35 - C
        div1_opt.game_add_opt(c, src, tgt, cin, {}, C, use_pay2=True)
        row.append(f"C={C}:{c.toffolis_exp():.2f}")
    print(f"  L={L:2d}: " + ", ".join(row))

print("\n=== Exact j6_1 Boolean truth tables for j=6, j=7, j=8 ===")
# Variables: (s3, s4, s5, s6, s7, s8) = bits 0..5
names = ["s3", "s4", "s5", "s6", "s7", "s8"]
N = 1 << 6
out = {k: [] for k in [
    "rm2_a6", "rm1_a6", "c1_j6", "c2_j6",
    "rm4_a7", "rm3_a7", "rm2_a7", "c1_j7", "c2_j7", "c3_j7",
    "w1_j8", "rm5_a8", "rm4_a8", "rm3_a8", "c0_j8", "c1_j8", "c2_j8", "c3_j8"
]}

for x in range(N):
    s3, s4, s5, s6, s7, s8 = [(x >> i) & 1 for i in range(6)]
    # --- j = 6 ---
    # pre: r[-2] = 1, r[-1] = 1 ^ s4 ^ s5
    # frame = 1 ^ s6; src = [~s4, ~s3]; cin = ~s5
    f6 = 1 ^ s6
    t_m2 = 1 ^ f6
    t_m1 = (1 ^ s4 ^ s5) ^ f6
    src_m2 = 1 ^ s4
    src_m1 = 1 ^ s3
    c0_6 = 1 ^ s5
    rm2_a6 = (t_m2 ^ src_m2 ^ c0_6) ^ f6
    c1_6 = maj(t_m2, src_m2, c0_6)
    rm1_a6 = (t_m1 ^ src_m1 ^ c1_6) ^ f6
    c2_6 = maj(t_m1, src_m1, c1_6)

    # --- j = 7 ---
    # pre: r[-4] = 1, r[-3] = 1 ^ s5 ^ s6, r[-2] = rm2_a6
    # frame = 1 ^ s7; src = [~s5, ~s4, ~s3]; cin = s7
    f7 = 1 ^ s7
    t_m4 = 1 ^ f7
    t_m3 = (1 ^ s5 ^ s6) ^ f7
    t_m2_7 = rm2_a6 ^ f7
    c0_7 = s7
    rm4_a7 = (t_m4 ^ (1 ^ s5) ^ c0_7) ^ f7
    c1_7 = maj(t_m4, 1 ^ s5, c0_7)
    rm3_a7 = (t_m3 ^ (1 ^ s4) ^ c1_7) ^ f7
    c2_7 = maj(t_m3, 1 ^ s4, c1_7)
    rm2_a7 = (t_m2_7 ^ (1 ^ s3) ^ c2_7) ^ f7
    c3_7 = maj(t_m2_7, 1 ^ s3, c2_7)

    # --- j = 8 ---
    # pre: r[-5] = s6 ^ s7, r[-4] = rm4_a7, r[-3] = rm3_a7
    # frame = 1 ^ s8; src = [~s5, ~s4, ~s3]
    # c0_8 = 1 ^ s7 ^ ((s6^s7)&(s7^s8))
    f8 = 1 ^ s8
    w1 = (s6 ^ s7) & (s7 ^ s8)
    c0_8 = 1 ^ s7 ^ w1
    t_m5 = (s6 ^ s7) ^ f8
    t_m4_8 = rm4_a7 ^ f8
    t_m3_8 = rm3_a7 ^ f8
    rm5_a8 = (t_m5 ^ (1 ^ s5) ^ c0_8) ^ f8
    c1_8 = maj(t_m5, 1 ^ s5, c0_8)
    rm4_a8 = (t_m4_8 ^ (1 ^ s4) ^ c1_8) ^ f8
    c2_8 = maj(t_m4_8, 1 ^ s4, c1_8)
    rm3_a8 = (t_m3_8 ^ (1 ^ s3) ^ c2_8) ^ f8
    c3_8 = maj(t_m3_8, 1 ^ s3, c2_8)

    for k, v in [
        ("rm2_a6", rm2_a6), ("rm1_a6", rm1_a6), ("c1_j6", c1_6), ("c2_j6", c2_6),
        ("rm4_a7", rm4_a7), ("rm3_a7", rm3_a7), ("rm2_a7", rm2_a7), ("c1_j7", c1_7), ("c2_j7", c2_7), ("c3_j7", c3_7),
        ("w1_j8", w1), ("rm5_a8", rm5_a8), ("rm4_a8", rm4_a8), ("rm3_a8", rm3_a8),
        ("c0_j8", c0_8), ("c1_j8", c1_8), ("c2_j8", c2_8), ("c3_j8", c3_8),
    ]:
        out[k].append(v)

for k, tt in out.items():
    print(f"  {k:8s} = {anf_from_tt(tt, names)}")

# Check c1_j8 in terms of (s5, s6, s7, s8, w1) and c2_j8, c3_j8!
print("\n=== Check low-degree factorizations of c1_j8, c2_j8, c3_j8 ===")
# Check if c1_j8 has a 1-AND formula using w1 or directly!
# Wait: c1_j8 is a function of (s5, s6, s7, s8) ONLY! Check its ANF and degree!
# Also check R^(9) = (rm5_a8, rm4_a8):
# Notice rm5_a8 = s5 ^ s6 ^ w1, rm4_a8 = ...
# Let's check if c1_j8 = L0 ^ (L1 & L2) or L0 ^ (L1 & (L2 ^ w1))!
def check_1and_with_w1(target_tt, label):
    # Variables: 1, s3, s4, s5, s6, s7, s8, w1 (8 basis vectors of length 64)
    vnames = ["1", "s3", "s4", "s5", "s6", "s7", "s8", "w1"]
    vecs = [
        (1 << N) - 1,
        *[sum((((x >> i) & 1) << x) for x in range(N)) for i in range(6)],
        sum((out["w1_j8"][x] << x) for x in range(N)),
    ]
    tgt = sum((target_tt[x] << x) for x in range(N))
    # Try finding exact A & B + L0 = tgt where A, B, L0 are linear in vecs!
    from prefix import solve
    # 1. Pure linear?
    s = solve(vecs, tgt)
    if s is not None:
        expr = " ^ ".join(vnames[i] for i in range(len(vecs)) if (s >> i) & 1) or "0"
        print(f"  {label}: LINEAR in (s, w1)!! = {expr}")
        return
    # 2. 1 AND (A & B) + L0 (try all 256 A masks!)
    best = None
    for am in range(2, 1 << len(vecs)):
        A = 0
        for i in range(len(vecs)):
            if (am >> i) & 1: A ^= vecs[i]
        s = solve(vecs + [A & v for v in vecs], tgt)
        if s is not None:
            l0 = s & ((1 << len(vecs)) - 1)
            bm = s >> len(vecs)
            # Prefer bm not using w1 (or smaller support)
            score = ((am >> 7) & 1) + ((bm >> 7) & 1), am.bit_count() + bm.bit_count() + l0.bit_count()
            if best is None or score < best[0]:
                best = (score, l0, am, bm)
    if best:
        _, l0, am, bm = best
        def fmt(m): return " ^ ".join(vnames[i] for i in range(len(vecs)) if (m >> i) & 1) or "0"
        print(f"  {label}: 1-AND in (s, w1)!! = ({fmt(l0)}) ^ (({fmt(am)}) & ({fmt(bm)}))")
    else:
        print(f"  {label}: NOT 1-AND in (s, w1)")

def check_1ccz_with_w1(target_tt, label):
    # Can target_tt be written as (A & B & C) ^ quad(s3..s8, w1)?
    # Actually check degree-3 terms in (s3..s8, w1) where w1 is treated as a wire!
    vnames = ["1", "s3", "s4", "s5", "s6", "s7", "s8", "w1"]
    vecs = [
        (1 << N) - 1,
        *[sum((((x >> i) & 1) << x) for x in range(N)) for i in range(6)],
        sum((out["w1_j8"][x] << x) for x in range(N)),
    ]
    quads = vecs[:]
    qnames = vnames[:]
    for i in range(1, len(vecs)):
        for j in range(i + 1, len(vecs)):
            quads.append(vecs[i] & vecs[j])
            qnames.append(f"{vnames[i]}*{vnames[j]}")
    tgt = sum((target_tt[x] << x) for x in range(N))
    from prefix import solve
    s = solve(quads, tgt)
    if s is not None:
        expr = " ^ ".join(qnames[i] for i in range(len(quads)) if (s >> i) & 1) or "0"
        print(f"  {label} (HMR cost = 0.0 T CLIFFORD!!): = {expr}")
        return
    # Check 1 CCZ: A & B & C + quad!
    # Search over triples of linear forms (restrict A to single wire or small xor)
    single_or_pair = [m for m in range(2, 1 << len(vecs)) if m.bit_count() <= 3]
    for am in range(2, 1 << len(vecs)):
        if am.bit_count() > 2: continue
        A = 0
        for i in range(len(vecs)):
            if (am >> i) & 1: A ^= vecs[i]
        for bm in range(am + 1, 1 << len(vecs)):
            if bm.bit_count() > 3: continue
            B = 0
            for i in range(len(vecs)):
                if (bm >> i) & 1: B ^= vecs[i]
            AB = A & B
            if AB == 0: continue
            s = solve(quads + [AB & v for v in vecs], tgt)
            if s is not None:
                qpart = s & ((1 << len(quads)) - 1)
                cm = s >> len(quads)
                if cm == 0: continue
                def fmt(m): return " ^ ".join(vnames[i] for i in range(len(vecs)) if (m >> i) & 1) or "0"
                qexpr = " ^ ".join(qnames[i] for i in range(len(quads)) if (qpart >> i) & 1) or "0"
                print(f"  {label} (HMR cost = 0.5 T ONE CCZ!!): ({fmt(am)}) & ({fmt(bm)}) & ({fmt(cm)}) ^ {qexpr}")
                return
    print(f"  {label}: no 1-CCZ found in small search")

for lbl in ("c1_j8", "rm4_a8", "c2_j8", "rm3_a8", "c3_j8"):
    check_1and_with_w1(out[lbl], lbl)
print("\n=== Check 0-T Clifford / 0.5-T 1-CCZ HMR erasure for c1_j8, c2_j8, c3_j8 (using w1) ===")
for lbl in ("c1_j8", "c2_j8", "c3_j8"):
    check_1ccz_with_w1(out[lbl], lbl)
