# SPDX-License-Identifier: Apache-2.0
"""Diagnostic probe for m=6, F1=5, F2=1, j=0 Q35 END optimization."""
import os, sys, json
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parent.parent / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "engine" / "vendor"))

import numpy as np
import short_end
from logic import factors
from prefix import solve, compact

def gf2_rank(cols_int):
    basis = {}
    for w in cols_int:
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = w
                break
            w ^= basis[p]
    return len(basis)

def pack_bits(arr):
    return int.from_bytes(np.packbits(np.asarray(arr, dtype=np.uint8), bitorder='little'), 'little')

def main():
    cfg = json.loads((ROOT / "body_select0.json").read_text())
    # 1. Baseline make(cfg, high_t=False) and make(cfg, high_t=True)
    for ht in (False, True):
        c, doc = short_end.make(cfg, high_t=ht)
        print(f"Baseline high_t={ht}: arithmetic={doc['arithmetic']}, peak={doc['peak']}, endpoint={doc['endpoint']}, sum_end={sum(doc['endpoint'].values())}")

    # 2. Inspect k distribution on x=1..1024
    u, v, k, y, r = short_end.data(cfg, slice(0, 1024))
    for kv in sorted(np.unique(k)):
        ix = np.flatnonzero(k == kv) + 1
        print(f"k={kv}: count={len(ix)}, range=[{ix.min()}..{ix.max()}], first={ix[:10].tolist()}")

    # 3. Inspect signals on x=1..255 (post-recode AND pre-recode!)
    u255, v255, k255, y255, r255 = u[:255], v[:255], k[:255], y[:255], r[:255]
    post_cols = [(w >> b) & 1 for w, n in [(y255, 25), (v255, 2), (r255, 2)] for b in range(n)]
    # Pre-recode signals: reg[0..1] (r&3), reg[2..22] (~y[0..20] = y[0..20] up to const), w22 (y[21]), v[0..5]
    pre_cols = [(w >> b) & 1 for w, n in [(y255, 22), (v255, 6), (r255, 2)] for b in range(n)]

    for name, cols in [("POST (y25,v2,r2; 29 bits)", post_cols), ("PRE (y22,v6,r2; 30 bits)", pre_cols)]:
        n = len(cols)
        # Check affine rank on k>=7 (255 rows) and k>=8 (63 rows)
        k8_mask = (k255 >= 8)
        k9_mask = (k255 == 9)
        ix8 = np.flatnonzero(k8_mask)
        print(f"\n=== {name} ===")
        p255 = [(1 << 255) - 1] + [pack_bits(c) for c in cols]
        p63 = [(1 << len(ix8)) - 1] + [pack_bits(c[ix8]) for c in cols]
        print(f"  Affine rank on 255 (k>=7): {gf2_rank(p255)} / {n+1}")
        print(f"  Affine rank on {len(ix8)} (k>=8): {gf2_rank(p63)} / {n+1}")
        # Check if k>=8 is affine on k>=7
        s_k8 = solve(p255, pack_bits(k8_mask))
        print(f"  [k>=8] affine on k>=7? {s_k8 is not None}")
        # Check if k==9 is affine on k>=8
        s_k9 = solve(p63, pack_bits(k9_mask[ix8]))
        print(f"  [k==9] affine on k>=8? {s_k9 is not None}")
        # Check if k==9 is affine on k>=7
        s_k9_all = solve(p255, pack_bits(k9_mask))
        print(f"  [k==9] affine on k>=7? {s_k9_all is not None}")
        # Check if k==8 is affine on k>=7
        s_k8_only = solve(p255, pack_bits(k255 == 8))
        print(f"  [k==8] affine on k>=7? {s_k8_only is not None}")
        # Check distinctness of k>=8 vs k==7 on just y_hi + v
        # Also check rank of y255 bits alone on k>=8
        p63_y = [(1 << len(ix8)) - 1] + [pack_bits(((y255[ix8] >> b) & 1)) for b in range(25)]
        print(f"  Affine rank of y25 alone on k>=8: {gf2_rank(p63_y)} / 26")
        # Check if any subset of 1..3 bits separates k==9 from k==8
        # Count distinct (v, y>>21) for k==7, 8, 9
        for kv in (7, 8, 9):
            sub = (k255 == kv)
            hi_vals = np.unique((v255[sub] << 5) | (y255[sub] >> 20))
            print(f"  k={kv}: {sub.sum()} rows, {len(hi_vals)} distinct (v, y[20..24])")

    # 4. Full-domain scan of high-digit care sets (w21..w25, q16..q21)!
    print("\n=== High-digit care sets across ALL 3,133,452 inputs ===")
    pairs_all = set()
    for sl in short_end.batches():
        _, vv, _, yy, rr = short_end.data(cfg, sl)
        # Pack (v[0..5]=q16..q21, w20..w25 = y[19..24], r[0..1])
        # Wait: w_j is y[j-1]! So w21=y[20], w22=y[21], w23=y[22], w24=y[23], w25=y[24]!
        # Let's check: reg[2..22] is y[0..20] -> w1..w21. reg[23]=w22=y[21]. z=w23=y[22], w=w24=y[23], M[0]=w25=y[24].
        # Wait: in endpoint.py, word[20]=w21=y[20], word[21]=w22=y[21], word[22]=w23=y[22], word[23]=w24=y[23], word[24]=w25=y[24]!
        # And w20=y[19], w19=y[18]!
        code = (vv.astype(np.int64) << 7) | ((yy >> 18) & 0x7F)
        pairs_all.update(np.unique(code).tolist())
    arr = np.array(sorted(pairs_all), dtype=np.int64)
    vq = (arr >> 7) & 0x3F       # q16..q21 (6 bits: bit 0=q16, bit 1=q17, bit 2=q18, bit 3=q19, bit 4=q20, bit 5=q21)
    wh = arr & 0x7F              # w19..w25 (7 bits: bit 0=w19, bit 1=w20, bit 2=w21, bit 3=w22, bit 4=w23, bit 5=w24, bit 6=w25)
    print(f"Total distinct (q16..q21, w19..w25) tuples: {len(arr)}")

    def check_fn(name, inp_bits, out_bit):
        mp = {}
        conf = 0
        for row_i in range(len(arr)):
            key = 0
            for j, b in enumerate(inp_bits):
                key |= int(b[row_i]) << j
            val = int(out_bit[row_i])
            if key in mp and mp[key] != val:
                conf += 1
            mp[key] = val
        print(f"  {name:35s}: care_states={len(mp):4d}, conflicts={conf}")
        return mp, conf

    qbits = [(vq >> i) & 1 for i in range(6)] # 0=q16, 1=q17, 2=q18, 3=q19, 4=q20, 5=q21
    wbits = [(wh >> i) & 1 for i in range(7)] # 0=w19, 1=w20, 2=w21, 3=w22, 4=w23, 5=w24, 6=w25

    # Forward high digits:
    check_fn("w23(q21,q20,q19,q18,q17,w22)", [qbits[5],qbits[4],qbits[3],qbits[2],qbits[1],wbits[3]], wbits[4])
    check_fn("w23(q21,q20,q19,q18,q17,q16,w22)", [qbits[5],qbits[4],qbits[3],qbits[2],qbits[1],qbits[0],wbits[3]], wbits[4])
    check_fn("w24(q21,q20,q19,w22,w23)", [qbits[5],qbits[4],qbits[3],wbits[3],wbits[4]], wbits[5])
    check_fn("w25(q21,q20,w24)", [qbits[5],qbits[4],wbits[5]], wbits[6])
    check_fn("w22(q21..q16,w21)", [qbits[5],qbits[4],qbits[3],qbits[2],qbits[1],qbits[0],wbits[2]], wbits[3])
    # Reverse high digits:
    check_fn("q18(q17,w20,w21,w22,w23,w24,w25)", [qbits[1],wbits[1],wbits[2],wbits[3],wbits[4],wbits[5],wbits[6]], qbits[2])
    check_fn("q18(q16,q17,w21,w22,w23,w24,w25)", [qbits[0],qbits[1],wbits[2],wbits[3],wbits[4],wbits[5],wbits[6]], qbits[2])
    check_fn("q18(q16,q17,w20..w25)", [qbits[0],qbits[1],wbits[1],wbits[2],wbits[3],wbits[4],wbits[5],wbits[6]], qbits[2])
    check_fn("q19(q18,w21,w22,w23,w24,w25)", [qbits[2],wbits[2],wbits[3],wbits[4],wbits[5],wbits[6]], qbits[3])
    check_fn("q20(q18,q19,w23,w24,w25)", [qbits[2],qbits[3],wbits[4],wbits[5],wbits[6]], qbits[4])
    check_fn("q17(q16,w19..w25)", [qbits[0],wbits[0],wbits[1],wbits[2],wbits[3],wbits[4],wbits[5],wbits[6]], qbits[1])
    check_fn("q17(w19..w25)", [wbits[0],wbits[1],wbits[2],wbits[3],wbits[4],wbits[5],wbits[6]], qbits[1])
    check_fn("q16(w19..w25)", [wbits[0],wbits[1],wbits[2],wbits[3],wbits[4],wbits[5],wbits[6]], qbits[0])

if __name__ == "__main__":
    main()
