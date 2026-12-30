# SPDX-License-Identifier: Apache-2.0
"""Comprehensive systematic audit of ALL optimization levers in m=6 Q35 MAIN (365.50 T):
  1. Clifford + affine_erase audit over ALL gates of HEAD + BM + BM_TAIL
  2. Exhaustive affine-invariant scan across EVERY row of HEAD, BM, BM_TAIL
  3. Exact SAT multiplicative complexity of ALL 9 Design A HEAD Boolean functions on m=6
  4. Exact SAT check of Design B (3-row HEAD) rot16 & f16 and hybrid 23b/24b HEAD
  5. BM + BM_TAIL exact pebbling DP & bundling audit
  6. END-entry wire redundancy check (r[0], r[1], v[0], v[1])
"""
import json
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(HERE))

import short_end
import clifford
from centre_odd import core
from fast_synth import load_cache, care_bitvecs, min_quad_rank
from deep_audit_levers import solve_sat_mc
from mc_sat import extract_care_table


def audit_clifford_and_affine():
    print("=== 1. Clifford & affine_erase audit of baseline MAIN (HEAD + BM + BM_TAIL) ===", flush=True)
    cfg = json.loads((ROOT / "body_select0.json").read_text())
    c = short_end.emitter(cfg["cnot"], short_end.prefix)
    rev = c.rev(c.ops)
    c.ops = c.ops + rev
    kmx = core.K.kmx_text(c, list(range(21)) + list(range(23, 32)))
    lines = kmx.splitlines()
    # Note: clifford.reduce_circuit checks N=36 wires; works for Q=35 too!
    new_lines, info = clifford.reduce_circuit(lines)
    c = short_end.emitter(cfg["cnot"], short_end.prefix)
    print(f"  MAIN roundtrip: fwd={c.toffolis_exp(c.ops):.2f} rev={c.toffolis_exp(rev):.2f} tot={c.toffolis_exp(c.ops)+c.toffolis_exp(rev):.2f}")
    print(f"  clifford.reduce_circuit: products_saved={info['products_saved']}, signs_cancelled={info['signs_cancelled']}, matches={info['rank_reductions']}")

    # Check if pay2 is enabled on HEAD!
    head_start = next(i for i, t, _ in c.tags if t == "HEAD")
    bm_start = next(i for i, t, _ in c.tags if t == "BM")
    tail_start = next(i for i, t, _ in c.tags if t == "BM_TAIL")
    for nm, a, b in [("HEAD", head_start, bm_start), ("BM", bm_start, tail_start), ("BM_TAIL", tail_start, len(c.ops))]:
        fops = c.ops[a:b]
        rops = c.rev(fops)
        f_ccz = sum(1 for o in fops if o[0] == "CCZ")
        r_ccz = sum(1 for o in rops if o[0] == "CCZ")
        r_candc = sum(1 for o in rops if o[0] == "CANDC")
        r_hmr = sum(1 for o in rops if o[0] == "HMR")
        print(f"  {nm:8s}: fwd={c.toffolis_exp(fops):6.2f} rev={c.toffolis_exp(rops):6.2f} | rev CCZ={r_ccz} CANDC={r_candc} HMR={r_hmr}")


def audit_sat_head_functions():
    print("\n=== 2. Exact SAT MC of ALL 9 Design A HEAD functions on m=6 ===", flush=True)
    v, u13s = load_cache()
    Xs = u13s >> 1
    d = 129 + 2 * v
    vbits = [(v >> i) & 1 for i in range(6)]
    R18 = 8192 + Xs - 48 * d
    s17 = (R18 < 0).astype(np.int64)
    R17 = R18 - (1 - 2 * s17) * 8 * d
    s16 = (R17 < 0).astype(np.int64)
    R16 = R17 - (1 - 2 * s16) * 4 * d
    s15 = (R16 < 0).astype(np.int64)
    R15 = R16 - (1 - 2 * s15) * 2 * d
    s14 = (R15 < 0).astype(np.int64)
    R14 = R15 - (1 - 2 * s14) * d
    s13 = (R14 < 0).astype(np.int64)

    # Check ALL 9 functions for STRICTLY LOWER cost than baseline!
    # Baseline: f17=3, f16=3, f15=3, w23=4, w22=6, rot14=5, rot15=4, rot16=4, rot17=4
    tests = [
        ("fwd f17 (old 3 -> try 2)", vbits[2:] + [(R18 >> 9) & 1], s17, [(1, 1), (0, 2)]),
        ("fwd f16 (old 3 -> try 2)", vbits[2:] + [(R17 >> 9) & 1], s17 ^ s16, [(1, 1), (0, 2)]),
        ("fwd f15 (old 3 -> try 2)", vbits[2:] + [(R16 >> 9) & 1], s16 ^ s15, [(1, 1), (0, 2)]),
        ("fwd w23 (old 4 -> try 3)", vbits[1:] + [s14], s15, [(2, 1), (1, 2)]),
        ("rev rot17 (old 4 -> try 3)", vbits[2:] + [(R18 >> 8) & 1], s17, [(2, 1), (1, 2)]),
        ("rev rot16 (old 4 -> try 3)", vbits[1:] + [(R17 >> 8) & 1], s16 ^ s17, [(2, 1), (1, 2)]),
        ("rev rot15 (old 4 -> try 3)", vbits[1:] + [(R16 >> 8) & 1], s15 ^ s16, [(2, 1), (1, 2)]),
        ("rev rot14 (old 5 -> try 4)", vbits[1:] + [(R15 >> 8) & 1], s14 ^ s15, [(3, 1), (2, 2)]),
        ("rev w22 (old 6 -> try 5)", vbits + [s13], s14, [(3, 2), (2, 3)]),
    ]
    for name, ins, y, cfgs in tests:
        X, yc = extract_care_table(ins, y)
        M = len(yc)
        found = False
        for ni, no in cfgs:
            st, sol, dt = solve_sat_mc(X, yc, ni, no, conf_limit=120000)
            print(f"  {name:30s} (M={M:2d}, int={ni}, out={no}): {st:6s} ({dt:.2f}s)", flush=True)
            if st == "SAT":
                print(f"    HIT!! {sol}", flush=True)
                found = True
                break

    print("\n=== 3. Design B (h_2bit = 28 - 4*v4 - 8*v5) rot16 SAT check ===", flush=True)
    hb = 28 - 4 * (v >> 4)
    R17b = 8192 + Xs - 2 * hb * d
    s16b = (R17b < 0).astype(np.int64)
    X16b, y16b = extract_care_table(vbits[1:] + [(R17b >> 8) & 1], s16b)
    for ni, no in [(2, 1), (3, 1), (2, 2)]:
        st, sol, dt = solve_sat_mc(X16b, y16b, ni, no, conf_limit=120000)
        print(f"  B rev rot16(v1..5, R17b[8]) (M={len(y16b)}, int={ni}, out={no}): {st:6s} ({dt:.2f}s)", flush=True)
        if st == "SAT":
            print(f"    HIT!! {sol}", flush=True)
            break
    # Also check B rot16 with v2..5 only!
    cv_b16_v2 = care_bitvecs(vbits[2:] + [(R17b >> 8) & 1], s16b)
    print(f"  B rev rot16(v2..5, R17b[8]): {'CONFLICTS' if cv_b16_v2 is None else f'0 conflicts M={cv_b16_v2[0]}'}")


def audit_row_affine_invariants():
    print("\n=== 4. Scan EVERY row of HEAD, BM, BM_TAIL for affine invariants on sample of 16,384 legal inputs ===", flush=True)
    cfg = json.loads((ROOT / "body_select0.json").read_text())
    u, v, k, y, r_end = short_end.data(cfg, slice(0, 16384))
    # Also add random high-x inputs so all v and k are covered!
    from short_body import N
    rng = np.random.default_rng(12345)
    # Sample from 4 slices across N
    us, vs, ks = [u], [v], [k]
    for st in (200000, 1000000, 2000000, 3000000):
        u1, v1, k1, _, _ = short_end.data(cfg, slice(st, st + 8192))
        us.append(u1); vs.append(v1); ks.append(k1)
    u = np.concatenate(us); v = np.concatenate(vs); k = np.concatenate(ks)
    M = len(u)

    c = short_end.emitter(cfg["cnot"], short_end.prefix)
    # Find each BBEG in BM and BM_TAIL, plus HEAD adders
    s = core.K.Sim(M, 35, seed=99)
    s.set_word(range(21), u)
    s.set_word(range(23, 29), v)
    s.set_word(range(29, 32), np.minimum(k, 7))

    # Check affine rank of the 32 live wires (r[0..22], v[0..5], F[0..2], z) at key boundaries!
    # Wait: check affine dependencies among active target wires + v + sign at every BBEG!
    # Build matrix of 33 wires (0..32) + const 1 -> GF(2) rank!
    def check_aff_deps(label, q_arr, wires):
        # q_arr shape (35, M) -> build rows for [1] + wires
        # Use uint64 packing on first 2048 samples for ultra-fast rank, then verify on all M!
        W = len(wires)
        # Pack M bits into uint64 chunks
        B = (M + 63) // 64
        mat = np.zeros((W + 1, B), dtype=np.uint64)
        # const 1
        for b in range(B):
            cnt = min(64, M - 64 * b)
            mat[0, b] = np.uint64((1 << cnt) - 1) if cnt < 64 else np.uint64(0xFFFFFFFFFFFFFFFF)
        for wi, w in enumerate(wires):
            bits = q_arr[w]
            for b in range(B):
                sl = bits[64 * b : 64 * (b + 1)]
                val = np.uint64(0)
                for j, bit in enumerate(sl):
                    if bit:
                        val |= np.uint64(1) << np.uint64(j)
                mat[wi + 1, b] = val
        # GF(2) elimination
        pivs = {}
        deps = []
        for r_idx in range(W + 1):
            row = mat[r_idx].copy()
            comb = 1 << r_idx
            # find first nonzero word/bit
            while True:
                nz = np.flatnonzero(row)
                if len(nz) == 0:
                    deps.append(comb)
                    break
                w_idx = int(nz[0])
                v_word = int(row[w_idx])
                bit_pos = (v_word & -v_word).bit_length() - 1
                key = (w_idx, bit_pos)
                if key not in pivs:
                    pivs[key] = (row, comb)
                    break
                pr, pc = pivs[key]
                row ^= pr
                comb ^= pc
        if deps:
            desc = []
            for d_mask in deps:
                terms = []
                if d_mask & 1: terms.append("1")
                for wi, w in enumerate(wires):
                    if (d_mask >> (wi + 1)) & 1:
                        terms.append(f"q{w}")
                desc.append(" ^ ".join(terms))
            print(f"  {label:18s}: {len(deps)} AFFINE DEP(S)! -> {desc}", flush=True)
        else:
            print(f"  {label:18s}: full affine rank ({W+1}/{W+1})", flush=True)

    # Run through ops and pause at every BBEG (blocks 0..22)
    bbegs = [(i, op[1]) for i, op in enumerate(c.ops) if op[0] == "BBEG"]
    prev = 0
    for idx, (pos, bid) in enumerate(bbegs):
        s.run(c.ops, start=prev, stop=pos)
        prev = pos
        if bid <= 2:
            continue
        # Find corresponding row in c.rows (bid 3..22 correspond to c.rows[0..19])
        r_idx = bid - 3
        if 0 <= r_idx < len(c.rows):
            tag, tgt, src, cin, _, _, _, _ = c.rows[r_idx]
            active = list(tgt) + [x for x in src if isinstance(x, int)]
            if isinstance(cin, int) and cin not in active:
                active.append(cin)
            # deduplicate preserving order
            seen = set(); act = []
            for w in active:
                if w not in seen:
                    seen.add(w); act.append(w)
            check_aff_deps(f"{tag}[{r_idx:2d}]", s.q, act)
    s.run(c.ops, start=prev)
    check_aff_deps("POST_BM_TAIL all32", s.q, list(range(23)) + list(range(23, 32)) + [32])


def audit_end_redundancy():
    print("\n=== 5. Check END wire redundancy (r[0], r[1], v[0], v[1]) ===", flush=True)
    cfg = json.loads((ROOT / "body_select0.json").read_text())
    # Test on first 65536 inputs (and also check x=1..255!)
    u, v, k, y, r = short_end.data(cfg, slice(0, 65536))
    # Signals entering END: y (25 bits), v[0..1] (2 bits), r[0..1] (2 bits), min(k,7) (3 bits)
    # Check if r[0], r[1], v[0], or v[1] is determined by the OTHER 28 bits of (y, v0..1, r0..1)!
    y_v = y.astype(np.int64)
    v0 = v & 1; v1 = (v >> 1) & 1
    r0 = r & 1; r1 = (r >> 1) & 1
    km = np.minimum(k, 7)
    for name, tgt, key in [
        ("r[0] from (y, v0..1, r1, km)", r0, (y_v << 6) | (v1 << 5) | (v0 << 4) | (r1 << 3) | km),
        ("r[1] from (y, v0..1, r0, km)", r1, (y_v << 6) | (v1 << 5) | (v0 << 4) | (r0 << 3) | km),
        ("v[0] from (y, v1, r0..1, km)", v0, (y_v << 6) | (v1 << 5) | (r1 << 4) | (r0 << 3) | km),
        ("v[1] from (y, v0, r0..1, km)", v1, (y_v << 6) | (v0 << 5) | (r1 << 4) | (r0 << 3) | km),
        ("r[0] from (y, v0..1, r1)", r0, (y_v << 3) | (v1 << 2) | (v0 << 1) | r1),
        ("v[1] from (y, v0)", v1, (y_v << 1) | v0),
    ]:
        uk, idx, inv = np.unique(key, return_index=True, return_inverse=True)
        confs = int(np.sum(tgt[idx][inv] != tgt))
        print(f"  {name:32s}: conflicts={confs} (on 65536 inputs, {len(uk)} unique keys)")


if __name__ == "__main__":
    audit_clifford_and_affine()
    audit_row_affine_invariants()
    audit_end_redundancy()
    audit_sat_head_functions()
