# SPDX-License-Identifier: Apache-2.0
"""1. Extract exact minimal formulas for:
   - cross4 (c4(j=7) paid in j=6) -> saves 0.50 T on j=7!
   - cross8 (c2(j=8) split across j=8_after + j=7/j=6/j=5) -> saves 0.50 T on j=8!
2. Check if c3(j=8) is 1-CCZ in j=7 (with c2_7, c3_7, c4_7) -> would save ANOTHER 0.50 T on j=8!
3. Check ALL forward carries j=1..17 on 256 legal inputs for ANY constant/affine/quadratic/duplicate shortcut!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
sys.path.insert(0, str(SKIP))
from prefix import solve
import core, front

def maj(a, b, c): return (a & b) ^ (a & c) ^ (b & c)
def pack(arr):
    v = 0
    for i, b in enumerate(arr): v |= (b << i)
    return v

def quad_named(vecs, names, tag, nbits):
    ONE = (1 << nbits) - 1
    out_v = [ONE] + list(vecs)
    out_n = [f"{tag}:1"] + [f"{tag}:{nm}" for nm in names]
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            out_v.append(vecs[i] & vecs[j])
            out_n.append(f"{tag}:{names[i]}*{names[j]}")
    return out_v, out_n

def solve_explicit(target_vec, ccz_vec, q_vecs, q_names, label):
    rem = target_vec ^ ccz_vec
    sol = solve(q_vecs, rem)
    if sol is None:
        print(f"  [FAIL] {label}: NOT in span!")
        return None
    terms = [q_names[i] for i in range(len(q_names)) if (sol >> i) & 1]
    print(f"  [OK!!] {label}: {len(terms)} quad/lin terms:")
    by_tag = {}
    for t in terms:
        tag, expr = t.split(":", 1)
        by_tag.setdefault(tag, []).append(expr)
    for tag, exprs in by_tag.items():
        print(f"    {tag} ({len(exprs)}): {' ^ '.join(exprs)}")
    return by_tag

def main():
    N = 128
    s2 = [(m >> 0) & 1 for m in range(N)]
    s3 = [(m >> 1) & 1 for m in range(N)]
    s4 = [(m >> 2) & 1 for m in range(N)]
    s5 = [(m >> 3) & 1 for m in range(N)]
    s6 = [(m >> 4) & 1 for m in range(N)]
    s7 = [(m >> 5) & 1 for m in range(N)]
    s8 = [(m >> 6) & 1 for m in range(N)]

    rm2_pre5 = [s5[m] for m in range(N)]
    rm1_pre5 = [(s4[m] ^ s3[m]) ^ s5[m] for m in range(N)]
    c1_5 = [maj(1 ^ s3[m], rm2_pre5[m], 1 ^ s4[m]) for m in range(N)]
    rm2_post5 = [1 ^ s3[m] ^ s4[m] for m in range(N)]
    c2_5 = [maj(1 ^ s2[m], rm1_pre5[m], c1_5[m]) for m in range(N)]
    rm1_post5 = [((1 ^ s2[m]) ^ rm1_pre5[m] ^ c1_5[m]) ^ 1 ^ s5[m] for m in range(N)]

    rm3_pre6 = [(s5[m] ^ s4[m]) ^ s6[m] for m in range(N)]
    rm2_pre6 = [rm2_post5[m] ^ 1 ^ s6[m] for m in range(N)]
    c1_6 = [maj(1 ^ s3[m], rm3_pre6[m], s6[m]) for m in range(N)]
    rm3_post6 = [s3[m] ^ s4[m] ^ s5[m] ^ s6[m] for m in range(N)]
    c2_6 = [maj(1 ^ s2[m], rm2_pre6[m], c1_6[m]) for m in range(N)]
    rm2_post6 = [((1 ^ s2[m]) ^ rm2_pre6[m] ^ c1_6[m]) ^ 1 ^ s6[m] for m in range(N)]

    c1_7 = [maj(1 ^ s6[m], 1 ^ s5[m], 1 ^ s7[m]) for m in range(N)]
    rm5_pre7 = [(s6[m] ^ s5[m]) ^ 1 ^ s7[m] for m in range(N)]
    rm4_pre7 = [(s6[m] ^ s4[m]) ^ 1 ^ s7[m] for m in range(N)]
    rm3_pre7 = [rm3_post6[m] ^ 1 ^ s7[m] for m in range(N)]
    c2_7 = [maj(1 ^ s4[m], rm5_pre7[m], c1_7[m]) for m in range(N)]
    rm5_post7 = [((1 ^ s4[m]) ^ rm5_pre7[m] ^ c1_7[m]) ^ 1 ^ s7[m] for m in range(N)]
    c3_7 = [maj(1 ^ s3[m], rm4_pre7[m], c2_7[m]) for m in range(N)]
    rm4_post7 = [((1 ^ s3[m]) ^ rm4_pre7[m] ^ c2_7[m]) ^ 1 ^ s7[m] for m in range(N)]
    c4_7 = [maj(1 ^ s2[m], rm3_pre7[m], c3_7[m]) for m in range(N)]
    rm3_post7 = [((1 ^ s2[m]) ^ rm3_pre7[m] ^ c3_7[m]) ^ 1 ^ s7[m] for m in range(N)]

    c1_8 = [(1 ^ s5[m]) ^ ((s5[m] ^ s4[m]) & (s8[m] ^ s6[m])) for m in range(N)]
    rm5_pre8 = [rm5_post7[m] ^ 1 ^ s8[m] for m in range(N)]
    rm4_pre8 = [rm4_post7[m] ^ 1 ^ s8[m] for m in range(N)]
    c2_8 = [maj(1 ^ s3[m], rm5_pre8[m], c1_8[m]) for m in range(N)]
    c3_8 = [maj(1 ^ s2[m], rm4_pre8[m], c2_8[m]) for m in range(N)]

    ps = [pack(x) for x in (s2, s3, s4, s5, s6, s7, s8)]
    p_s2, p_s3, p_s4, p_s5, p_s6, p_s7, p_s8 = ps
    p_c1_5, p_c2_5, p_rm1_5 = pack(c1_5), pack(c2_5), pack(rm1_post5)
    p_c1_6, p_c2_6, p_rm2_6 = pack(c1_6), pack(c2_6), pack(rm2_post6)
    p_c1_7, p_c2_7, p_c3_7, p_c4_7 = pack(c1_7), pack(c2_7), pack(c3_7), pack(c4_7)
    p_rm4_7, p_rm3_7 = pack(rm4_post7), pack(rm3_post7)

    print("=== 1. EXPLICIT FORMULA FOR cross4 (c4_7 in j=6 ONLY) ===")
    v6, n6 = quad_named(ps[:6] + [p_c1_6, p_c2_6], ["s2","s3","s4","s5","s6","s7","c1_6","c2_6"], "j6", N)
    ccz4 = (p_s3 ^ p_s4) & (p_s2 ^ p_s7) & (p_s5 ^ p_s6 ^ p_c1_6 ^ p_c2_6)
    solve_explicit(p_c4_7, ccz4, v6, n6, "cross4 in j=6 ONLY")

    print("\n=== 2. EXPLICIT MINIMAL SPLIT FOR cross8 (c2_8) ===")
    ccz8 = (p_s3 ^ p_s5) & (p_s3 ^ p_s8) & (p_s4 ^ p_s7 ^ p_rm4_7)
    # Test which subsets of rows suffice!
    v8a, n8a = quad_named(ps[1:] + [p_rm4_7], ["s3","s4","s5","s6","s7","s8","rm4_7"], "j8a", N)
    v8a_full, n8a_full = quad_named(ps + [p_rm4_7, p_rm3_7, p_rm2_6], ["s2","s3","s4","s5","s6","s7","s8","rm4_7","rm3_7","rm2_6"], "j8a", N)
    v7, n7 = quad_named(ps + [p_c2_7, p_c3_7, p_c4_7], ["s2","s3","s4","s5","s6","s7","s8","c2_7","c3_7","c4_7"], "j7", N)
    v6_min, n6_min = quad_named(ps[:6] + [p_c1_6, p_c2_6], ["s2","s3","s4","s5","s6","s7","c1_6","c2_6"], "j6", N)
    v6_rm1, n6_rm1 = quad_named(ps[:6] + [p_c1_6, p_c2_6, p_rm1_5], ["s2","s3","s4","s5","s6","s7","c1_6","c2_6","rm1_5"], "j6", N)
    v5, n5 = quad_named(ps[:5] + [p_c1_5, p_c2_5], ["s2","s3","s4","s5","s6","c1_5","c2_5"], "j5", N)

    solve_explicit(pack(c2_8), ccz8, v8a + v6_min, n8a + n6_min, "cross8 in j8a(s3..s8,rm4_7) + j6(s2..s7,c1_6,c2_6)")
    solve_explicit(pack(c2_8), ccz8, v8a + v6_rm1, n8a + n6_rm1, "cross8 in j8a + j6(+rm1_5)")
    solve_explicit(pack(c2_8), ccz8, v8a + v6_min + v5, n8a + n6_min + n5, "cross8 in j8a + j6 + j5")
    solve_explicit(pack(c2_8), ccz8, v8a_full + v7, n8a_full + n7, "cross8 in j8a_full + j7")
    solve_explicit(pack(c2_8), ccz8, v8a_full + v7 + v6_rm1 + v5, n8a_full + n7 + n6_rm1 + n5, "cross8 in ALL (j8a+j7+j6+j5)")

    print("\n=== 3. CHECK ALL FORWARD CARRIES IN skip/front.py DIV1 FOR AFFINITY ON 256 REAL INPUTS ===")
    c = core.Tape(36)
    F, delta, v = front.front_start(c)
    fwd_start = len(c.ops)
    sigs = front.div1(c, delta, v)
    fwd_end = len(c.ops)

    # Simulate 256 legal inputs up to fwd_start, then step through ops[fwd_start:fwd_end]
    # and check every ANDC/CCX input pair for constant/degenerate or affine product!
    rng = np.random.default_rng(12345)
    xs = rng.integers(1, 3133453, size=256)
    sim = core.K.Sim(len(xs), 36)
    sim.set_word(range(22), xs)
    sim.run(c.ops[:fwd_start])
    # Collect ANDC/CCX in DIV1 forward
    n_and = 0
    n_triv = 0
    n_aff = 0
    for idx in range(fwd_start, fwd_end):
        op = c.ops[idx]
        if op[0] in ("ANDC", "CCX"):
            n_and += 1
            a, b = op[1], op[2]
            pa = sim.q[a].astype(int)
            pb = sim.q[b].astype(int)
            prod = pa & pb
            if np.all(prod == 0) or np.all(prod == 1) or np.all(prod == pa) or np.all(prod == pb) or np.all(prod == (pa ^ pb)):
                print(f"  [TRIVIAL FWD!!] op#{idx} {op}")
                n_triv += 1
            else:
                # Check if prod is affine in ALL 36 qubits right before this op!
                # Pack 256 bits into int!
                target = 0
                for k, bit in enumerate(prod):
                    if bit: target |= (1 << k)
                ONE256 = (1 << 256) - 1
                basis = [ONE256]
                for q in range(36):
                    qv = 0
                    arr = sim.q[q]
                    for k in range(256):
                        if arr[k]: qv |= (1 << k)
                    basis.append(qv)
                sol = solve(basis, target)
                if sol is not None:
                    ws = ["1" if i == 0 else f"q{i-1}" for i in range(37) if (sol >> i) & 1]
                    print(f"  [AFFINE FWD!!] op#{idx} {op} == {' ^ '.join(ws)}")
                    n_aff += 1
        sim.run([op])
    print(f"  Checked {n_and} DIV1 forward ANDC/CCX ops: {n_triv} trivial, {n_aff} affine in live qubits!")

if __name__ == "__main__":
    main()
