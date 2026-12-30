import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys
from pathlib import Path

ROOT_PARENT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
sys.path.insert(0, str(ROOT_PARENT / "research"))
import guard  # hard Windows working set cap BEFORE numerical imports!

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\base")
sys.path.insert(0, str(BASE))

import json
import numpy as np
from oracle import config
import build as B
import router as R
import audit_cost as AC
from affine_erase import find as ae_find, rewrite as ae_rewrite
from clifford import reduce_circuit

def main():
    coef = config("root")
    coef.setdefault("complement", False)
    c, data = B.make(coef, "root")
    print("=== BASELINE MAKE ===")
    print("estimate (raw Tape):", data["estimate"])
    print("endpoint ledger:", json.dumps(data["endpoint"], indent=2))
    print("END sum:", sum(data["endpoint"].values()))
    print("stages:")
    for st in data["stages"]:
        print(" ", st)

    # Profile router breakdown cleanly by instrumenting a second quick make
    # Extract END ops from c
    end_idx = [i for i, nm, _ in c.tags if nm == "END"][0]
    # Find end of END (before undo)
    # In make(): undo = c.rev(c.ops) before endpoint(), then endpoint(), then c.ops.extend(undo)
    # Wait: let's run exact sub-profiling of END by calling endpoint with profile!
    from front import front_start, div1, div2
    from scale import saturate, unscale, specs
    from folded import h1
    from bm import mainstage
    from endpoint import recode
    from core import Tape
    c2 = Tape(36)
    c2.variant = "root"
    F, d, v = front_start(c2)
    D = div1(c2, d, v)
    F = saturate(c2, F, D, v)
    P = div2(c2, D, v)
    U = h1(c2, P)
    reg, finish = mainstage(c2, U, v, F, coef)
    c2.tag("END")
    t_end0 = c2.toffolis_exp()
    print(f"\n=== WIRE & SUB-STAGE TRACE IN END ===")
    print(f"Entering END: free={len(c2.free)} ({c2.free})")

    # Trace recode pieces
    from sparse import small
    from formulae import w24b
    from program import via, program
    from shear import restore18

    # Run actual endpoint with router profile
    c2.flip(reg[2:])
    word = reg[2:]
    M = v[::-1]
    t0 = c2.toffolis_exp()
    z = c2.alloc()[0]
    small(c2, M[:5] + [word[-1]], z, "w23")
    t1 = c2.toffolis_exp()
    w = c2.alloc()[0]
    marks = [c2.hmr(v[3])]
    c2.free_([v[3]])
    via(c2, M[:3] + [word[-1], z], w, w24b, reg[:2])
    t2 = c2.toffolis_exp()
    c2.ccx(M[1], w, M[0]); c2.x(M[0])
    t3 = c2.toffolis_exp()
    word = word + [z, w, M[0]]
    for q in v[4:6]:
        marks.append(c2.hmr(q)); c2.free_([q])
    print(f"digits: w23={t1-t0}, w24b={t2-t1}, w25={t3-t2}, sum={t3-t0}, free_after={len(c2.free)}")

    # unscale
    t_u0 = c2.toffolis_exp()
    flags, close = unscale(c2, F, word, v, reg[:2])
    t_u1 = c2.toffolis_exp()
    print(f"class (unscale): {t_u1-t_u0}, free_after={len(c2.free)}")

    # router with profile
    prof = [("start", c2.toffolis_exp())]
    R.route(c2, flags, word, coef, profile=prof)
    print("router profile:")
    for (n0, v0), (n1, v1) in zip(prof, prof[1:]):
        print(f"  {n0} -> {n1}: {v1 - v0:.4f} T")
    print(f"  router TOTAL: {prof[-1][1] - prof[0][1]:.4f} T, free_after={len(c2.free)}")

    # close (unclass)
    t_c0 = c2.toffolis_exp()
    close()
    t_c1 = c2.toffolis_exp()
    print(f"unclass (close): {t_c1-t_c0}, free_after={len(c2.free)}")

    # restore (undigits)
    bits = {f"w{j+1}": x for j, x in enumerate(word)}
    bits.update({f"q{15+j}": x for j, x in enumerate(v)})
    t_r = [c2.toffolis_exp()]
    for j, q in enumerate(v[3:6]):
        c2.reclaim([q])
        prog = program(f"q{18+j}")
        xs = [bits[x] for x in prog["inputs"]]
        f_before = len(c2.free)
        if j == 0:
            restore18(c2, xs, q)
        elif j == 1:
            small(c2, xs, q, "q19")
        else:
            via(c2, xs, q, prog, reg[:2])
        c2.z(q, marks[j])
        if j == 1:
            c2.x(word[21])
            c2.ops.append(("HMR", word[21], c2.top_measure))
            c2.free_([word[21]])
        t_r.append(c2.toffolis_exp())
        print(f"  restore q{18+j}: {t_r[-1]-t_r[-2]:.4f} T (free_during={f_before}, free_after={len(c2.free)})")
    c2.x(M[0]); c2.ccx(M[1], w, M[0])
    t_r.append(c2.toffolis_exp())
    print(f"  restore w25 undo: {t_r[-1]-t_r[-2]:.4f} T, undigits sum={t_r[-1]-t_r[0]:.4f} T")

    # Full pipeline post-processing check on c (from B.make)
    import invsqrt_fc_kit as K
    kmx = K.kmx_text(c, list(range(22)))
    lines = kmx.splitlines()
    raw_count = sum(1 for ln in lines if ln.split()[0] in ("CCX", "CCZ", "CSWAP"))
    while True:
        a = B.simplify(lines)
        if len(a) == len(lines):
            break
        lines = a
    simp_count = sum(1 for ln in lines if ln.split()[0] in ("CCX", "CCZ", "CSWAP"))
    hits = ae_find(lines)
    lines = ae_rewrite(lines, hits)
    lines, quad = reduce_circuit(lines)

    # Save temporary kmx inside follow_end/tmp just to call audit_cost.count and delete immediately
    tmp_kmx = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\tmp\base_audit.kmx")
    tmp_kmx.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    ac = AC.count(tmp_kmx)
    tmp_kmx.unlink()

    print("\n=== FULL CIRCUIT POST-PROCESS AUDIT ===")
    print(f"raw static products={raw_count}, after simplify={simp_count}")
    print(f"affine_rewrites={len(hits)}, quadratic={quad}")
    print("audit_cost:", json.dumps(ac, indent=2))

    # Inspect END post-data (signals for x=1..255 and r=0 k=9 12 inputs)
    from exception import adjust_pre_div2
    from folded import correction
    from idle import adjusted
    from rare import cols
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P_v, D_in, k_orig = adjust_pre_div2(x)
    u = 2 * P_v + correction()[(P_v >> 7) + 2048]
    y, rem = adjusted(q_in, u, k_route)
    v_arr = q_in - 128
    post = cols(y, 25) + cols(v_arr, 3) + cols(rem, 2)
    X_post = np.column_stack(post)  # 255 x 30
    print("\n=== POST SIGNALS & K=9 STRUCTURE ===")
    print("counts by k_route on x=1..255:", {int(kk): int(np.sum(k_route == kk)) for kk in sorted(set(k_route))})
    _, (q1, q2), p2 = specs("root")
    from scale import projection
    from logic import factors
    q1_v = projection(post, q1)
    q2_v = projection(post, q2)
    p2_v = projection(post, p2[0])
    print("q1 survivors:", int(q1_v.sum()), "rank:", len(factors(q1[1])[1]))
    print("q2 rank:", len(factors(q2[1])[1]))
    print("p2 rank:", len(factors(p2[0][1])[1]))

    # Check GF(2) rank of X_post on k=9 (12 rows), k=8 (51 rows), k>=8 (63 rows)
    def gf2_rank(M):
        M = M.copy() & 1
        r = 0
        m, n = M.shape
        for c_i in range(n):
            piv = None
            for i in range(r, m):
                if M[i, c_i]:
                    piv = i; break
            if piv is None:
                continue
            M[[r, piv]] = M[[piv, r]]
            for i in range(m):
                if i != r and M[i, c_i]:
                    M[i] ^= M[r]
            r += 1
        return r

    X_aug = np.column_stack([np.ones(255, dtype=np.int64), X_post])
    print("GF(2) affine rank on k=9 (12 rows):", gf2_rank(X_aug[k_route == 9]))
    print("GF(2) affine rank on k=8 (51 rows):", gf2_rank(X_aug[k_route == 8]))
    print("GF(2) affine rank on k>=8 (63 rows):", gf2_rank(X_aug[k_route >= 8]))
    print("GF(2) affine rank on all 255 rows:", gf2_rank(X_aug))

    # Inspect r=0 at k=9 (x=4..15): what are d[0..5] and w bits?
    idx9 = np.flatnonzero(k_route == 9)
    print("\n=== k=9 (x=4..15) r=0 LANE VALUES ===")
    # At k=9, r=0: (0 - 9) & 3 = 3! So d[g] = (y >> (4*g + 3)) & 1 for g=0..5!
    y9 = y[idx9]
    d9 = np.column_stack([(y9 >> (4*g + 3)) & 1 for g in range(6)])
    print("x9:", x[idx9].tolist())
    print("y9:", [int(v0) for v0 in y9])
    for g in range(6):
        print(f"  d[{g}] (y[{4*g+3}]): {d9[:, g].tolist()}")
    diffs = np.column_stack([d9[:, g] ^ d9[:, (g - 1) % 6] for g in range(6)])
    print("diffs d[g]^d[g-1] columns:")
    for g in range(6):
        print(f"  d[{g}]^d[{(g-1)%6}]: {diffs[:, g].tolist()} (sum={int(diffs[:, g].sum())})")
    print("GF(2) rank of 6 diff columns on k=9:", gf2_rank(diffs))

    # Also check discrepancy between p=3 and p=2 on j=4,8,12,16,20,24,28,32!
    w9_true = R.observable(y9, np.full_like(y9, 9))
    # What if p=2 (l'=0, h=1)?
    # j=4: d1; j=8: d0; j=12: d1; j=16: d2; j=20: d3; j=24: d4; j=28: d5; j=32: J=0
    p2_vals = [d9[:, 1], d9[:, 0], d9[:, 1], d9[:, 2], d9[:, 3], d9[:, 4], d9[:, 5], np.zeros(12, dtype=np.int64)]
    p3_vals = [(w9_true >> (4*g)) & 1 for g in range(1, 9)]
    print("\np=3 vs p=2 discrepancy on k=9 (j=4,8,12,16,20,24,28,32):")
    disc_p2 = []
    for g_i, (a2, a3) in enumerate(zip(p2_vals, p3_vals), start=1):
        dd = a2 ^ a3
        disc_p2.append(dd)
        print(f"  g={g_i} (j={4*g_i:2d}): p3={a3.tolist()} diff_p2={dd.tolist()} (wt={int(dd.sum())})")
    disc_p2 = np.column_stack(disc_p2)
    print("GF(2) rank of p3^p2 (8 cols):", gf2_rank(disc_p2))
    print("GF(2) rank of p3^p2 with const-1:", gf2_rank(np.column_stack([np.ones(12, dtype=np.int64), disc_p2])))

    # Also check discrepancy vs p=1 (l=1, h'=0):
    # j=4: d0; j=8: d1; j=12: d2; j=16: d3; j=20: d4; j=24: d5; j=28: J=0; j=32: 0
    p1_vals = [d9[:, 0], d9[:, 1], d9[:, 2], d9[:, 3], d9[:, 4], d9[:, 5], np.zeros(12, dtype=np.int64), np.zeros(12, dtype=np.int64)]
    disc_p1 = np.column_stack([a1 ^ a3 for a1, a3 in zip(p1_vals, p3_vals)])
    print("p=3 vs p=1 weights:", [int(disc_p1[:, i].sum()) for i in range(8)], "rank:", gf2_rank(disc_p1))

    # Also check discrepancy vs p=0 (l'=0, h'=0):
    # j=4: d1; j=8: d2; j=12: d3; j=16: d4; j=20: d5; j=24: J=0; j=28: 0; j=32: 0
    p0_vals = [d9[:, 1], d9[:, 2], d9[:, 3], d9[:, 4], d9[:, 5], np.zeros(12, dtype=np.int64), np.zeros(12, dtype=np.int64), np.zeros(12, dtype=np.int64)]
    disc_p0 = np.column_stack([a0 ^ a3 for a0, a3 in zip(p0_vals, p3_vals)])
    print("p=3 vs p=0 weights:", [int(disc_p0[:, i].sum()) for i in range(8)], "rank:", gf2_rank(disc_p0))

    # Check exact p3_vals themselves!
    P3_mat = np.column_stack(p3_vals)
    print("p=3 raw weights:", [int(P3_mat[:, i].sum()) for i in range(8)], "rank:", gf2_rank(P3_mat))

    # Also check affine_erase hits in END!
    print("\n=== AFFINE_ERASE HITS ===")
    for k_i, v_i in sorted(hits.items()):
        print(f"  line {k_i}: {v_i}")

if __name__ == "__main__":
    main()
