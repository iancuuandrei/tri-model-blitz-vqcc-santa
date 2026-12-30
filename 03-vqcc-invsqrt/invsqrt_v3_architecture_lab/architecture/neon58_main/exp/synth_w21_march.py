# SPDX-License-Identifier: Apache-2.0
"""Single-direction LSB prefix-reach march + direct w21 / H0 / D0 / w22 synthesis.
Also tests sharing 1..2 hidden ANDs between Q00, Q01, Q10, Q11 to push total w21 <= 10.5 T!"""
import sys, time, random, json
import numpy as np
sys.path.insert(0, str(__file__.rsplit("exp", 1)[0]))
from exp.find_w21_circuit import get_w21_data, bitvecs, eval_aff, quad_solve_min_rank, factor_quadratic, eval_poly_from_best
from exp.synth_w21_deep import lsb_prefix_reach, test_gate_prefix

def march_search(name, pts_o, y_o, n, n_hidden=5, budget_s=10.0, beam_w=16, seed=1, want_tot=None):
    t0 = time.time()
    rng = random.Random(seed)
    m = len(pts_o)
    ones, xs, yt = bitvecs(pts_o, y_o, n)
    p0, _, _ = lsb_prefix_reach(ones, xs, yt, m)
    if p0 == m:
        rk, bsol, dd, pairs = quad_solve_min_rank(ones, xs, yt, 11)
        return (rk, 0, rk, [], bsol, dd, pairs)
    beam = [(p0, list(xs), [])]
    best = None
    for depth in range(1, n_hidden + 1):
        next_cands = []
        for _, ws, gates in beam:
            if time.time() - t0 > budget_s: break
            d = len(ws)
            _, base_b, base_z = lsb_prefix_reach(ones, ws, yt, m)
            ntry = 500 if depth < n_hidden else 2500
            seen_g = set()
            for t in range(ntry):
                if time.time() - t0 > budget_s: break
                if t < 80 and d <= 12:
                    i1, i2 = rng.sample(range(d), 2)
                    ma = (1 << (i1 + 1)) | rng.getrandbits(1)
                    mb = (1 << (i2 + 1)) | rng.getrandbits(1)
                    if rng.getrandbits(1): ma ^= 1 << (rng.randrange(d) + 1)
                    if rng.getrandbits(1): mb ^= 1 << (rng.randrange(d) + 1)
                else:
                    ma = rng.randrange(2, 1 << (d + 1))
                    mb = rng.randrange(2, 1 << (d + 1))
                if (ma & ~1) == (mb & ~1) or (ma >> 1) == 0 or (mb >> 1) == 0: continue
                g = eval_aff(ones, ws, ma) & eval_aff(ones, ws, mb)
                if not g or g == ones or g in seen_g: continue
                seen_g.add(g)
                pr = test_gate_prefix(base_b, base_z, ws, g, m)
                if pr == m:
                    rk, bsol, dd, pairs = quad_solve_min_rank(ones, ws + [g], yt, 10)
                    tot = depth + rk
                    if best is None or tot < best[0]:
                        best = (tot, depth, rk, gates + [(ma, mb)], bsol, dd, pairs)
                        print(f"  [{name}] *** HIT d={depth}, rk={rk} => {tot} T! ({time.time()-t0:.2f}s) ***", flush=True)
                        if want_tot is not None and tot <= want_tot:
                            return best
                elif depth < n_hidden:
                    next_cands.append((pr, ws + [g], gates + [(ma, mb)]))
        if time.time() - t0 > budget_s: break
        next_cands.sort(key=lambda x: -x[0])
        beam = []
        seen_f = set()
        for pr, nws, ng in next_cands:
            fk = frozenset(nws)
            if fk not in seen_f:
                seen_f.add(fk); beam.append((pr, nws, ng))
            if len(beam) >= beam_w: break
        if beam:
            print(f"  [{name}] d={depth} ({time.time()-t0:.2f}s) max_reach={beam[0][0]}/{m}, best={best[0] if best else None}", flush=True)
    return best

if __name__ == "__main__":
    pts, y = get_w21_data()
    # Test 1: H0 (v6=0, 106 pts) sorted descending by v (smooth Q01 first, then Q00!)
    m0 = ((pts >> 6) & 1) == 0
    p0 = (pts[m0] & 63) | (((pts[m0] >> 7) & 1) << 6)
    y0 = y[m0]
    ord0 = np.argsort(-(p0 & 63))
    print("=== 1. H0 (v6=0, 106 pts) single-dir march d=4 ===")
    rh0 = march_search("H0_desc", p0[ord0], y0[ord0], 7, n_hidden=4, budget_s=6.0, beam_w=16, seed=1, want_tot=5)

    # Test 2: D0 = H0 ^ H1 (using saved 5-T H1 from w21_candidates.json!)
    cand = json.load(open("architecture/neon58_main/exp/w21_candidates.json"))
    h1_c = cand["H1"]
    def eval_saved(cdict, pts_arr):
        out = np.zeros(len(pts_arr), dtype=np.int64)
        n = cdict["n"]
        for idx, z in enumerate(pts_arr):
            iz = int(z)
            ws = [(iz >> i) & 1 for i in range(n)]
            for ma, mb in cdict["gates"]:
                va = ma & 1
                for j in range(len(ws)):
                    if (ma >> (j + 1)) & 1: va ^= ws[j]
                vb = mb & 1
                for j in range(len(ws)):
                    if (mb >> (j + 1)) & 1: vb ^= ws[j]
                ws.append(va & vb)
            val = cdict["const"]
            for i in range(len(ws)):
                if (cdict["lin"] >> i) & 1: val ^= ws[i]
            for ma, mb in cdict["prods"]:
                va = ma & 1
                for j in range(len(ws)):
                    if (ma >> (j + 1)) & 1: va ^= ws[j]
                vb = mb & 1
                for j in range(len(ws)):
                    if (mb >> (j + 1)) & 1: vb ^= ws[j]
                val ^= (va & vb)
            out[idx] = val
        return out

    h1_on_p0 = eval_saved(h1_c, p0)
    d0_y = y0 ^ h1_on_p0
    print("\n=== 2. D0 = H0 ^ H1_5T (106 pts) single-dir march d=4 ===")
    rd0 = march_search("D0_desc", p0[ord0], d0_y[ord0], 7, n_hidden=4, budget_s=6.0, beam_w=16, seed=2, want_tot=5)

    # Test 3: Full w21 (191 pts) sorted descending (127 -> 0) AND ascending (0 -> 127) at d=6!
    ord21_d = np.argsort(-(pts & 127))
    ord21_a = np.argsort(pts & 127)
    print("\n=== 3. FULL w21 (191 pts) desc march d=6 ===")
    rw21_d = march_search("w21_desc", pts[ord21_d], y[ord21_d], 8, n_hidden=6, budget_s=8.0, beam_w=14, seed=3, want_tot=8)
    print("\n=== 4. FULL w21 (191 pts) asc march d=6 ===")
    rw21_a = march_search("w21_asc", pts[ord21_a], y[ord21_a], 8, n_hidden=6, budget_s=8.0, beam_w=14, seed=4, want_tot=8)

    def pack(r, n):
        if r is None: return None
        tot, depth, rk, gates, bsol, dd, pairs = r
        const, lin, prods = factor_quadratic(bsol, dd, pairs)
        return dict(tot=tot, depth=depth, rank=rk, gates=gates, const=const, lin=lin, prods=prods, n=n)

    out = dict(H0=pack(rh0, 7), D0=pack(rd0, 7), w21_d=pack(rw21_d, 8), w21_a=pack(rw21_a, 8))
    open("architecture/neon58_main/exp/w21_march_winners.json", "w").write(json.dumps(out, indent=2))
    print("\nSUMMARY:", {k: (v["tot"], f"d={v['depth']},r={v['rank']}") if v else None for k, v in out.items()})
