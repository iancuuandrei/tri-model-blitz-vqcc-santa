# SPDX-License-Identifier: Apache-2.0
"""Prefix-reach (LSB echelon) & multi-order beam/annealing synthesizer for w21(v0..6, w20)
and verification on w22 (known 6 T) and SPEC[13] (known 5 T)."""
import sys, time, random, json
import numpy as np
sys.path.insert(0, str(__file__.rsplit("exp", 1)[0]))
from exp.find_w21_circuit import get_w21_data, bitvecs, eval_aff, quad_solve_min_rank, factor_quadratic

def lsb_prefix_reach(ones, ws, yt, m):
    """Exact maximum prefix length p in [0..m] such that yt[0..p-1] lies in quad_span(ws)!
    Uses LSB Gaussian elimination: pivot on lowest set bit."""
    basis = {}
    def ins(w):
        while w:
            lsb = w & -w
            p = lsb.bit_length() - 1
            if p not in basis:
                basis[p] = w; return
            w ^= basis[p]
    ins(ones)
    for w in ws: ins(w)
    d = len(ws)
    for i in range(d):
        wi = ws[i]
        for j in range(i + 1, d):
            ins(wi & ws[j])
    z = yt
    while z:
        lsb = z & -z
        p = lsb.bit_length() - 1
        if p not in basis:
            return p, basis, z
        z ^= basis[p]
    return m, basis, 0

def test_gate_prefix(base_basis, base_z, ws, g, m):
    """Incremental LSB-pivot check: returns exact new prefix reach p in [0..m]!"""
    extra = {}
    def ins(w):
        while w:
            lsb = w & -w
            p = lsb.bit_length() - 1
            if p in base_basis: w ^= base_basis[p]
            elif p in extra: w ^= extra[p]
            else: extra[p] = w; return
    ins(g)
    for w in ws:
        ins(g & w)
    z = base_z
    while z:
        lsb = z & -z
        p = lsb.bit_length() - 1
        if p in base_basis: z ^= base_basis[p]
        elif p in extra: z ^= extra[p]
        else: return p
    return m

def prefix_beam_search(name, pts_ordered, y_ordered, n, n_hidden=5, budget_s=15.0, beam_w=16, seed=42, want_tot=None):
    t0 = time.time()
    rng = random.Random(seed)
    m = len(pts_ordered)
    ones, xs, yt = bitvecs(pts_ordered, y_ordered, n)
    p0, _, _ = lsb_prefix_reach(ones, xs, yt, m)
    print(f"[{name}] n={n}, m={m}, depth=0 prefix_reach={p0}/{m}", flush=True)
    if p0 == m:
        rk, bsol, dd, pairs = quad_solve_min_rank(ones, xs, yt, 11)
        return (rk, 0, rk, [], bsol, dd, pairs)

    # Also score reverse order to avoid overfitting to one end!
    pts_rev = pts_ordered[::-1]
    y_rev = y_ordered[::-1]
    ones_r, xs_r, yt_r = bitvecs(pts_rev, y_rev, n)

    beam = [(p0, list(xs), list(xs_r), [])]
    best = None

    for depth in range(1, n_hidden + 1):
        next_cands = []
        for _, ws, wsr, gates in beam:
            if time.time() - t0 > budget_s: break
            d = len(ws)
            _, base_b, base_z = lsb_prefix_reach(ones, ws, yt, m)
            _, base_br, base_zr = lsb_prefix_reach(ones_r, wsr, yt_r, m)
            ntry = 400 if depth < n_hidden else 2000
            seen_g = set()
            for t in range(ntry):
                if time.time() - t0 > budget_s: break
                if t < 60 and d <= 12:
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
                        print(f"  [{name}] *** EXACT HIT d={depth}, rk={rk} => {tot} T! ({time.time()-t0:.2f}s) ***", flush=True)
                        if want_tot is not None and tot <= want_tot:
                            return best
                elif depth < n_hidden:
                    gr = eval_aff(ones_r, wsr, ma) & eval_aff(ones_r, wsr, mb)
                    pr_r = test_gate_prefix(base_br, base_zr, wsr, gr, m)
                    # Score combines forward reach + reverse reach (encourages global reduction!)
                    sc = pr + pr_r
                    next_cands.append((sc, pr, pr_r, ws + [g], wsr + [gr], gates + [(ma, mb)]))
        if time.time() - t0 > budget_s: break
        next_cands.sort(key=lambda x: -x[0])
        beam = []
        seen_f = set()
        for sc, pr, pr_r, nws, nwsr, ng in next_cands:
            fk = frozenset(nws)
            if fk not in seen_f:
                seen_f.add(fk); beam.append((sc, nws, nwsr, ng))
            if len(beam) >= beam_w: break
        if beam:
            top = next_cands[0]
            print(f"  [{name}] d={depth} ({time.time()-t0:.2f}s) best_reach=(fwd={top[1]}, rev={top[2]})/{m}, best_tot={best[0] if best else None}", flush=True)
    return best

if __name__ == "__main__":
    # 1. Sanity check on w22 (7 vars, 95 pts) — does prefix_beam_search find <= 6 T?
    from exp.synth_w21 import get_expanded_prefix, truth_table
    v, u, R, S = get_expanded_prefix()
    vbits = [(v >> i) & 1 for i in range(7)]
    pw22, yw22 = truth_table(vbits[1:] + [S[12]], S[13])
    # Sort by v descending (smooth -> steep)
    ord22 = np.argsort(-(pw22 & 63))
    print("=== SANITY CHECK: w22 (current=6 T) ===")
    rw22 = prefix_beam_search("w22", pw22[ord22], yw22[ord22], 7, n_hidden=3, budget_s=5.0, beam_w=12, seed=1, want_tot=5)

    # 2. MAIN TARGET: w21 (8 vars, 191 pts)! Sort by v descending (127 -> 0)!
    pts, y = get_w21_data()
    ord21 = np.argsort(-(pts & 127))
    pts_o, y_o = pts[ord21], y[ord21]
    print("\n=== MAIN TARGET: w21 (n=8, care=191) depth=4, 5, 6 ===")
    best_w21 = None
    for sd in (1, 2):
        r = prefix_beam_search(f"w21_s{sd}", pts_o, y_o, 8, n_hidden=6, budget_s=12.0, beam_w=12, seed=sd, want_tot=8)
        if r and (best_w21 is None or r[0] < best_w21[0]):
            best_w21 = r
            if best_w21[0] <= 8: break

    # 3. Also test H0 (v6=0, 106 pts) at depth=4!
    m0 = ((pts >> 6) & 1) == 0
    p0 = (pts[m0] & 63) | (((pts[m0] >> 7) & 1) << 6)
    y0 = y[m0]
    ord0 = np.argsort(-(p0 & 63))
    print("\n=== TARGET H0 (v6=0, n=7, care=106) depth=4 ===")
    rh0 = prefix_beam_search("H0_d4", p0[ord0], y0[ord0], 7, n_hidden=4, budget_s=8.0, beam_w=12, seed=1, want_tot=5)

    def pack(r, n):
        if r is None: return None
        tot, depth, rk, gates, bsol, dd, pairs = r
        const, lin, prods = factor_quadratic(bsol, dd, pairs)
        return dict(tot=tot, depth=depth, rank=rk, gates=gates, const=const, lin=lin, prods=prods, n=n)

    saved = dict(w22=pack(rw22, 7), w21=pack(best_w21, 8), H0=pack(rh0, 7))
    open("architecture/neon58_main/exp/w21_deep_winners.json", "w").write(json.dumps(saved, indent=2))
    print("\nDONE:", {k: (v["tot"], f"d={v['depth']},r={v['rank']}") if v else None for k, v in saved.items()})
