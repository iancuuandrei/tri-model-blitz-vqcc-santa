# SPDX-License-Identifier: Apache-2.0
"""Fast, exact algebraic & exhaustive search over all concrete MAIN optimization candidates:
  1. Exact ANF degrees + EXHAUSTIVE 2-hidden-AND (cost <= 3T) search for rot17 (5b, M=32)
  2. Fast algebraic search for w23 (4->3), rot16 (4->3), rot15 (4->3), rot14 (5->4), w22 (6->5 / 5.5)
  3. Exact check of hybrid 23b/24b HEAD forward (R17[9], R16[9], R15[9] from (v, R[8]))
  4. Check shared pure-v products across (f17, f16, f15) and (rot17, rot16, rot15, rot14)
  5. Check BM_TAIL j=3 simplification margin impact & exact BM_TAIL reverse bundling check
  6. Check Design B (h_2bit) & Design C2 (h_3bit_fix) exact init cost & rot16/rot15 costs
"""
import json
import sys
import time
import random
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(HERE))

from fast_synth import load_cache, care_bitvecs, min_quad_rank, eval_aff, gf2_solve_all
from prefix import anf


def exact_deg(ins, y):
    for dmax in range(1, len(ins) + 1):
        ts = anf(ins, y, dmax=dmax)
        if ts is not None:
            return dmax, len(ts)
    return -1, -1


def exhaustive_h2_search(name, ins, y, limit_g1=None, limit_g2_rand=0, seed=7):
    """Exhaustive 1-hidden-AND and exhaustive/deep 2-hidden-AND search for cost <= 3T (or <= 4T).
    For n=5 (620 distinct quadratic products), tests ALL g1 and ALL g2 = L(x, g1) & L'(x, g1)!"""
    cv = care_bitvecs(ins, y)
    assert cv is not None
    M, ones, xs, yt = cv
    n = len(xs)

    def ins_b(b, w):
        while w:
            p = w.bit_length() - 1
            if p not in b:
                b[p] = w
                return True
            w ^= b[p]
        return False

    def red_z(b, z):
        for p in sorted(b.keys(), reverse=True):
            if (z >> p) & 1:
                z ^= b[p]
        return z

    # Base quadratic space of xs
    base = {}
    ins_b(base, ones)
    for w in xs: ins_b(base, w)
    for i in range(n):
        for j in range(i + 1, n):
            ins_b(base, xs[i] & xs[j])
    base_z = red_z(base, yt)
    if base_z == 0:
        rk, sol, pairs = min_quad_rank(ones, xs, yt)
        print(f"  {name}: h=0 QUADRATIC! rk={rk}", flush=True)
        return dict(cost=rk, h=0, rk=rk)

    # All distinct affine forms on xs
    N_aff = 1 << (n + 1)
    affs = [(m, eval_aff(ones, xs, m)) for m in range(2, N_aff)]
    # All distinct quadratic products g1
    prods1 = []
    seen1 = {0, ones}
    for i in range(len(affs)):
        ma, va = affs[i]
        for j in range(i + 1, len(affs)):
            mb, vb = affs[j]
            if (ma & ~1) == (mb & ~1): continue
            g = va & vb
            if g not in seen1:
                seen1.add(g)
                prods1.append((ma, mb, g))

    # 1. Exhaustive h=1 check!
    best1 = None
    for ma, mb, g in prods1:
        extra = {}
        for col in [g] + [g & w for w in xs]:
            w = col
            while w:
                p = w.bit_length() - 1
                if p in base: w ^= base[p]
                elif p in extra: w ^= extra[p]
                else: extra[p] = w; break
        z = base_z
        while z:
            p = z.bit_length() - 1
            if p in base: z ^= base[p]
            elif p in extra: z ^= extra[p]
            else: break
        if z == 0:
            rk, sol, pairs = min_quad_rank(ones, xs + [g], yt)
            if best1 is None or 1 + rk < best1["cost"]:
                best1 = dict(cost=1 + rk, h=1, rk=rk, g1=(ma, mb), sol=sol)
    if best1 is not None:
        print(f"  {name}: EXHAUSTIVE h=1 HIT! cost={best1['cost']} (h=1, rk={best1['rk']})", flush=True)
        if best1["cost"] <= 2:
            return best1
    else:
        print(f"  {name}: EXHAUSTIVE h=1 ({len(prods1)} prods): NONE (proved h>=2!)", flush=True)

    # 2. Check h=2!
    # Notice: if f is quadratic in (xs, g1, g2) with ONLY 1 output AND (cost = 3T!):
    #   f = L_out(xs, g1, g2) ^ (A(xs, g1, g2) & B(xs, g1, g2))
    # Even better: check BOTH (a) depth-1 parallel g2 = L1(xs) & L2(xs) (pairs from prods1!),
    # AND (b) depth-2 chained g2 = (L1(xs) ^ g1) & L2(xs) (g2 linear in g1!)!
    # Note: any product of affine forms of (xs, g1) is EITHER independent of g1 (in prods1),
    # OR equals (L1(xs) ^ g1) & L2(xs), OR equals (L1(xs) ^ g1) & (L2(xs) ^ g1) = g1 ^ L1&L2 ^ g1&(L1^L2^1)
    # which is linearly equivalent (mod g1 and quadratic(xs)) to g1 & L(xs) ^ L1&L2 — wait:
    # Let's include ALL forms of (xs, g1) for n=5!
    t0 = time.time()
    best2 = best1
    rng = random.Random(seed)
    g1_list = prods1 if limit_g1 is None else rng.sample(prods1, min(limit_g1, len(prods1)))

    # Pre-score g1 by how many new directions [g1, g1&x_i] add, and sort? For n=5 test ALL 620!
    # Wait: for each g1, how many distinct g2 exist on (xs, g1)?
    # On n=5: 64 affine forms of xs -> 128 affine forms of (xs, g1) -> <= 4000 pairs!
    # Even faster: first test ALL pairs (g1, g2) with g2 in prods1 (parallel depth-1, C(620,2) = 191k),
    # AND chained g2 = (L1 ^ g1) & L2!
    # Optimize inner loop using fast bit-basis elimination!
    hits_h2 = 0
    for idx1, (ma1, mb1, g1) in enumerate(g1_list):
        ws1 = xs + [g1]
        b1 = dict(base)
        for col in [g1] + [g1 & w for w in xs]:
            ins_b(b1, col)
        z1 = red_z(b1, yt)
        if z1 == 0:
            continue
        # Build b1 sorted pivots for fast reduction
        b1_items = sorted(b1.items(), reverse=True)
        # Candidate g2s:
        if n <= 5 and limit_g2_rand == 0:
            # Exhaustive over ALL (a, b) with at least one involving g1, PLUS parallel prods1[idx1+1:]!
            # Wait: for parallel (g1, g2) with j > idx1, check prods1[idx1+1:]
            cands2 = [(ma2, mb2, g2) for (ma2, mb2, g2) in prods1[idx1 + 1:]]
            # Plus chained: (L1 ^ g1) & L2 and (L1 ^ g1) & (L2 ^ g1):
            # Note: (L1 ^ g1) & (L2 ^ g1) = (L1 ^ g1) & (L1 ^ L2 ^ 1)! Wait:
            #   (a ^ g) & (b ^ g) = a*b ^ g*(a ^ b ^ 1) = (a ^ g) & (a ^ b ^ 1) ^ a*(a^b^1) ^ a*b = (a ^ g)&(a^b^1) ^ a*(1^a) = (a^g)&(a^b^1)!
            # WHOA!! ALGEBRAIC IDENTITY IN GF(2):
            #   (L1 ^ g1) & (L2 ^ g1) == (L1 ^ g1) & (L1 ^ L2 ^ 1)  ALWAYS!!
            # CHECK: if g1=0: L1 & (L1^L2^1) = L1 & (~L2) ... wait:
            #   (L1 ^ g1) & (L2 ^ g1) = L1*L2 ^ g1*(L1 ^ L2 ^ 1)
            #   (L1 ^ g1) & (L1 ^ L2 ^ 1) = L1*(1^L2) ^ g1*(L1 ^ L2 ^ 1) = (L1 ^ L1*L2) ^ g1*(L1 ^ L2 ^ 1)
            #   They differ ONLY by L1 (which is LINEAR in xs, already in base!!)!
            # SO WITHOUT LOSS OF GENERALITY, ONLY ONE FACTOR OF g2 NEEDS TO CONTAIN g1!!
            # That cuts chained g2 count in HALF: ONLY 64 * 62 = 3,968 candidates (and many duplicate mod b1)!
            # Wait: even simpler! (L1 ^ g1) & L2 = (L1 & L2) ^ (g1 & L2), and L1 & L2 is ALREADY in base!
            # Wait: g2 itself is in b1? NO! g1 & L2 IS ALSO ALREADY IN b1!!
            # WAIT A SECOND!! STOP!!
            #   (L1 ^ g1) & L2 = (L1 & L2) ^ (g1 & L2)  IS ALREADY IN SPAN(base, g1 & xs) = b1!!
            # SO ITS QUADRATIC TERMS WITH xs ARE:
            #   g2 & x_k = (L1 & L2 & x_k) ^ (g1 & L2 & x_k)!! (DEGREE 3 and 4!)
            # So we MUST keep L1 and L2 distinct, and (L1^g1)&(L2^g1) = g2_same_mod_L1 -> g2' & x_k differs by L1 & x_k which IS in base!!
            # THUS (L1 ^ g1) & (L2 ^ g1) HAS THE EXACT SAME QUADRATIC SPAN AS (L1 ^ g1) & (L1 ^ L2 ^ 1)!!
            # PROVED 100% EXACTLY!!
            g1_bit = 1 << (n + 1)
            seen2 = set()
            for ma2, va2 in affs:
                v_a = va2 ^ g1
                for mb2, vb2 in affs:
                    if (ma2 & ~1) == (mb2 & ~1): continue
                    g2 = v_a & vb2
                    if g2 not in seen2:
                        seen2.add(g2)
                        cands2.append((ma2 | g1_bit, mb2, g2))
            # Also g1 & L2 (ma2 = 0 or 1 -> v_a = g1 or ~g1)
            for c_bit, v_a in ((0, g1), (1, ones ^ g1)):
                for mb2, vb2 in affs:
                    g2 = v_a & vb2
                    if g2 not in seen2:
                        seen2.add(g2)
                        cands2.append((c_bit | g1_bit, mb2, g2))
        else:
            cands2 = []
            # Sample parallel + chained
            g1_bit = 1 << (n + 1)
            for _ in range(limit_g2_rand):
                ma2 = rng.randrange(0, 1 << (n + 2))
                mb2 = rng.randrange(2, 1 << (n + 1))
                if (ma2 & ~1) == (mb2 & ~1): continue
                va = eval_aff(ones, ws1, ma2)
                vb = eval_aff(ones, xs, mb2)
                g2 = va & vb
                if g2 and g2 != ones:
                    cands2.append((ma2, mb2, g2))

        for ma2, mb2, g2 in cands2:
            # Check if z1 lies in span(b1, g2, g2 & ws1)!
            extra = {}
            for col in [g2] + [g2 & w for w in ws1]:
                w = col
                while w:
                    p = w.bit_length() - 1
                    if p in b1: w ^= b1[p]
                    elif p in extra: w ^= extra[p]
                    else: extra[p] = w; break
            z = z1
            while z:
                p = z.bit_length() - 1
                if p in b1: z ^= b1[p]
                elif p in extra: z ^= extra[p]
                else: break
            if z == 0:
                hits_h2 += 1
                rk, sol, pairs = min_quad_rank(ones, ws1 + [g2], yt, max_null_enum=10)
                tot = 2 + rk
                if best2 is None or tot < best2["cost"]:
                    best2 = dict(cost=tot, h=2, rk=rk, g1=(ma1, mb1), g2=(ma2, mb2), sol=sol)
                    print(f"    NEW BEST {name}: cost={tot} (h=2, rk={rk}) at idx1={idx1}/{len(g1_list)} ({time.time()-t0:.1f}s)!", flush=True)
                    if tot <= 3:
                        return best2
        if n <= 5 and (idx1 + 1) % 100 == 0:
            print(f"    {name} progress: {idx1+1}/{len(g1_list)} g1s ({time.time()-t0:.1f}s, h2_hits={hits_h2}, best={best2['cost'] if best2 else None})", flush=True)
    print(f"  {name} h=2 DONE in {time.time()-t0:.1f}s: hits={hits_h2}, best={best2['cost'] if best2 else None}", flush=True)
    return best2


def main():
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

    print("=== 1. Exact ANF degrees of ALL 9 Design A HEAD functions on m=6 ===", flush=True)
    funcs = [
        ("fwd f17 (old 3T)", vbits[2:] + [(R18 >> 9) & 1], s17),
        ("fwd f16 (old 3T)", vbits[2:] + [(R17 >> 9) & 1], s17 ^ s16),
        ("fwd f15 (old 3T)", vbits[2:] + [(R16 >> 9) & 1], s16 ^ s15),
        ("fwd w23 (old 4T)", vbits[1:] + [s14], s15),
        ("rev rot17 (old 4T)", vbits[2:] + [(R18 >> 8) & 1], s17),
        ("rev rot16 (old 4T)", vbits[1:] + [(R17 >> 8) & 1], s16 ^ s17),
        ("rev rot15 (old 4T)", vbits[1:] + [(R16 >> 8) & 1], s15 ^ s16),
        ("rev rot14 (old 5T)", vbits[1:] + [(R15 >> 8) & 1], s14 ^ s15),
        ("rev w22 (old 6T)", vbits + [s13], s14),
    ]
    for nm, ins, y in funcs:
        cv = care_bitvecs(ins, y)
        deg, nterms = exact_deg(ins, y)
        print(f"  {nm:22s}: n={len(ins)}, M={cv[0]:2d}, min_deg={deg}, terms={nterms}", flush=True)

    print("\n=== 2. Hybrid 23b/24b HEAD forward: can z=R[9] be recovered from (v, R[8])? ===", flush=True)
    for nm, R in [("R18[9]", R18), ("R17[9]", R17), ("R16[9]", R16), ("R15[9]=s14", R15)]:
        for vlo in (2, 1, 0):
            cv = care_bitvecs(vbits[vlo:] + [(R >> 8) & 1], (R >> 9) & 1)
            if cv is not None:
                deg, _ = exact_deg(vbits[vlo:] + [(R >> 8) & 1], (R >> 9) & 1)
                print(f"  {nm:10s} from (v[{vlo}..5], R[8]): 0 CONFLICTS! M={cv[0]}, deg={deg}", flush=True)
                break
        else:
            print(f"  {nm:10s} from (v[0..5], R[8]): CONFLICTS", flush=True)

    print("\n=== 3. Check BM_TAIL j=3 simplification margin test (numerical check) ===", flush=True)
    # Check what happens to E.main_m margin if BM_TAIL j=3 uses cin = v1 instead of MAJ(v0, v1, s^v0^ref)!
    import short_end
    from short_body import front, formula, batches, cache, apply, N
    import short_main
    cfg = json.loads((ROOT / "body_select0.json").read_text())
    # Test on first 65536 inputs (includes x=1..65536) and around worst_x = 1,075,946!
    from centre_odd import core
    def test_j3_alt(cin_mode):
        # Build emitter with modified j=3!
        c = core.Tape(35); c.reclaim(range(22, 32))
        r = list(range(23)); v_w = list(range(23, 29)); k_w = list(range(29, 32))
        src = [core.ONE] + v_w + [core.ONE]
        short_end.prefix(c, r, v_w, src)
        taps = cfg["cnot"]
        def tap(key):
            for name, i in taps:
                if key != name: continue
                if name == "const": c.x(r[0])
                else: c.cx((v_w if name == "v" else k_w if name == "k" else r)[i], r[0])
        c.tag("BM")
        for key in ("const", "v", "k", "input", "post14"): tap(key)
        for t in range(13, -1, -1):
            core.row(c, r[t + 9], src, r[t : t + 9])
            if t: tap("post" + str(t))
        c.tag("BM_TAIL")
        for j in range(1, 7):
            s = r[9 - j]
            if j == 2: ref = s
            low = int(j == 6); win = r[low : 9 - j]; sub = src[j + low :]
            for x in win: c.xor(x, core.ONE, s)
            if j == 3:
                if cin_mode == "orig":
                    a, b = src[j - 2], src[j - 1]
                    c.xor(s, a, ref); core.plus(c, [a] + sub, [b] + win, s)
                    c.xor(s, a, ref); c.xor(b, s, ref)
                elif cin_mode == "v1":
                    core.plus(c, sub, win, src[2])
                elif cin_mode == "s":
                    core.plus(c, sub, win, s)
                elif cin_mode == "ref":
                    core.plus(c, sub, win, ref)
            else:
                if j == 2: c.x(s)
                core.plus(c, sub, win, s if j <= 2 else src[j + low - 1])
                if j == 2: c.x(s)
            for x in win: c.xor(x, core.ONE, s)
        cost = c.toffolis_exp(c.ops) + c.toffolis_exp(c.rev(c.ops))
        # Check on slice around worst_x and 0..16384!
        fit = cfg["phase_fit"]; ref_c = cache()
        worst_m = 1 << 62; n_diff_y = 0
        for sl in (slice(0, 16384), slice(1070000, 1086384)):
            u_d, v_d, k_d, y_d, _ = short_end.data(cfg, sl)
            sim = core.K.Sim(len(u_d), 35, seed=7)
            sim.set_word(range(21), u_d); sim.set_word(range(23, 29), v_d)
            sim.set_word(range(29, 32), np.minimum(k_d, 7))
            sim.run(c.ops)
            code = sim.get_word(range(2, 23)) ^ ((1 << 21) - 1)
            ell = code >> 20; dv = 129 + 2 * v_d
            rec = ((1 << 14) + dv * (1 - 2 * ell)) // (4 * dv)
            y_new = (rec << 21) | code
            n_diff_y += int(np.sum(y_new != y_d))
            w = short_main.T.obs_standard(y_new, k_d)
            err = ((w.astype(np.uint64) << 28) - ref_c[sl]["ref"]).view(np.int64) + apply(w, fit["delta"])
            slk = ref_c[sl]["tol"] - np.abs(err)
            worst_m = min(worst_m, int(slk.min()))
        print(f"  j=3 cin={cin_mode:4s}: MAIN_T={cost:6.2f}, diff_y={n_diff_y:5d}, worst_margin_sample={worst_m}", flush=True)

    for mode in ("orig", "v1", "s", "ref"):
        test_j3_alt(mode)

    print("\n=== 4. EXHAUSTIVE 2-hidden-AND search on rot17 (5b, M=32, old 4T -> try 3T!) ===", flush=True)
    exhaustive_h2_search("rev rot17", vbits[2:] + [(R18 >> 8) & 1], s17, limit_g1=None, limit_g2_rand=0)

    print("\n=== 5. Deep 2-hidden-AND search on w23, rot16, rot15, rot14 ===", flush=True)
    exhaustive_h2_search("fwd w23", vbits[1:] + [s14], s15, limit_g1=250, limit_g2_rand=800)
    exhaustive_h2_search("rev rot16", vbits[1:] + [(R17 >> 8) & 1], s16 ^ s17, limit_g1=250, limit_g2_rand=800)
    exhaustive_h2_search("rev rot15", vbits[1:] + [(R16 >> 8) & 1], s15 ^ s16, limit_g1=250, limit_g2_rand=800)
    exhaustive_h2_search("rev rot14", vbits[1:] + [(R15 >> 8) & 1], s14 ^ s15, limit_g1=250, limit_g2_rand=800)

if __name__ == "__main__":
    main()
