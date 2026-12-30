# SPDX-License-Identifier: Apache-2.0
"""Targeted algebraic synthesis for Design A non-tight HEAD functions (rot14, w22, rot15, w23)
and END restore functions (q18, q19), PLUS exact Design D / C / B cost-component measurement."""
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


def build_quad_basis(ones, xs):
    b = {}
    def ins(w):
        while w:
            p = w.bit_length() - 1
            if p not in b:
                b[p] = w
                return True
            w ^= b[p]
        return False
    ins(ones)
    for w in xs: ins(w)
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            ins(xs[i] & xs[j])
    return b


def red_vec(b, z):
    for p in sorted(b.keys(), reverse=True):
        if (z >> p) & 1:
            z ^= b[p]
    return z


def smart_h3_search(name, ins, y, target_cost=4, n_g1=80, n_g2=80, n_g3=400, seed=42):
    """Algebraic-pruned search for 3 hidden ANDs + low symplectic rank (e.g. rot14: 4T = h3+rk1; w22: 5T = h3+rk2).
    Key speedups:
      1. Filter g1 by quadratic-space rank gain (prefer g1 adding maximum new degree-3 directions).
      2. For each g2, filter by degree-4 space gain.
      3. For g3, ONLY keep g3 whose linear/quadratic span with (xs, g1, g2) contains yt!
      4. Also test g3 = (L1 & L2) on xs directly (depth-1) AND chained g3 involving g1, g2!
    """
    cv = care_bitvecs(ins, y)
    assert cv is not None
    M, ones, xs, yt = cv
    n = len(xs)
    rng = random.Random(seed)
    t0 = time.time()

    base = build_quad_basis(ones, xs)
    base_z = red_vec(base, yt)
    if base_z == 0:
        rk, sol, _ = min_quad_rank(ones, xs, yt)
        print(f"  {name}: h=0 rk={rk}!", flush=True)
        return dict(cost=rk, h=0, rk=rk)

    # Generate rich pool of quadratic products on xs (all low-weight + random)
    affs = []
    for m in range(2, 1 << (n + 1)):
        if n <= 6 or (m >> 1).bit_count() <= 3:
            affs.append((m, eval_aff(ones, xs, m)))
    prods = []
    seen = {0, ones}
    if len(affs) <= 130:
        for i in range(len(affs)):
            ma, va = affs[i]
            for j in range(i + 1, len(affs)):
                mb, vb = affs[j]
                if (ma & ~1) == (mb & ~1): continue
                g = va & vb
                if g not in seen:
                    seen.add(g); prods.append((ma, mb, g))
    else:
        for _ in range(4000):
            i = rng.randrange(len(affs)); j = rng.randrange(len(affs))
            if i == j: continue
            ma, va = affs[i]; mb, vb = affs[j]
            if (ma & ~1) == (mb & ~1): continue
            g = va & vb
            if g not in seen:
                seen.add(g); prods.append((ma, mb, g))

    # Score g1 by how many new dimensions [g1] + [g1 & x] add to base!
    scored1 = []
    for ma, mb, g in prods:
        extra = {}
        for col in [g] + [g & w for w in xs]:
            w = col
            while w:
                p = w.bit_length() - 1
                if p in base: w ^= base[p]
                elif p in extra: w ^= extra[p]
                else: extra[p] = w; break
        if len(extra) > 0:
            scored1.append((len(extra), ma, mb, g))
    scored1.sort(key=lambda x: -x[0])
    # Mix top-gain + random from top half
    top_half = scored1[: max(len(scored1) // 2, n_g1)]
    pick1 = scored1[: n_g1 // 2] + rng.sample(top_half[n_g1 // 2 :], min(n_g1 - n_g1 // 2, max(0, len(top_half) - n_g1 // 2)))

    best = None
    h3_hits = 0
    for idx1, (_, ma1, mb1, g1) in enumerate(pick1):
        ws1 = xs + [g1]
        b1 = dict(base)
        for col in [g1] + [g1 & w for w in ws1]:
            w = col
            while w:
                p = w.bit_length() - 1
                if p not in b1: b1[p] = w; break
                w ^= b1[p]
        z1 = red_vec(b1, yt)
        if z1 == 0:
            rk, sol, _ = min_quad_rank(ones, ws1, yt, max_null_enum=10)
            if best is None or 1 + rk < best["cost"]:
                best = dict(cost=1 + rk, h=1, rk=rk, gates=[(ma1, mb1)], sol=sol)
                print(f"    HIT {name}: cost={best['cost']} (h=1, rk={rk})!", flush=True)
            continue

        # Sample g2 (mix of depth-1 from prods and depth-2 chained with g1)
        g2_cands = []
        for _ in range(n_g2):
            if rng.getrandbits(1):
                ma2, mb2, g2 = rng.choice(prods)
            else:
                ma2 = rng.randrange(0, 1 << (n + 1)) | (1 << (n + 1))
                mb2 = rng.randrange(2, 1 << (n + 1))
                if (ma2 & ~1) == (mb2 & ~1): continue
                g2 = eval_aff(ones, ws1, ma2) & eval_aff(ones, xs, mb2)
            if not g2 or g2 == ones: continue
            g2_cands.append((ma2, mb2, g2))

        for ma2, mb2, g2 in g2_cands:
            ws2 = ws1 + [g2]
            b2 = dict(b1)
            added2 = 0
            for col in [g2] + [g2 & w for w in ws1]:
                w = col
                while w:
                    p = w.bit_length() - 1
                    if p not in b2: b2[p] = w; added2 += 1; break
                    w ^= b2[p]
            if added2 == 0: continue
            z2 = red_vec(b2, yt)
            if z2 == 0:
                rk, sol, _ = min_quad_rank(ones, ws2, yt, max_null_enum=10)
                if best is None or 2 + rk < best["cost"]:
                    best = dict(cost=2 + rk, h=2, rk=rk, gates=[(ma1, mb1), (ma2, mb2)], sol=sol)
                    print(f"    HIT {name}: cost={best['cost']} (h=2, rk={rk})!", flush=True)
                    if best["cost"] <= target_cost:
                        return best
                continue

            # Sample g3 (mix of depth-1, depth-2, depth-3!)
            for _ in range(n_g3):
                rbit = rng.randrange(3)
                if rbit == 0:
                    ma3, mb3, g3 = rng.choice(prods)
                elif rbit == 1:
                    ma3 = rng.randrange(2, 1 << (n + 3))
                    mb3 = rng.randrange(2, 1 << (n + 1))
                    g3 = eval_aff(ones, ws2, ma3) & eval_aff(ones, xs, mb3)
                else:
                    ma3 = rng.randrange(2, 1 << (n + 3))
                    mb3 = rng.randrange(2, 1 << (n + 3))
                    if (ma3 & ~1) == (mb3 & ~1): continue
                    g3 = eval_aff(ones, ws2, ma3) & eval_aff(ones, ws2, mb3)
                if not g3 or g3 == ones: continue
                extra = {}
                for col in [g3] + [g3 & w for w in ws2]:
                    w = col
                    while w:
                        p = w.bit_length() - 1
                        if p in b2: w ^= b2[p]
                        elif p in extra: w ^= extra[p]
                        else: extra[p] = w; break
                z = z2
                while z:
                    p = z.bit_length() - 1
                    if p in b2: z ^= b2[p]
                    elif p in extra: z ^= extra[p]
                    else: break
                if z == 0:
                    h3_hits += 1
                    rk, sol, _ = min_quad_rank(ones, ws2 + [g3], yt, max_null_enum=8)
                    tot = 3 + rk
                    if best is None or tot < best["cost"]:
                        best = dict(cost=tot, h=3, rk=rk, gates=[(ma1, mb1), (ma2, mb2), (ma3, mb3)], sol=sol)
                        print(f"    NEW BEST {name}: cost={tot} (h=3, rk={rk}) at g1={idx1} ({time.time()-t0:.1f}s)!", flush=True)
                        if tot <= target_cost:
                            return best
    print(f"  {name} DONE in {time.time()-t0:.1f}s: h3_hits={h3_hits}, best={best['cost'] if best else None}", flush=True)
    return best


def probe_design_d_exact():
    print("\n=== Design D (1-row HEAD) Exact Component Audit ===", flush=True)
    v, u13s = load_cache()
    Xs = u13s >> 1
    Xhi = Xs >> 1
    d = 129 + 2 * v
    h = (4096 + Xhi) // d
    vbits = [(v >> i) & 1 for i in range(6)]
    R14 = 8192 + Xs - (2 * h + 1) * d
    s13 = (R14 < 0).astype(np.int64)
    w22 = h & 1
    w23 = (h >> 1) & 1
    w24 = (h >> 2) & 1

    h_sets = [sorted(set(h[v == vv].tolist())) for vv in range(64)]
    h_lo = np.array([hs[1] if len(hs) == 2 else hs[0] for hs in h_sets], dtype=np.int64)
    h_hi = np.array([hs[1] if len(hs) == 2 else hs[0] + 1 for hs in h_sets], dtype=np.int64)
    # 5-bit u = v >> 1
    u32 = np.arange(32, dtype=np.int64)
    h_u_lo = np.array([max(h_lo[2 * u : 2 * u + 2]) for u in range(32)], dtype=np.int64)
    h_u_hi = np.array([min(h_hi[2 * u : 2 * u + 2]) for u in range(32)], dtype=np.int64)
    free_idx = np.flatnonzero(h_u_lo < h_u_hi)

    # 1. Check minimum degree / MC of h_cut(u) & 1 across ALL 2^17 choices!
    wt5 = np.array([i.bit_count() for i in range(32)], dtype=np.int64)
    min_deg_p = 99; best_m_p = None
    for m in range(1 << len(free_idx)):
        hu = h_u_lo.copy()
        for bi, ui in enumerate(free_idx):
            hu[ui] += (m >> bi) & 1
        p = (hu & 1).copy()
        for b in range(5):
            step = 1 << b
            p = p.reshape(-1, 2, step); p[:, 1, :] ^= p[:, 0, :]; p = p.reshape(-1)
        deg = max((int(wt5[i]) for i in range(32) if p[i]), default=0)
        if deg < min_deg_p:
            min_deg_p = deg; best_m_p = m
    print(f"  Min ANF degree of h_cut(u) & 1 over all 2^17 choices: deg={min_deg_p} (mask={best_m_p})", flush=True)

    # 2. Check z_sign(v, S[7]) complexity for h_lo, h_hi, and best_h4 (mask=40442)!
    def decode_hu(m):
        hu = h_u_lo.copy()
        for bi, ui in enumerate(free_idx):
            hu[ui] += (m >> bi) & 1
        return hu

    for label, hc64 in [
        ("h_lo(v)", h_lo),
        ("h_hi(v)", h_hi),
        ("best_h4(u)", decode_hu(40442)[np.arange(64) >> 1]),
        ("min_deg_par(u)", decode_hu(best_m_p)[np.arange(64) >> 1]),
    ]:
        S = Xhi + 4096 - hc64[v] * d
        z_s = (S < 0).astype(np.int64)
        s7 = (S >> 7) & 1
        # Check conflict-free support for z_sign from (v, S[7])!
        for vlo in (2, 1, 0):
            cv = care_bitvecs(vbits[vlo:] + [s7], z_s)
            if cv is not None:
                # find min ANF degree
                deg = -1
                for dm in range(1, 8):
                    if anf(vbits[vlo:] + [s7], z_s, dmax=dm) is not None:
                        deg = dm; break
                print(f"  Design D z_sign({label:14s}) from (v[{vlo}..5], S[7]): M={cv[0]:3d}, deg={deg}", flush=True)
                break
        else:
            print(f"  Design D z_sign({label:14s}) from (v[0..5], S[7]): CONFLICTS!", flush=True)

    # 3. Check END phase debts w23 and w24 from (v[1..5], w22) and (v[0..5], s13)
    for nm, ins, y in [
        ("w23(v[1..5], w22)", vbits[1:] + [w22], w23),
        ("w24(v[1..5], w22)", vbits[1:] + [w22], w24),
        ("w24(v[2..5], w22)", vbits[2:] + [w22], w24),
    ]:
        cv = care_bitvecs(ins, y)
        if cv is None:
            print(f"  {nm}: CONFLICTS")
        else:
            deg = next((dm for dm in range(1, 8) if anf(ins, y, dmax=dm) is not None), -1)
            print(f"  {nm:22s}: M={cv[0]:2d}, deg={deg}")


def main():
    probe_design_d_exact()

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

    print("\n=== Targeted h=3 search for rot14 (5->4T) and w22 (6->5T) ===", flush=True)
    smart_h3_search("rev rot14 (old 5T -> try 4T)", vbits[1:] + [(R15 >> 8) & 1], s14 ^ s15, target_cost=4, n_g1=70, n_g2=60, n_g3=400)
    smart_h3_search("rev w22 (old 6T -> try 5T)", vbits + [s13], s14, target_cost=5, n_g1=60, n_g2=60, n_g3=400)

if __name__ == "__main__":
    main()
