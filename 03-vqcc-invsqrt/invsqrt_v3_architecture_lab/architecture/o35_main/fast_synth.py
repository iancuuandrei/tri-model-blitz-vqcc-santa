# SPDX-License-Identifier: Apache-2.0
"""Build m6 care-set cache and run fast GF(2) hidden-AND + symplectic-rank synthesis
across HEAD Designs A (4-row), B (3-row), C1 (2-row h_lin), and D (1-row h_cut)."""
import sys
import time
import random
from pathlib import Path
from itertools import combinations
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "engine" / "vendor"))

from short_body import front, formula, batches


def load_cache():
    cpath = HERE / "m6_care_cache.npz"
    if cpath.exists():
        z = np.load(cpath)
        return z["v"], z["u13s"]
    db = front(0)
    t_arr, q_arr, c3_arr = formula(0)
    f = ((q_arr + np.minimum(c3_arr, 60) + 1) & ~1) + (t_arr & 1)
    seen = set()
    for sl in batches():
        d0 = db[sl]
        p = d0["p"].astype(np.int64)
        v = d0["q"].astype(np.int64) - 64
        u = 2 * p + f[(p >> 6) + 8192]
        seen.update(np.unique((v << 8) | ((u >> 13) & 255)).tolist())
    keys = np.array(sorted(seen), dtype=np.int64)
    v = keys >> 8
    u13 = keys & 255
    u13s = np.where(u13 >= 128, u13 - 256, u13)
    np.savez(cpath, v=v, u13s=u13s)
    return v, u13s


def care_bitvecs(ins, y):
    n = len(ins)
    key = np.zeros(len(y), dtype=np.int64)
    for i, col in enumerate(ins):
        key |= (np.asarray(col, dtype=np.int64) & 1) << i
    y = np.asarray(y, dtype=np.int64) & 1
    uk, idx, inv = np.unique(key, return_index=True, return_inverse=True)
    if np.any(y[idx][inv] != y):
        return None
    M = len(uk)
    ones = (1 << M) - 1
    xs = []
    for i in range(n):
        w = 0
        for p, k in enumerate(uk):
            if (int(k) >> i) & 1:
                w |= 1 << p
        xs.append(w)
    yt = 0
    for p, val in enumerate(y[idx]):
        if val:
            yt |= 1 << p
    return M, ones, xs, yt


def gf2_solve_all(cols, target):
    """Return (sol, nulls) where sol is a particular bitmask or None, and nulls is list of nullspace bitmasks."""
    basis = {}
    nulls = []
    for j, w in enumerate(cols):
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m)
                break
            bw, bm = basis[p]
            w ^= bw
            m ^= bm
        else:
            nulls.append(m)
    z = target
    sol = 0
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None, nulls
        bw, bm = basis[p]
        z ^= bw
        sol ^= bm
    return sol, nulls


def quad_symp_rank(qmask, d, pairs):
    rows = [0] * d
    mm = qmask
    while mm:
        lsb = mm & -mm
        idx = lsb.bit_length() - 1
        i, j = pairs[idx]
        rows[i] |= 1 << j
        rows[j] |= 1 << i
        mm ^= lsb
    pivs = {}
    for rw in rows:
        while rw:
            p = rw.bit_length() - 1
            if p not in pivs:
                pivs[p] = rw
                break
            rw ^= pivs[p]
    return len(pivs) // 2


def min_quad_rank(ones, xs, yt, max_null_enum=12):
    d = len(xs)
    pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]
    cols = [ones] + xs + [xs[i] & xs[j] for i, j in pairs]
    sol, nulls = gf2_solve_all(cols, yt)
    if sol is None:
        return None
    off = 1 + d
    # Filter nulls to those with non-zero quadratic part!
    qnulls = []
    qbasis = {}
    for nm in nulls:
        qm = nm >> off
        if not qm:
            continue
        w = qm
        m = nm
        while w:
            p = w.bit_length() - 1
            if p not in qbasis:
                qbasis[p] = (w, m)
                qnulls.append(m)
                break
            bw, bm = qbasis[p]
            w ^= bw
            m ^= bm
    best_rk = quad_symp_rank(sol >> off, d, pairs)
    best_sol = sol
    if best_rk == 0:
        return 0, best_sol, pairs
    k = len(qnulls)
    if k <= max_null_enum:
        for mask in range(1, 1 << k):
            s = sol
            mm = mask
            while mm:
                lsb = mm & -mm
                s ^= qnulls[lsb.bit_length() - 1]
                mm ^= lsb
            rk = quad_symp_rank(s >> off, d, pairs)
            if rk < best_rk:
                best_rk = rk
                best_sol = s
                if best_rk == 0:
                    break
    else:
        # Random + greedy coordinate descent
        rng = random.Random(42)
        cur_s, cur_rk = best_sol, best_rk
        for _ in range(2000):
            s = sol
            for nm in qnulls:
                if rng.getrandbits(1):
                    s ^= nm
            rk = quad_symp_rank(s >> off, d, pairs)
            if rk < best_rk:
                best_rk, best_sol = rk, s
                if best_rk <= 1:
                    break
    return best_rk, best_sol, pairs


def eval_aff(ones, ws, mask):
    res = ones if (mask & 1) else 0
    mm = mask >> 1
    while mm:
        lsb = mm & -mm
        res ^= ws[lsb.bit_length() - 1]
        mm ^= lsb
    return res


def search_mc(name, ins, y, max_hidden=3, seed=1, trials1=2000, trials2=400, trials3=200):
    """Search 0, 1, 2, 3 hidden ANDs + minimum symplectic rank quadratic output."""
    cv = care_bitvecs(ins, y)
    if cv is None:
        return None
    M, ones, xs, yt = cv
    n = len(xs)
    res0 = min_quad_rank(ones, xs, yt)
    if res0 is not None:
        rk, sol, pairs = res0
        return dict(name=name, M=M, n=n, cost=rk, hidden=0, rk=rk, gates=[], sol=sol, pairs=pairs)

    rng = random.Random(seed)
    # Build base quadratic basis
    def ins_b(b, w):
        while w:
            p = w.bit_length() - 1
            if p not in b:
                b[p] = w
                return True
            w ^= b[p]
        return False

    base = {}
    ins_b(base, ones)
    for w in xs:
        ins_b(base, w)
    for i in range(n):
        for j in range(i + 1, n):
            ins_b(base, xs[i] & xs[j])

    def reduce_z(b, z):
        for p in sorted(b.keys(), reverse=True):
            if (z >> p) & 1:
                z ^= b[p]
        return z

    base_z = reduce_z(base, yt)

    # Candidate 1st hidden ANDs: all pairs of affine forms with weight <= 2 (if small) + random
    cands = []
    seen_g = set()
    affs = []
    for m in range(2, 1 << (n + 1)):
        if (m >> 1).bit_count() <= (3 if n <= 5 else 2):
            affs.append((m, eval_aff(ones, xs, m)))
    for i in range(len(affs)):
        ma, va = affs[i]
        for j in range(i + 1, len(affs)):
            mb, vb = affs[j]
            if (ma & ~1) == (mb & ~1):
                continue
            g = va & vb
            if g and g != ones and g not in seen_g:
                seen_g.add(g)
                cands.append((ma, mb, g))
    for _ in range(trials1):
        ma = rng.randrange(2, 1 << (n + 1))
        mb = rng.randrange(2, 1 << (n + 1))
        if (ma & ~1) == (mb & ~1):
            continue
        g = eval_aff(ones, xs, ma) & eval_aff(ones, xs, mb)
        if g and g != ones and g not in seen_g:
            seen_g.add(g)
            cands.append((ma, mb, g))

    best = None
    # 1 hidden AND
    if max_hidden >= 1:
        for ma, mb, g in cands:
            extra = {}
            for col in [g] + [g & w for w in xs]:
                w = col
                while w:
                    p = w.bit_length() - 1
                    if p in base:
                        w ^= base[p]
                    elif p in extra:
                        w ^= extra[p]
                    else:
                        extra[p] = w
                        break
            z = base_z
            while z:
                p = z.bit_length() - 1
                if p in base:
                    z ^= base[p]
                elif p in extra:
                    z ^= extra[p]
                else:
                    break
            if z == 0:
                rk, sol, pairs = min_quad_rank(ones, xs + [g], yt)
                tot = 1 + rk
                if best is None or tot < best["cost"]:
                    best = dict(name=name, M=M, n=n, cost=tot, hidden=1, rk=rk,
                                gates=[(ma, mb)], sol=sol, pairs=pairs)
                    if tot <= 2:
                        return best

    if best is not None and best["cost"] <= 2:
        return best

    # 2 hidden ANDs
    if max_hidden >= 2:
        # Score g1 candidates by how much they increase rank of quadratic space!
        pool = list(cands)
        rng.shuffle(pool)
        pool = cands[:100] + pool[:100]
        for ma1, mb1, g1 in pool[:140]:
            ws1 = xs + [g1]
            b1 = dict(base)
            for col in [g1] + [g1 & w for w in xs]:
                ins_b(b1, col)
            z1 = reduce_z(b1, yt)
            if z1 == 0:
                continue
            for _ in range(trials2):
                ma2 = rng.randrange(2, 1 << (n + 2))
                mb2 = rng.randrange(2, 1 << (n + 2))
                if (ma2 & ~1) == (mb2 & ~1):
                    continue
                g2 = eval_aff(ones, ws1, ma2) & eval_aff(ones, ws1, mb2)
                if not g2 or g2 == ones:
                    continue
                extra = {}
                for col in [g2] + [g2 & w for w in ws1]:
                    w = col
                    while w:
                        p = w.bit_length() - 1
                        if p in b1:
                            w ^= b1[p]
                        elif p in extra:
                            w ^= extra[p]
                        else:
                            extra[p] = w
                            break
                z = z1
                while z:
                    p = z.bit_length() - 1
                    if p in b1:
                        z ^= b1[p]
                    elif p in extra:
                        z ^= extra[p]
                    else:
                        break
                if z == 0:
                    rk, sol, pairs = min_quad_rank(ones, ws1 + [g2], yt, max_null_enum=10)
                    tot = 2 + rk
                    if best is None or tot < best["cost"]:
                        best = dict(name=name, M=M, n=n, cost=tot, hidden=2, rk=rk,
                                    gates=[(ma1, mb1), (ma2, mb2)], sol=sol, pairs=pairs)
                        if tot <= 3:
                            return best

    if best is not None and best["cost"] <= 3:
        return best

    # 3 hidden ANDs
    if max_hidden >= 3:
        pool = list(cands)
        rng.shuffle(pool)
        for ma1, mb1, g1 in pool[:45]:
            ws1 = xs + [g1]
            b1 = dict(base)
            for col in [g1] + [g1 & w for w in xs]:
                ins_b(b1, col)
            for _ in range(30):
                ma2 = rng.randrange(2, 1 << (n + 2))
                mb2 = rng.randrange(2, 1 << (n + 2))
                if (ma2 & ~1) == (mb2 & ~1):
                    continue
                g2 = eval_aff(ones, ws1, ma2) & eval_aff(ones, ws1, mb2)
                if not g2 or g2 == ones:
                    continue
                ws2 = ws1 + [g2]
                b2 = dict(b1)
                for col in [g2] + [g2 & w for w in ws1]:
                    ins_b(b2, col)
                z2 = reduce_z(b2, yt)
                if z2 == 0:
                    continue
                for _ in range(trials3):
                    ma3 = rng.randrange(2, 1 << (n + 3))
                    mb3 = rng.randrange(2, 1 << (n + 3))
                    if (ma3 & ~1) == (mb3 & ~1):
                        continue
                    g3 = eval_aff(ones, ws2, ma3) & eval_aff(ones, ws2, mb3)
                    if not g3 or g3 == ones:
                        continue
                    extra = {}
                    for col in [g3] + [g3 & w for w in ws2]:
                        w = col
                        while w:
                            p = w.bit_length() - 1
                            if p in b2:
                                w ^= b2[p]
                            elif p in extra:
                                w ^= extra[p]
                            else:
                                extra[p] = w
                                break
                    z = z2
                    while z:
                        p = z.bit_length() - 1
                        if p in b2:
                            z ^= b2[p]
                        elif p in extra:
                            z ^= extra[p]
                        else:
                            break
                    if z == 0:
                        rk, sol, pairs = min_quad_rank(ones, ws2 + [g3], yt, max_null_enum=9)
                        tot = 3 + rk
                        if best is None or tot < best["cost"]:
                            best = dict(name=name, M=M, n=n, cost=tot, hidden=3, rk=rk,
                                        gates=[(ma1, mb1), (ma2, mb2), (ma3, mb3)], sol=sol, pairs=pairs)
                            if tot <= 4:
                                return best
    return best


def main():
    t0 = time.time()
    v, u13s = load_cache()
    print(f"Loaded {len(v)} cached (v, u13) rows in {time.time()-t0:.2f}s", flush=True)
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

    print("\n=== DESIGN A (4-row HEAD on m=6) ===")
    a_tasks = [
        ("A fwd f17 (old 3T)", vbits[2:] + [(R18 >> 9) & 1], s17, 2, 3),
        ("A fwd f16 (old 3T)", vbits[2:] + [(R17 >> 9) & 1], s17 ^ s16, 2, 3),
        ("A fwd f15 (old 3T)", vbits[2:] + [(R16 >> 9) & 1], s16 ^ s15, 2, 3),
        ("A fwd w23 (old 4T)", vbits[1:] + [s14], s15, 2, 4),
        ("A rev w22 (old 6T)", vbits + [s13], s14, 3, 6),
        ("A rev rot14 (old 5T)", vbits[1:] + [(R15 >> 8) & 1], s14 ^ s15, 3, 5),
        ("A rev rot15 (old 4T)", vbits[1:] + [(R16 >> 8) & 1], s15 ^ s16, 3, 4),
        ("A rev rot16 (old 4T)", vbits[1:] + [(R17 >> 8) & 1], s16 ^ s17, 3, 4),
        ("A rev rot17 (old 4T)", vbits[2:] + [(R18 >> 8) & 1], s17, 3, 4),
    ]
    tot_old = 0
    tot_new = 0
    for name, ins, y, mh, old in a_tasks:
        r = search_mc(name, ins, y, max_hidden=mh)
        tot_old += old
        c = r["cost"] if r else old
        tot_new += c
        if r:
            print(f"  {name:24s}: care={r['M']:2d} cost={r['cost']} (h={r['hidden']}, rk={r['rk']}) [old {old}, save {old-r['cost']}]", flush=True)
        else:
            print(f"  {name:24s}: not found <= h={mh} [old {old}]", flush=True)
    print(f"  DESIGN A Boolean total: {tot_new} vs old {tot_old} (saved {tot_old - tot_new})", flush=True)

    # Also test Design B (3-row HEAD, h_2bit = 28 - 4*(v>>4))
    print("\n=== DESIGN B (3-row HEAD, h_2bit=28-4*(v>>4)) ===")
    hb = 28 - 4 * (v >> 4)
    R17b = 8192 + Xs - 2 * hb * d
    s16b = (R17b < 0).astype(np.int64)
    R16b = R17b - (1 - 2 * s16b) * 4 * d
    s15b = (R16b < 0).astype(np.int64)
    R15b = R16b - (1 - 2 * s15b) * 2 * d
    s14b = (R15b < 0).astype(np.int64)
    b_tasks = [
        ("B fwd f16", vbits[2:] + [(R17b >> 9) & 1], s16b, 2),
        ("B fwd f15", vbits[2:] + [(R16b >> 9) & 1], s16b ^ s15b, 2),
        ("B fwd w23", vbits[1:] + [s14b], s15b, 2),
        ("B rev w22", vbits + [s13], s14b, 3),
        ("B rev rot14", vbits[1:] + [(R15b >> 8) & 1], s14b ^ s15b, 3),
        ("B rev rot15", vbits[1:] + [(R16b >> 8) & 1], s15b ^ s16b, 3),
        ("B rev rot16", vbits[1:] + [(R17b >> 8) & 1], s16b, 3),
    ]
    btot = 0
    for name, ins, y, mh in b_tasks:
        r = search_mc(name, ins, y, max_hidden=mh)
        if r:
            btot += r["cost"]
            print(f"  {name:24s}: care={r['M']:2d} cost={r['cost']} (h={r['hidden']}, rk={r['rk']})", flush=True)
        else:
            print(f"  {name:24s}: not found <= h={mh}", flush=True)
    print(f"  DESIGN B Boolean total: {btot}", flush=True)

    # Also test Design C1 (2-row HEAD, h_lin = 30 - (v>>2))
    print("\n=== DESIGN C1 (2-row HEAD, h_lin=30-(v>>2)) ===")
    hc1 = 30 - (v >> 2)
    R16c = 8192 + Xs - 2 * hc1 * d
    s15c = (R16c < 0).astype(np.int64)
    R15c = R16c - (1 - 2 * s15c) * 2 * d
    s14c = (R15c < 0).astype(np.int64)
    c_tasks = [
        ("C1 fwd f15", vbits[2:] + [(R16c >> 9) & 1], s15c, 2),
        ("C1 fwd unframe s15c", vbits[1:] + [s14c], s15c, 2),
        ("C1 rev s14c", vbits + [s13], s14c, 3),
        ("C1 rev rot14", vbits[1:] + [(R15c >> 8) & 1], s14c ^ s15c, 3),
        ("C1 rev rot15", vbits[1:] + [(R16c >> 8) & 1], s15c, 3),
    ]
    ctot = 0
    for name, ins, y, mh in c_tasks:
        r = search_mc(name, ins, y, max_hidden=mh)
        if r:
            ctot += r["cost"]
            print(f"  {name:24s}: care={r['M']:2d} cost={r['cost']} (h={r['hidden']}, rk={r['rk']})", flush=True)
        else:
            print(f"  {name:24s}: not found <= h={mh}", flush=True)
    print(f"  DESIGN C1 Boolean total: {ctot}", flush=True)

    # Also test END phase debts directly on (v[1..5], s14)!
    print("\n=== END Phase Debts (hidden ANDs m -> 0.5*m expected T!) ===")
    h_val = (4096 + (Xs >> 1)) // d
    for name, ins, y in [
        ("END w23 from (v1..5, s14)", vbits[1:] + [s14], (h_val >> 1) & 1),
        ("END w24 from (v1..5, s14)", vbits[1:] + [s14], (h_val >> 2) & 1),
        ("END w23 from (v0..5, s13)", vbits + [s13], (h_val >> 1) & 1),
        ("END w24 from (v1..5, s13)", vbits[1:] + [s13], (h_val >> 2) & 1),
    ]:
        r = search_mc(name, ins, y, max_hidden=2)
        if r:
            print(f"  {name:28s}: care={r['M']:2d} hidden={r['hidden']} (phase_T={0.5*r['hidden']:.1f}), rk={r['rk']}, bit_cost={r['cost']}", flush=True)
        else:
            print(f"  {name:28s}: not found <= h=2", flush=True)

if __name__ == "__main__":
    main()
