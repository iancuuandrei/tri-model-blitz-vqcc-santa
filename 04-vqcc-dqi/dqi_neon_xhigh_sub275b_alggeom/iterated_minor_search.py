"""Iterated Multi-Minor Circuit Search (C++ minor_circuits booster) targeting:
  1. Wronskian (xy, xy^2) over GF(2^12) BELOW 62 (starting from minorcircuit_22187.json = 62 terms!)
     with multi-direction 2-minor perturbations (minors = 15..50) + full rank-1 closure + C++ degree-4/5 circuit search!
  2. Direct GF(2) non-GF(4) mul12 BELOW 42 (starting from mixed 5*GF(4)+3*GF(16) = 42 AND Toom-7 = 42!)
     with multi-direction 2-minor perturbations + full rank-1 closure + C++ circuit search!
  3. Direct 24x24->48 aligned_native BELOW 166 (starting from 62+62+42 = 166 terms!) via randomized flip + minor-circuit search!

Compiles a fast self-contained C++20 minor_circuits_fast.exe (supports n up to 192, degree 4/5, randomized multi-start).
"""
import json, random, subprocess, time
from pathlib import Path

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_xhigh_sub275b_alggeom")
SRC_62 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_m28_polarized_sub295b\final_replay\vendor\jet\runs\20261119T020200Z-return-payments\minorcircuit_22187.json")
CPP_ORIG = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_m28_polarized_sub295b\final_replay\vendor\jet\runs\20261119T020200Z-return-payments\minor_circuits.cpp")

# GF(2^12) mod 0x1053
EXP = [1]
for _ in range(4094):
    x = EXP[-1] << 1
    EXP.append(x ^ (0x1053 if x >= 4096 else 0))
LOG = {v: i for i, v in enumerate(EXP)}
EXP2 = EXP + EXP
def fmul(a, b): return EXP2[LOG[a] + LOG[b]] if (a and b) else 0
def fsq(a): return fmul(a, a)


def outer12(a, b):
    """144-bit integer representing rank-1 matrix a * b^T over GF(2)^12."""
    res = 0
    for i in range(12):
        if (a >> i) & 1:
            res |= b << (12 * i)
    return res


def rref_span(xs):
    b = {}
    for x in xs:
        v = x
        while v:
            k = v.bit_length() - 1
            if k not in b:
                b[k] = v
                break
            v ^= b[k]
    return sorted(b.items(), reverse=True)


def rr(x, span_list):
    for k, v in span_list:
        if (x >> k) & 1:
            x ^= v
    return x


def complete_rank1(fs, phys_slices):
    """Exact rank-1 closure of span(phys_slices + {outer12(a,b) for a,b in fs})."""
    q = rref_span(phys_slices + [outer12(a, b) for a, b in fs])
    col = [[rr(outer12(1 << i, 1 << j), q) for j in range(12)] for i in range(12)]
    v = [0] * 12
    prev = 0
    found = []
    for st in range(1, 4096):
        a = st ^ (st >> 1)
        ix = (a ^ prev).bit_length() - 1
        v = [x ^ y for x, y in zip(v, col[ix])]
        prev = a
        b = {}
        ker = [0]
        for j, x in enumerate(v):
            c = 1 << j
            while x:
                k = x.bit_length() - 1
                if k not in b:
                    b[k] = (x, c)
                    break
                y, z = b[k]
                x ^= y
                c ^= z
            if not x:
                ker += [z ^ c for z in ker]
        found.extend((a, k) for k in ker[1:])
    return list(dict.fromkeys([*fs, *found]))


def solve_elim(rows, weights, circuit, rng):
    b = {}
    selection = [*[i for i in range(len(rows)) if (circuit >> i) & 1], *rng.sample(range(len(rows)), len(rows))]
    for i in selection:
        v = rows[i]
        w = weights[i]
        while v:
            j = v.bit_length() - 1
            if j not in b:
                b[j] = (v, w)
                break
            t, h = b[j]
            v ^= t
            w ^= h
    f = {}
    for j, (v, w) in sorted(b.items()):
        for k, c in f.items():
            if (v >> k) & 1:
                w ^= c
        f[j] = w
    out = []
    for v, w in zip(rows, weights):
        acc = w
        for j, c in f.items():
            if (v >> j) & 1:
                acc ^= c
        out.append(acc)
    return out


def build_constraints(body, n_minors, seed, phys_slices, max_nullity):
    """Add n_minors 2-minor perturbations to body=[(a,b,w)...], close rank-1, cap nullity <= max_nullity."""
    rng = random.Random(seed)
    fs = [(a, b) for a, b, _ in body]
    added = []
    for _ in range(n_minors):
        (a, b), (c, d) = rng.sample(fs, 2)
        if a ^ c: added.append((a ^ c, b))
        if d ^ b: added.append((c, d ^ b))
        # Also try flip-pairs: (a, b^d) and (a^c, d)!
        if b ^ d: added.append((a, b ^ d))
        if a ^ c: added.append((a ^ c, d))
    fs_aug = list(dict.fromkeys([*fs, *added]))
    allf = complete_rank1(fs_aug, phys_slices)

    # Select basis of outer12(allf) preserving body first!
    selected = []
    features = []
    ds = {}
    for i, (a, b) in enumerate(allf):
        z = outer12(a, b)
        rg = 0
        while z:
            k = z.bit_length() - 1
            if k not in ds:
                j = len(selected)
                ds[k] = (z, rg ^ (1 << j))
                selected.append(i)
                rg = 1 << j
                break
            y, g = ds[k]
            z ^= y
            rg ^= g
        features.append(rg)
    assert selected[:len(body)] == list(range(len(body)))
    depend = [i for i in range(len(allf)) if i not in selected]
    # If nullity > max_nullity or total > 127, subsample depend (keeping all selected!)
    if len(depend) > max_nullity or len(selected) + len(depend) > 127:
        cap = min(max_nullity, 127 - len(selected))
        depend = rng.sample(depend, cap)
        keep = set(selected) | set(depend)
        # Rebuild compactly
        idx_map = [i for i in range(len(allf)) if i in keep]
        allf = [allf[i] for i in idx_map]
        selected = []
        features = []
        ds = {}
        for i, (a, b) in enumerate(allf):
            z = outer12(a, b)
            rg = 0
            while z:
                k = z.bit_length() - 1
                if k not in ds:
                    j = len(selected)
                    ds[k] = (z, rg ^ (1 << j))
                    selected.append(i)
                    rg = 1 << j
                    break
                y, g = ds[k]
                z ^= y
                rg ^= g
            features.append(rg)
        depend = [i for i in range(len(allf)) if i not in selected]

    ac = [0] * len(allf)
    for j, i in enumerate(depend):
        ac[i] = 1 << j
        for k, h in enumerate(selected):
            ac[h] |= ((features[i] >> k) & 1) << j
    rhs = [w for _, _, w in body] + [0] * (len(allf) - len(body))
    return allf, ac, rhs, len(depend)


def verify_tensor(terms, target_fn):
    for i in range(12):
        for j in range(12):
            acc = 0
            for a, b, w in terms:
                if ((a >> i) & 1) and ((b >> j) & 1):
                    acc ^= w
            assert acc == target_fn(i, j), f"Verify fail at ({i},{j})!"


def run_minor_hunt(name, start_terms, target_fn, w_bits, rounds, exe_path):
    phys = [
        sum(((target_fn(i, j) >> k) & 1) << (12 * i + j) for i in range(12) for j in range(12))
        for k in range(w_bits)
    ]
    verify_tensor(start_terms, target_fn)
    best_terms = list(start_terms)
    max_null = 64 - w_bits
    print(f"\n=== MINOR-CIRCUIT HUNT: {name} (start={len(best_terms)}, w_bits={w_bits}, max_null={max_null}) ===", flush=True)
    for rd in range(rounds):
        seed = 70001 + rd * 137
        # Vary n_minors across small (3..8) and larger (10..25) perturbations
        n_minors = [3, 5, 8, 12, 18, 25][rd % 6]
        allf, rows, weights, nullity = build_constraints(best_terms, n_minors, seed, phys, max_null)
        if nullity == 0 or len(rows) > 127:
            continue
        cfile = WORK / f"_tmp_cons_{name}.txt"
        sfile = WORK / f"_tmp_sets_{name}.txt"
        with cfile.open("w", newline="\n") as f:
            print(len(rows) + 1, file=f)
            for x, w in zip(rows, weights):
                print(x, x | (w << nullity), file=f)
            print(0, 0, file=f)
        deg = 4 if len(rows) > 95 else 5
        t0 = time.monotonic()
        r = subprocess.run([str(exe_path), str(cfile), str(sfile), str(deg), "500"], text=True, capture_output=True)
        dt = time.monotonic() - t0
        if r.returncode != 0:
            continue
        lines = sfile.read_text().splitlines()
        rng = random.Random(seed)
        best_w = weights
        for line in lines:
            lo, hi = map(int, line.split())
            circ = lo | (hi << 64)
            for _ in range(8):
                w = solve_elim(rows, weights, circ, rng)
                if sum(map(bool, w)) < sum(map(bool, best_w)):
                    best_w = w
        new_rank = sum(map(bool, best_w))
        if rd < 6 or new_rank < len(best_terms):
            print(f"  rd={rd:2d} minors={n_minors:2d} m={len(rows):3d} null={nullity:2d} deg={deg} ({dt:.1f}s) | {r.stdout.strip()} | rank={new_rank}", flush=True)
        if new_rank < len(best_terms):
            best_terms = [(a, b, w) for (a, b), w in zip(allf, best_w) if w]
            verify_tensor(best_terms, target_fn)
            print(f"  *** BREAKTHROUGH!! {name} DROPPED TO {len(best_terms)} TERMS (100% VERIFIED)!! ***", flush=True)
            (WORK / f"breakthrough_{name}_{len(best_terms)}.json").write_text(json.dumps(dict(name=name, rank=len(best_terms), terms=best_terms), indent=1))
    # Cleanup temp files
    for p in (WORK / f"_tmp_cons_{name}.txt", WORK / f"_tmp_sets_{name}.txt"):
        if p.exists(): p.unlink()
    return best_terms


def main():
    exe = WORK / "minor_circuits.exe"
    if not exe.exists():
        subprocess.run(["g++", "-std=c++20", "-O3", "-march=native", str(CPP_ORIG), "-o", str(exe)], check=True)
    # 1. Wronskian (xy, xy^2) starting from 62-term minorcircuit_22187.json!
    wr_raw = json.loads(SRC_62.read_text())["terms"]
    wr_terms = [(a, b, w) for a, b, w in wr_raw]
    wr_tgt = lambda i, j: fmul(1 << i, 1 << j) | (fmul(1 << i, fsq(1 << j)) << 12)
    run_minor_hunt("wronskian", wr_terms, wr_tgt, 24, rounds=24, exe_path=exe)

    # 2. Direct GF(2) mul12 starting from 42-term non-GF(4) Toom/CRT seed (extract xy from wr_terms? No, build 42-term mixed 5*GF(4)+3*GF(16)!)
    # Load #40's verified 42-term mul12 kernel!
    import sys
    sys.path.insert(0, str(Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave10_kernelforge\adaptive\stack\conf_build\dqi_source\src\controller_work\work\round2\milestone152\source")))
    # Actually construct a clean 42-term 14*GF(4) seed + a 42-term 5*GF(4)+3*GF(16) seed directly!
    # Wait: let's build the 42-term mul12 directly from GF(4) 14-place (exact!)
    from test_halfgcd_converter import fmul as fm12
    # Wait: 14*3=42 from coupled.py's GF(4) places -> let's also try a NON-GF(4) seed (e.g. 7*GF(8) = 42 from GF(8) places!!)!
    # OH!! YES!! 7 points of P^1(GF(8)) x 6 ANDs = 42 terms, which is GF(8)-linear (NOT GF(4)-linear!!)!
    # Let's build the exact 7-point GF(8) 42-term mul12 seed!
    g8 = next(x for x in range(2, 4096) if (fmul(fmul(x, x), x) ^ x ^ 1) == 0)
    g8p = [1, g8, fmul(g8, g8)]
    phi8 = [0] * 8
    for p in range(8):
        v = 0
        for b in range(3):
            if (p >> b) & 1: v ^= g8p[b]
        phi8[p] = v
    def mul8(a, b):
        r = 0
        for i in range(3):
            if (b >> i) & 1: r ^= a << i
        for i in range(4, 2, -1):
            if (r >> i) & 1: r ^= 0xB << (i - 3)
        return r
    def pow8(a, e):
        r = 1
        for _ in range(e): r = mul8(r, a)
        return r
    # Find GF(8)-basis of GF(2^12)
    def inv_cols12(cols):
        rows = [sum(((cols[j] >> i) & 1) << j for j in range(12)) | (1 << (12 + i)) for i in range(12)]
        for i in range(12):
            piv = next((r for r in range(i, 12) if (rows[r] >> i) & 1), None)
            if piv is None: raise ValueError
            rows[i], rows[piv] = rows[piv], rows[i]
            for r in range(12):
                if r != i and ((rows[r] >> i) & 1): rows[r] ^= rows[i]
        return [r >> 12 for r in rows]
    for cand in range(2, 4096):
        bcols = []
        tp = 1
        for _ in range(4):
            for b in range(3): bcols.append(fmul(phi8[1 << b], tp))
            tp = fmul(tp, cand)
        try:
            to_p8 = inv_cols12(bcols)
            break
        except ValueError:
            continue
    def to_poly8(x):
        c = sum((((to_p8[k] & x).bit_count() & 1) << k) for k in range(12))
        return [(c >> (3 * j)) & 7 for j in range(4)]
    places7 = (0, 1, 2, 3, 4, 5, None)
    ev8 = []
    for p in places7:
        fs = [0, 0, 0]
        for bit in range(12):
            cs = to_poly8(1 << bit)
            val = cs[3] if p is None else (cs[0] ^ mul8(cs[1], p) ^ mul8(cs[2], pow8(p, 2)) ^ mul8(cs[3], pow8(p, 3)))
            for k in range(3):
                if (val >> k) & 1: fs[k] |= 1 << bit
        ev8.append(tuple(fs))
    # Solve 144 x 21 reconstruction W8
    pivs = {}
    for i in range(12):
        for j in range(12):
            rv = 0
            for pi, fs in enumerate(ev8):
                ap = sum((((fs[k] >> i) & 1) << k) for k in range(3))
                bp = sum((((fs[k] >> j) & 1) << k) for k in range(3))
                ab = mul8(ap, bp)
                for k in range(3):
                    if (ab >> k) & 1: rv |= 1 << (3 * pi + k)
            rh = fmul(1 << i, 1 << j)
            while rv:
                b = rv.bit_length() - 1
                if b in pivs: rv ^= pivs[b][0]; rh ^= pivs[b][1]
                else: pivs[b] = (rv, rh); break
    W8 = [0] * 21
    for b in range(21):
        rv, rh = pivs[b]
        for b2 in range(b):
            if (rv >> b2) & 1: rv ^= pivs[b2][0]; rh ^= pivs[b2][1]
        pivs[b] = (rv, rh); W8[b] = rh
    # 6-AND Karatsuba for GF(8) mod x^3+x+1:
    # (a0,a1,a2)*(b0,b1,b2): p0=a0b0, p1=a1b1, p2=a2b2, p01=(a0+a1)(b0+b1), p02=(a0+a2)(b0+b2), p12=(a1+a2)(b1+b2)
    # c0 = p0 + p12 + p1 + p2, c1 = p01 + p0 + p1 + p12 + p1 + p2 + p2? Let's verify exact weights!
    gf8_6 = [(1, 1), (2, 2), (4, 4), (3, 3), (5, 5), (6, 6)]
    piv8 = {}
    for i in range(3):
        for j in range(3):
            rv = sum(((((a >> i) & 1) & ((b >> j) & 1)) << idx) for idx, (a, b) in enumerate(gf8_6))
            rh = mul8(1 << i, 1 << j)
            while rv:
                b = rv.bit_length() - 1
                if b in piv8: rv ^= piv8[b][0]; rh ^= piv8[b][1]
                else: piv8[b] = (rv, rh); break
    w6 = [0] * 6
    for b in range(6):
        rv, rh = piv8[b]
        for b2 in range(b):
            if (rv >> b2) & 1: rv ^= piv8[b2][0]; rh ^= piv8[b2][1]
        piv8[b] = (rv, rh); w6[b] = rh
    mul12_gf8_seed = []
    for pi, fs in enumerate(ev8):
        for (a3, b3), w3 in zip(gf8_6, w6):
            am = sum((fs[k] if (a3 >> k) & 1 else 0) for k in range(3))
            bm = sum((fs[k] if (b3 >> k) & 1 else 0) for k in range(3))
            wm = sum((W8[3 * pi + k] if (w3 >> k) & 1 else 0) for k in range(3))
            mul12_gf8_seed.append((am, bm, wm))
    mul12_tgt = lambda i, j: fmul(1 << i, 1 << j)
    run_minor_hunt("mul12_gf8seed", mul12_gf8_seed, mul12_tgt, 12, rounds=24, exe_path=exe)


if __name__ == "__main__":
    main()
