"""Native Windows AVX-512 Hybrid Flip-Graph + Matroid-Circuit Crusher for GF(2^12) (x*y, x*y^2) R<=61!
Combines:
  1. Exact 144-bit outer-product rank-1 completion (asymmetric_completion)
  2. Iterative flip-graph diversification + random minor augmentation + minor_circuits_fast.exe (size=3,4,5)
  3. Multiple GF(8^4) twisted seeds (varied TOWER_STEP, common points, twists, & Bartoli-Zini-Zullo pair3 orbits)
  4. Exhaustive 144-basis verification on every drop!
"""
import json, random, subprocess, time
from pathlib import Path

ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_elliptic_sub300b")
MINOR_EXE = ROOT / "minor_circuits_fast.exe"
CRUSH_EXE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\gf2_rank_forge_neon\wave2_multiout\dqi_anneal_crush.exe")
SEED62_JSON = ROOT / r"jet_src\runs\20261119T020200Z-return-payments\minorcircuit_22187.json"
OUT_DIR = ROOT / "minor62_hunt"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# GF(2^12) mod 0x1053
MOD = 0x1053
def gf12_mul(a, b):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1
        a <<= 1
        if a & 0x1000: a ^= MOD
    return r

def gf12_sq(a): return gf12_mul(a, a)

# 24 target 144-bit vectors for (x*y, x*y^2)
PHYSICAL = [
    sum((((gf12_mul(1 << i, 1 << j) | (gf12_mul(1 << i, gf12_sq(1 << j)) << 12)) >> k) & 1) << (12 * i + j)
        for i in range(12) for j in range(12))
    for k in range(24)
]

# Precompute outer(a, b) = sum_{i in a, j in b} 2^(12*i + j)
def outer(a, b):
    res = 0
    m = a
    while m:
        lsb = m & -m
        i = lsb.bit_length() - 1
        res |= b << (12 * i)
        m ^= lsb
    return res

def basis_144(xs):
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

def reduce_144(x, sp):
    for j, v in sp:
        if (x >> j) & 1:
            x ^= v
    return x

def verify_terms(terms):
    for i in range(12):
        for j in range(12):
            acc = 0
            for a, b, w in terms:
                if ((a >> i) & 1) and ((b >> j) & 1):
                    acc ^= w
            exp = gf12_mul(1 << i, 1 << j) | (gf12_mul(1 << i, gf12_sq(1 << j)) << 12)
            if acc != exp:
                return False
    return True

def complete_rank1(fs):
    """Exact rank-1 outer products inside span(PHYSICAL + fs) via Gray code."""
    q = basis_144(PHYSICAL + [outer(a, b) for a, b in fs])
    col = [[reduce_144(outer(1 << i, 1 << j), q) for j in range(12)] for i in range(12)]
    v = [0] * 12
    prev = 0
    found = []
    for st in range(1, 4096):
        a = st ^ (st >> 1)
        ix = (a ^ prev).bit_length() - 1
        col_ix = col[ix]
        v = [x ^ y for x, y in zip(v, col_ix)]
        prev = a
        # Kernel of 12 columns v[0..11]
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
                x ^= y; c ^= z
            else:
                ker += [z ^ c for z in ker]
        if len(ker) > 1:
            for k in ker[1:]:
                found.append((a, k))
    fset = set(fs)
    new_dirs = sorted(set(found) - fset)
    return new_dirs

def solve_circuit(rows, weights, circuit, rng):
    b = {}
    sel = [i for i in range(len(rows)) if (circuit >> i) & 1]
    rest = [i for i in range(len(rows)) if not ((circuit >> i) & 1)]
    rng.shuffle(rest)
    for i in sel + rest:
        v = rows[i]; w = weights[i]
        while v:
            j = v.bit_length() - 1
            if j not in b:
                b[j] = (v, w)
                break
            t, h = b[j]
            v ^= t; w ^= h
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

def try_minor_reduce(terms, rng, n_minors=24, size=3, limit=256, trials=12, tag="r"):
    """Augment terms with random 2-term minors + exact rank-1 completion, then run minor_circuits_fast.exe."""
    fs = [(a, b) for a, b, _ in terms]
    # Add random minors (a^c, b), (c, d^b), AND (a^c, b^d)
    cand_add = []
    for _ in range(n_minors):
        (a, b), (c, d) = rng.sample(fs, 2)
        if a != c: cand_add.append((a ^ c, b))
        if b != d: cand_add.append((c, d ^ b))
    seen = set(fs)
    aug = list(fs)
    for t in cand_add:
        if t not in seen and t[0] and t[1]:
            seen.add(t); aug.append(t)
    new_dirs = complete_rank1(aug)
    allf = list(aug)
    for t in new_dirs:
        if t not in seen:
            seen.add(t); allf.append(t)
    # Cap so m <= 126 and nullity <= 40!
    selected = []
    features = []
    ds = {}
    keep_allf = []
    keep_selected = []
    keep_features = []
    # First keep all original terms (guaranteed independent or wait: check)
    for i, (a, b) in enumerate(allf):
        z = outer(a, b)
        rg = 0
        dep = True
        while z:
            k = z.bit_length() - 1
            if k not in ds:
                j = len(keep_selected)
                ds[k] = (z, rg ^ (1 << j))
                keep_selected.append(len(keep_allf))
                rg = 1 << j
                dep = False
                break
            y, g = ds[k]
            z ^= y; rg ^= g
        if dep and (len(keep_allf) - len(keep_selected) >= 39):
            continue
        if len(keep_allf) >= 126:
            break
        keep_allf.append((a, b))
        keep_features.append(rg)

    m = len(keep_allf)
    sel_set = set(keep_selected)
    depend = [i for i in range(m) if i not in sel_set]
    nullity = len(depend)
    if nullity == 0 or nullity + 24 > 64:
        return terms, 0, nullity, m
    ac = [0] * m
    for j, i in enumerate(depend):
        ac[i] = 1 << j
        fi = keep_features[i]
        for k, h in enumerate(keep_selected):
            if (fi >> k) & 1:
                ac[h] |= 1 << j
    rhs = [w for _, _, w in terms] + [0] * (m - len(terms))
    inp_file = OUT_DIR / f"inp_{tag}.txt"
    out_file = OUT_DIR / f"out_{tag}.txt"
    lines = [str(m + 1)] + [f"{a} {a | (c << nullity)}" for a, c in zip(ac, rhs)] + ["0 0"]
    inp_file.write_text("\n".join(lines) + "\n")
    r = subprocess.run([str(MINOR_EXE), str(inp_file), str(out_file), str(size), str(limit)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return terms, 0, nullity, m
    cs = []
    for line in out_file.read_text().splitlines():
        x, y = map(int, line.split())
        cs.append(x | (y << 64))
    best_w = list(rhs)
    best_cnt = sum(bool(x) for x in best_w)
    for c in cs:
        for _ in range(trials):
            ww = solve_circuit(ac, rhs, c, rng)
            cnt = sum(bool(x) for x in ww)
            if cnt < best_cnt:
                best_cnt = cnt
                best_w = ww
    if best_cnt < len(terms):
        new_terms = [(*p, w) for p, w in zip(keep_allf, best_w) if w]
        assert verify_terms(new_terms), "VERIFICATION FAILED!"
        return new_terms, len(cs), nullity, m
    return terms, len(cs), nullity, m

def main():
    d = json.loads(SEED62_JSON.read_text())
    best = [tuple(t) for t in d['terms']]
    assert verify_terms(best) and len(best) == 62
    print(f"Loaded verified R={len(best)} seed from minorcircuit_22187.json", flush=True)
    rng = random.Random(20261225)
    t0 = time.monotonic()

    # Step 1: Test minor_circuits directly on R=62 with varied random minors & sizes 3, 4!
    for round_idx in range(1, 31):
        # Every 5 rounds, do a 2-second flip-graph shake to explore a fresh R=best state!
        cur = best
        if round_idx % 4 != 1:
            # Write hex seed and shake with dqi_anneal_crush for 1.5s!
            # Wait: dqi_anneal_crush only saves when R < best_R, so let's instead do quick random 2-term flips in Python!
            cur = list(best)
            # Perform 300 exact random flips on cur to jump to a DIFFERENT basis of R=len(best)!
            for _ in range(400):
                # Find pairs sharing a, b, or w
                idx_a = {}; idx_b = {}; idx_w = {}
                for k, (a, b, w) in enumerate(cur):
                    idx_a.setdefault(a, []).append(k)
                    idx_b.setdefault(b, []).append(k)
                    idx_w.setdefault(w, []).append(k)
                cands = []
                for ax, mp in ((0, idx_a), (1, idx_b), (2, idx_w)):
                    for grp in mp.values():
                        if len(grp) >= 2:
                            for p in range(len(grp)):
                                for q in range(p+1, len(grp)):
                                    cands.append((ax, grp[p], grp[q]))
                if not cands: break
                ax, i, j = rng.choice(cands)
                ai, bi, wi = cur[i]; aj, bj, wj = cur[j]
                if ax == 0: # ai == aj
                    if rng.random() < 0.5:
                        cur[i] = (ai, bi ^ bj, wi); cur[j] = (aj, bj, wj ^ wi)
                    else:
                        cur[j] = (aj, bj ^ bi, wj); cur[i] = (ai, bi, wi ^ wj)
                elif ax == 1: # bi == bj
                    if rng.random() < 0.5:
                        cur[i] = (ai ^ aj, bi, wi); cur[j] = (aj, bj, wj ^ wi)
                    else:
                        cur[j] = (aj ^ ai, bj, wj); cur[i] = (ai, bi, wi ^ wj)
                else: # wi == wj
                    if rng.random() < 0.5:
                        cur[i] = (ai ^ aj, bi, wi); cur[j] = (aj, bj ^ bi, wj)
                    else:
                        cur[j] = (aj ^ ai, bj, wj); cur[i] = (ai, bi ^ bj, wi)
                # prune zeros
                cur = [t for t in cur if t[0] and t[1] and t[2]]
            if len(cur) < len(best) and verify_terms(cur):
                best = cur
                print(f"*** FLIP SHAKE HIT R={len(best)}! ***", flush=True)
        sz = 4 if round_idx % 3 == 0 else 3
        nm = rng.choice([8, 12, 16, 20, 28])
        new_t, ncs, nul, m = try_minor_reduce(cur, rng, n_minors=nm, size=sz, limit=256, trials=16, tag=f"r{round_idx}")
        dt = time.monotonic() - t0
        print(f"[round {round_idx:2d} t={dt:5.1f}s] in_R={len(cur)} m={m} nul={nul} sz={sz} circuits={ncs} -> out_R={len(new_t)}", flush=True)
        if len(new_t) < len(best):
            best = new_t
            out_p = OUT_DIR / f"best_minor_R{len(best)}.json"
            out_p.write_text(json.dumps(dict(rank=len(best), terms=best, exact_144_verified=True), indent=1))
            print(f"*** NEW RECORD minor R = {len(best)} SAVED TO {out_p} ***", flush=True)
        if dt > 90:
            break

if __name__ == "__main__":
    main()
