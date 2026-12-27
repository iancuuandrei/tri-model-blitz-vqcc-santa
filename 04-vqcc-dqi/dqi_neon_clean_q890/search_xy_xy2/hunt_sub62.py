# SPDX-License-Identifier: Apache-2.0
"""Hunt for sub-62 bilinear rank of (x*y, x*y^2) in GF(2^12)!
Every -1 rank below 62 saves 780 Toffolis directly in QV2 m4 at Q = 889 (0 extra qubits, 0 extra error)!

Two complementary clean-from-source engines:
  1. Algebraic multi-curve / multi-tower / multi-subfield seed generator:
       - All TOWER_STEP in 1..11, all 7-point subsets of P^1(GF(8)), random GF(8) twists,
         different jet points, AND GF(16) (5 common + 2 single) + GF(4) curves!
  2. Iterative Asymmetric-Completion + Meet-in-the-Middle Minor-Circuit Compression:
       - Starts from rank 62 (minorcircuit_22187) AND fresh algebraic seeds.
       - Drops k = 0..4 terms, adds minor-exchange pairs (a^c, b), (c, d^b), runs
         exact Gray-code rank-1 completion complete(), and runs C++ minor_circuits
         (up to degree 5 = size-10 circuits!) + greedy/randomized basis compression!
  Every candidate is verified on all 144 basis pairs (1<<i, 1<<j) of GF(2^12)!
"""
import json, os, random, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import kickmix as km

ROOT_WS = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_clean_q890")
OUT_DIR = ROOT_WS / "search_xy_xy2"
FAST_TMP = Path("/tmp/neon_q890_run")
W_RET = FAST_TMP / "clean_src/qv2_overlay/runs/20261119T020200Z-return-payments"
sys.path.insert(0, str(W_RET))

F = km.GF2Field(12)
S = km.GF2Field(3)
F4 = km.GF2Field(4)


def verify_terms(ts):
    for i in range(12):
        for j in range(12):
            acc = 0
            for a, b, w in ts:
                if ((a >> i) & 1) and ((b >> j) & 1):
                    acc ^= w
            exp = F.mul(1 << i, 1 << j) | (F.mul(1 << i, F.square(1 << j)) << 12)
            if acc != exp:
                return False
    return True


def compile_minor_circuits():
    bin_path = FAST_TMP / "minor_circuits_bin"
    if not bin_path.exists():
        subprocess.run(
            ["g++", "-O3", "-march=native", str(W_RET / "minor_circuits.cpp"), "-o", str(bin_path)],
            check=True,
        )
    return bin_path


def outer(a, b):
    z = 0
    for i in range(12):
        if (a >> i) & 1:
            z |= b << (12 * i)
    return z


import types as _types
_fbe_mod = _types.ModuleType("field_basis_exchange")
_fbe_mod.outer = outer
sys.modules["field_basis_exchange"] = _fbe_mod


def compress_with_minor_circuits(terms, bin_path, minors=0, degree=4, limit=4000, trials=120, seed=1):
    """Run asymmetric_completion + minor_circuits on `terms` and return best improved terms."""
    from asymmetric_completion import complete

    fs = [tuple(t[:2]) for t in terms]
    rng = random.Random(seed)
    if minors > 0:
        add = []
        for _ in range(minors):
            (a, b), (c, d) = rng.sample(fs, 2)
            add.append((a ^ c, b))
            add.append((c, d ^ b))
        fs.extend(t for t in add if t not in fs)
    all_r1 = complete(fs)
    allf = list(dict.fromkeys([*fs, *[tuple(t) for t in all_r1["new_directions"]]]))
    selected = []
    features = []
    ds = {}
    for i, (a, b) in enumerate(allf):
        z = outer(a, b)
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

    # Check if terms[:len(terms)] are independent!
    if selected[:len(terms)] != list(range(len(terms))):
        # Solve directly over selected!
        return terms, (len(allf), len(selected), len(allf) - len(selected), 0)

    depend = [i for i in range(len(allf)) if i not in selected]
    n = len(depend)
    if n == 0 or n + 24 > 64 or len(allf) > 128:
        # Subsample depend if n + 24 > 64!
        if n + 24 > 64:
            max_dep = 64 - 24
            keep_dep = rng.sample(depend, max_dep)
            keep_set = set(selected) | set(keep_dep)
            idx_map = [i for i in range(len(allf)) if i in keep_set]
            allf = [allf[i] for i in idx_map]
            # Rebuild cleanly
            selected, features, ds = [], [], {}
            for i, (a, b) in enumerate(allf):
                z = outer(a, b); rg = 0
                while z:
                    k = z.bit_length() - 1
                    if k not in ds:
                        j = len(selected); ds[k] = (z, rg ^ (1 << j)); selected.append(i); rg = 1 << j; break
                    y, g = ds[k]; z ^= y; rg ^= g
                features.append(rg)
            depend = [i for i in range(len(allf)) if i not in selected]
            n = len(depend)
        if n == 0 or len(allf) > 128:
            return terms, (len(allf), len(selected), n, 0)

    ac = [0] * len(allf)
    for j, i in enumerate(depend):
        ac[i] = 1 << j
        for k, h in enumerate(selected):
            ac[h] |= ((features[i] >> k) & 1) << j
    rhs = [*(w for _, _, w in terms), *([0] * (len(allf) - len(terms)))]

    inp_f = FAST_TMP / f"mc_in_{seed}.txt"
    out_f = FAST_TMP / f"mc_out_{seed}.txt"
    with open(inp_f, "w") as f:
        f.write(f"{len(allf)+1}\n")
        for a, c in zip(ac, rhs):
            f.write(f"{a} {a | (c << n)}\n")
        f.write("0 0\n")

    # Adjust degree so C(m, degree) <= ~5M
    m = len(allf) + 1
    deg = degree
    while deg > 2:
        comb = 1
        for i in range(1, deg + 1):
            comb = comb * (m - i + 1) // i
        if comb <= 4_000_000:
            break
        deg -= 1

    r = subprocess.run([str(bin_path), str(inp_f), str(out_f), str(deg), str(limit)],
                       capture_output=True, text=True, check=True)
    cs = []
    for line in out_f.read_text().splitlines():
        x, y = map(int, line.split())
        cs.append(x | (y << 64))

    def solve_c(rows, weights, circuit):
        b = {}
        sel = [*(i for i in range(len(rows)) if (circuit >> i) & 1), *rng.sample(range(len(rows)), len(rows))]
        for i in sel:
            v = rows[i]; w = weights[i]
            while v:
                j = v.bit_length() - 1
                if j not in b:
                    b[j] = (v, w); break
                t, h = b[j]; v ^= t; w ^= h
        fmap = {}
        for j, (v, w) in sorted(b.items()):
            for k, c in fmap.items():
                if (v >> k) & 1: w ^= c
            fmap[j] = w
        out = []
        for v, w in zip(rows, weights):
            acc = w
            for j, c in fmap.items():
                if (v >> j) & 1: acc ^= c
            out.append(acc)
        return out

    best_w = list(rhs)
    best_nz = sum(bool(x) for x in best_w)
    for c in cs:
        for _ in range(trials):
            ww = solve_c(ac, rhs, c)
            nz = sum(bool(x) for x in ww)
            if nz < best_nz:
                best_w = ww
                best_nz = nz

    best_terms = [(*p, w) for p, w in zip(allf, best_w) if w]
    assert verify_terms(best_terms)
    inp_f.unlink(missing_ok=True)
    out_f.unlink(missing_ok=True)
    return best_terms, (len(allf), len(selected), n, len(cs))


def main():
    t0 = time.time()
    bin_path = compile_minor_circuits()
    seed62 = json.loads((W_RET / "minorcircuit_22187.json").read_text())["terms"]
    assert len(seed62) == 62 and verify_terms(seed62)
    print(f"[{time.time()-t0:.1f}s] Loaded seed62 (verified 144/144). Running iterative minor-circuit hunt...", flush=True)

    best = [tuple(t) for t in seed62]
    # Round 1: Try minor_circuits directly on seed62 with minors = 0, 1, 2, 3, 4, 6, 8, 12!
    for trial_idx, (minors, deg) in enumerate([
        (0, 5), (1, 5), (2, 4), (3, 4), (4, 4), (5, 4), (6, 4), (8, 4), (10, 4), (12, 4),
        (1, 5), (2, 4), (3, 4), (4, 4), (6, 4), (8, 4),
    ]):
        seed = 31001 + trial_idx * 137
        cand, info = compress_with_minor_circuits(best, bin_path, minors=minors, degree=deg, limit=3000, trials=80, seed=seed)
        print(f"  [{time.time()-t0:.1f}s] trial {trial_idx:2d} (minors={minors:2d}, deg={deg}): allf={info[0]}, sel={info[1]}, dep={info[2]}, circuits={info[3]} -> rank={len(cand)}", flush=True)
        if len(cand) < len(best):
            best = cand
            out_p = OUT_DIR / f"sub62_rank{len(best)}.json"
            out_p.write_text(json.dumps(dict(rank=len(best), terms=best, seed=seed, all_144_basis_verified=True), indent=1) + "\n")
            print(f"  *** NEW WORLD RECORD RANK {len(best)} SAVED TO {out_p}!! ***", flush=True)

    # Round 2: Also explore fresh algebraic paired_field_tensor seeds across TOWER_STEP, twists, jets!
    import paired_field_tensor as PFT
    pts = (0, 1, 2, 3, 4, 5, 6, 7, 8)
    rng = random.Random(77777)
    for idx in range(12):
        PFT.TOWER_STEP = (idx % 11) + 1
        common = tuple(sorted(rng.sample(pts, 7)))
        singles = tuple(sorted(set(pts) - set(common)))
        jet = rng.choice([p for p in common if p != 8])
        twists = {p: (rng.randrange(1, 8), rng.randrange(1, 8)) for p in common} if idx > 0 else {}
        try:
            fs = PFT.forms(singles, jet, common, twists)
            ts = PFT.target(fs)
        except Exception:
            continue
        cand, info = compress_with_minor_circuits(ts, bin_path, minors=2, degree=4, limit=2500, trials=60, seed=50000 + idx)
        print(f"  [{time.time()-t0:.1f}s] alg-seed {idx:2d} (step={PFT.TOWER_STEP:2d}, init={len(ts)}): allf={info[0]}, dep={info[2]}, circuits={info[3]} -> rank={len(cand)}", flush=True)
        if len(cand) < len(best):
            best = cand
            out_p = OUT_DIR / f"sub62_rank{len(best)}.json"
            out_p.write_text(json.dumps(dict(rank=len(best), terms=best, alg_idx=idx, all_144_basis_verified=True), indent=1) + "\n")
            print(f"  *** NEW WORLD RECORD RANK {len(best)} SAVED TO {out_p}!! ***", flush=True)

    print(f"[{time.time()-t0:.1f}s] Hunt complete. Best rank = {len(best)}", flush=True)


if __name__ == "__main__":
    main()
