# SPDX-License-Identifier: Apache-2.0
"""Quick checks (15s total):
  1. Exact ANF degrees of SPEC[16, 15, 14, 13], w23, w22, q18, q19 -> exact MC lower bounds!
  2. Test w22 (4, 1) (5.5 T with 1 overwrite + 0.5 T CANDC on 3 ancillas -> -0.50 T!) via CaDiCaL SAT!
  3. Test S(7, 6) <= 8 and S(8, 7) <= 10 (exact small zero-supported shift bounds) + butterfly_net(L, K) table!
"""
import os, sys, time, json
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SKIP_ROOT = Path(__file__).resolve().parents[2] / "council58" / "skip"
sys.path.insert(0, str(SKIP_ROOT))
sys.path.insert(0, str(SKIP_ROOT / "vendor"))

import numpy as np
from norm_root import _butterfly_net
from reduced import SPEC
import formulae as F
from probe_bmhead_sat import build_prefix_bits, eval_spec
from probe_w21_synth import solve_k_and_sat
from probe_w21_smart import eval_sol
from probe_norm_peel_d5 import solve_peeled_shift

def min_anf_deg(X, y):
    """Exact minimum ANF degree of any Boolean extension of (X, y) on n vars."""
    M, n = X.shape
    for deg in range(n + 1):
        # Build all monomials of degree <= deg
        from itertools import combinations
        cols = [np.ones(M, dtype=np.uint8)]
        for d in range(1, deg + 1):
            for comb in combinations(range(n), d):
                v = np.ones(M, dtype=np.uint8)
                for j in comb: v &= X[:, j]
                cols.append(v)
        # Check if y in span(cols) over GF(2)
        def pk(v): return int.from_bytes(np.packbits(v, bitorder="little"), "little")
        bas = {}
        for c in cols:
            w = pk(c)
            while w:
                p = w.bit_length() - 1
                if p not in bas: bas[p] = w; break
                w ^= bas[p]
        z = pk(y)
        while z:
            p = z.bit_length() - 1
            if p not in bas: break
            z ^= bas[p]
        if z == 0:
            return deg
    return n

def main():
    print("=== 1. Butterfly swap counts vs 2L - 5 ===")
    for L in range(4, 12):
        row = []
        for K in range(max(1, L - 2), L):
            try: row.append((K, len(_butterfly_net(L, K))))
            except AssertionError: row.append((K, None))
        print(f"  L={L:2d} (2L-5={2*L-5:2d}): {row}")

    print("\n=== 2. Check exact S(7, 6) <= 8 and S(8, 7) <= 10 ===")
    solve_peeled_shift(7, 6, D_rem=3, max_swaps=8, allow_stage0_extra=True, max_conf=80000, label="S(7,6)<=8")
    solve_peeled_shift(8, 7, D_rem=3, max_swaps=10, allow_stage0_extra=True, max_conf=80000, label="S(8,7)<=10")

    print("\n=== 3. Exact ANF degrees (MC >= deg - 1!) of BM_HEAD & END digits ===")
    bits = build_prefix_bits()
    N = len(bits['v0'])
    for t in (16, 15, 14, 13):
        g = SPEC[t]; n = g[1]
        in_cols = [bits[f'v{j}'] for j in range(8 - n, 7)] + [1 ^ bits['w21']]
        mat = np.column_stack(in_cols).astype(np.uint8)
        urows = np.unique(mat, axis=0)
        yt = np.array([eval_spec(g, r) for r in urows], dtype=np.uint8)
        deg = min_anf_deg(urows, yt)
        print(f"  SPEC[{t}] (n={n}, cares={len(urows)}, cur={3+g[8]} T): min_ANF_deg={deg} => MC >= {deg-1}")

    for nm, cur in [("frame16", 3), ("frame15", 3), ("frame14", 3), ("w23", 4), ("w22", 6), ("q18", 6.5), ("q19", 4)]:
        prog = getattr(F, nm)
        in_cols = [bits[k] for k in prog["inputs"]]
        want = bits[nm] if nm in bits else (bits[f"w{int(nm[5:])+9}"] ^ bits[f"w{int(nm[5:])+10}"])
        mat = np.column_stack(in_cols).astype(np.uint8)
        uniq = {tuple(mat[i].tolist()): int(want[i]) for i in range(N)}
        Xt = np.array(sorted(uniq.keys()), dtype=np.uint8)
        yt = np.array([uniq[tuple(r.tolist())] for r in Xt], dtype=np.uint8)
        deg = min_anf_deg(Xt, yt)
        print(f"  {nm:8s} (n={Xt.shape[1]}, cares={len(Xt)}, cur={cur} T): min_ANF_deg={deg} => MC >= {deg-1}")

    print("\n=== 4. Test w22 (4, 1) = 5.5 T (1 overwrite + 0.5 T CANDC on 3 ancillas -> -0.50 T!) ===")
    prog = F.w22
    mat = np.column_stack([bits[k] for k in prog["inputs"]]).astype(np.uint8)
    uniq = {tuple(mat[i].tolist()): int(bits["w22"][i]) for i in range(N)}
    Xw = np.array(sorted(uniq.keys()), dtype=np.uint8)
    yw = np.array([uniq[tuple(r.tolist())] for r in Xw], dtype=np.uint8)
    st, dt, sol = solve_k_and_sat(Xw, yw, 4, 1, max_conf=250000)
    print(f"  w22 (4+1=5 ANDs -> 5.5 T on 3 anc): {st} in {dt:.2f}s", flush=True)
    if sol:
        assert np.array_equal(eval_sol(Xw, sol), yw)
        Path(__file__).with_name("w22_sat_4_1.json").write_text(json.dumps(sol, indent=2))
        print("  *** JACKPOT!! w22 5-AND (4+1) FOUND!! ***")

if __name__ == "__main__":
    main()
