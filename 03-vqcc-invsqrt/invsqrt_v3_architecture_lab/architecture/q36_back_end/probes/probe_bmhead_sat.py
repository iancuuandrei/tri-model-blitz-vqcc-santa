# SPDX-License-Identifier: Apache-2.0
"""Exact SAT synthesis for ALL BM_HEAD Boolean functions (SPEC[16..13], frame16..14, w23, w22)
using EXACT care sets verified directly against skip/reduced.py's actual eval_spec / formulae!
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
from reduced import SPEC
import formulae as F
from probe_w21_synth import solve_k_and_sat
from probe_w21_smart import eval_sol

def eval_spec(g, bits):
    _, n, *z = g
    x = list(bits)
    def par(mask):
        val = 0
        for j in range(len(x)):
            if (mask >> j) & 1: val ^= x[j]
        return val
    for i in range(3):
        x.append(par(z[2 * i]) & par(z[2 * i + 1]))
    out = 0
    for i in range(z[6]):
        out ^= par(z[7 + 2 * i]) & par(z[8 + 2 * i])
    lin = z[-1]
    if lin >> len(x): out ^= 1
    for j in range(len(x)):
        if (lin >> j) & 1: out ^= x[j]
    return out

def build_prefix_bits():
    v = np.repeat(np.arange(128, dtype=np.int64), 256)
    u = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
    d = 257 + 2 * v
    use = (u <= (1 << 27) // (d - 1) + 16) & (u + 4095 >= -(1 << 27) // (d + 1) - 16)
    v, d, u = v[use], d[use], u[use]
    bits = {f'q{15 + i}': (v >> i) & 1 for i in range(7)}
    bits.update({f'v{i}': (v >> i) & 1 for i in range(7)})
    acc = (1 << 27) + u
    for t in range(18, 10, -1):
        bits[f'w{t + 9}'] = (acc >= 0).astype(np.int64)
        bits[f'r{t}'] = (acc >> 23) & 1
        acc -= np.where(acc >= 0, d << t, -(d << t))
    return bits

def main():
    bits = build_prefix_bits()
    N = len(bits['v0'])
    print(f"Prefix bins: {N}", flush=True)

    # Auto-detect exact inputs & targets of SPEC[16..13]!
    # Note: in reduced.py: rotate(c, v[8-g[1]:] + [reg[22]], q, g)
    # Wait: what is reg[22] at post13? Check against w21, ~w21, w22, ~w22, r12, r13!
    cand_targets = {
        "w26": bits['w26'], "~w26": 1^bits['w26'],
        "w25": bits['w25'], "~w25": 1^bits['w25'],
        "w25^w26": bits['w25']^bits['w26'], "~(w25^w26)": 1^bits['w25']^bits['w26'],
        "w24^w25": bits['w24']^bits['w25'], "~(w24^w25)": 1^bits['w24']^bits['w25'],
        "w23^w24": bits['w23']^bits['w24'], "~(w23^w24)": 1^bits['w23']^bits['w24'],
        "w22^w23": bits['w22']^bits['w23'], "~(w22^w23)": 1^bits['w22']^bits['w23'],
        "w24": bits['w24'], "w23": bits['w23'], "w22": bits['w22'],
        "w24^w26": bits['w24']^bits['w26'], "w23^w26": bits['w23']^bits['w26'],
    }
    for t in (16, 15, 14, 13):
        g = SPEC[t]; n = g[1]
        matched = None
        for r22_nm, r22_v in [("~w21", 1^bits['w21']), ("w21", bits['w21'])]:
            in_cols = [bits[f'v{j}'] for j in range(8 - n, 7)] + [r22_v]
            mat = np.column_stack(in_cols).astype(np.uint8)
            urows, inv = np.unique(mat, axis=0, return_inverse=True)
            got_u = np.array([eval_spec(g, r) for r in urows], dtype=np.int64)
            got_all = got_u[inv]
            for tnm, tv in cand_targets.items():
                if np.array_equal(got_all, tv):
                    matched = (r22_nm, tnm, urows, got_u)
                    break
            if matched: break
        if matched is None:
            # Always use ~w21 (exact wire value reg[22] in reduced.py!) and evaluate SPEC[t] directly on its reachable inputs!
            in_cols = [bits[f'v{j}'] for j in range(8 - n, 7)] + [1 ^ bits['w21']]
            mat = np.column_stack(in_cols).astype(np.uint8)
            urows = np.unique(mat, axis=0)
            got_u = np.array([eval_spec(g, r) for r in urows], dtype=np.int64)
            matched = ("~w21", "SPEC_exact", urows, got_u)
        r22_nm, tnm, Xt, yt = matched
        cur_cost = 3 + g[8]
        print(f"\n=== SPEC[{t}] == {tnm} on (v[{8-n}..6], {r22_nm}): cares={len(Xt)}/{1<<n}, currently {cur_cost}.0 T ===", flush=True)
        tries = [(2, 1), (1, 2), (1, 1)] if cur_cost == 4 else [(3, 1), (2, 2)]
        for ki, ko in tries:
            st, dt, sol = solve_k_and_sat(Xt, yt.astype(np.uint8), ki, ko, max_conf=250000)
            print(f"  SPEC[{t}] ({ki}+{ko}={ki+ko} T, vs {cur_cost} T): {st} in {dt:.2f}s", flush=True)
            if sol:
                assert np.array_equal(eval_sol(Xt, sol), yt)
                print(f"  *** JACKPOT!! SPEC[{t}]: {cur_cost}.0 T -> {ki+ko}.0 T (-{cur_cost-ki-ko}.0 T)!! ***", flush=True)
                Path(__file__).with_name(f"spec{t}_sat_{ki}_{ko}.json").write_text(json.dumps(sol, indent=2))
                break

    # Check frame16, frame15, frame14 (n=5, currently 3 T -> test 2 T!)
    for t in (16, 15, 14):
        prog = getattr(F, f"frame{t}")
        in_cols = [bits[nm] for nm in prog["inputs"]]
        want_vec = bits[f'w{t + 9}'] ^ bits[f'w{t + 10}']
        mat = np.column_stack(in_cols).astype(np.uint8)
        uniq = {tuple(mat[i].tolist()): int(want_vec[i]) for i in range(N)}
        Xt = np.array(sorted(uniq.keys()), dtype=np.uint8)
        yt = np.array([uniq[tuple(r.tolist())] for r in Xt], dtype=np.uint8)
        print(f"\n=== frame{t} (n=5, cares={len(Xt)}/32, currently 3.0 T) ===", flush=True)
        for ki, ko in [(1, 1), (0, 2)]:
            st, dt, sol = solve_k_and_sat(Xt, yt, ki, ko, max_conf=150000)
            print(f"  frame{t} ({ki}+{ko}={ki+ko} T): {st} in {dt:.2f}s", flush=True)
            if sol:
                assert np.array_equal(eval_sol(Xt, sol), yt)
                print(f"  *** JACKPOT!! frame{t}: 3.0 T -> {ki+ko}.0 T (-1.0 T)!! ***", flush=True)
                Path(__file__).with_name(f"frame{t}_sat_{ki}_{ko}.json").write_text(json.dumps(sol, indent=2))
                break

    # Check w23 (n=6, currently 4 T -> test 3 T!) and w22 (n=7, currently 6 T -> test 5 T!)
    for nm, cur_c, tries in [("w23", 4, [(2, 1), (1, 2)]), ("w22", 6, [(3, 2), (2, 3)])]:
        prog = getattr(F, nm)
        in_cols = [bits[k] for k in prog["inputs"]]
        want_vec = bits[nm]
        mat = np.column_stack(in_cols).astype(np.uint8)
        uniq = {tuple(mat[i].tolist()): int(want_vec[i]) for i in range(N)}
        Xt = np.array(sorted(uniq.keys()), dtype=np.uint8)
        yt = np.array([uniq[tuple(r.tolist())] for r in Xt], dtype=np.uint8)
        print(f"\n=== {nm} (n={len(prog['inputs'])}, cares={len(Xt)}/{1<<len(prog['inputs'])}, currently {cur_c}.0 T) ===", flush=True)
        for ki, ko in tries:
            st, dt, sol = solve_k_and_sat(Xt, yt, ki, ko, max_conf=250000)
            print(f"  {nm} ({ki}+{ko}={ki+ko} T): {st} in {dt:.2f}s", flush=True)
            if sol:
                assert np.array_equal(eval_sol(Xt, sol), yt)
                print(f"  *** JACKPOT!! {nm}: {cur_c}.0 T -> {ki+ko}.0 T (-1.0 T)!! ***", flush=True)
                Path(__file__).with_name(f"{nm}_sat_{ki}_{ko}.json").write_text(json.dumps(sol, indent=2))
                break

if __name__ == "__main__":
    main()
