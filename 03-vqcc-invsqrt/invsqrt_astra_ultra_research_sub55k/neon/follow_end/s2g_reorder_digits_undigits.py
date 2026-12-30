import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys
import time
from itertools import combinations
from pathlib import Path

ROOT_PARENT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
sys.path.insert(0, str(ROOT_PARENT / "research"))
import guard

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\base")
sys.path.insert(0, str(BASE))

import numpy as np
from prefix import solve as gf2_solve
from s2e_q18_65T_verify import load_care, dedup, min_quad_rank_with_terms

def pack(v):
    return int.from_bytes(np.packbits(v.astype(np.uint8), bitorder="little"), "little")

def check_fn(bits, in_names, out_name):
    try:
        X, y = dedup(bits, in_names, out_name)
    except AssertionError:
        return None
    m, n = X.shape
    cols = [pack(np.ones(m, dtype=np.int64))] + [pack(X[:, j]) for j in range(n)]
    deg = None
    for d in range(1, min(n, 5) + 1):
        if d >= 2:
            for comb in combinations(range(n), d):
                v = np.ones(m, dtype=np.int64)
                for j in comb: v &= X[:, j]
                cols.append(pack(v))
        if gf2_solve(cols, pack(y)) is not None:
            deg = d
            break
    rk = None
    if deg == 2:
        rk, _, _ = min_quad_rank_with_terms(X, y, max_null=12)
    return dict(m=m, n=n, deg=deg, quad_rk=rk)

def check_deg3_mc(bits, in_names, out_name, max_trials=5000):
    """For a degree-3 function y(X), check if MC <= 2 (1 internal product m0 + rank-1 in (X,m0))
    or MC <= 3 (1 internal product m0 + rank-2 in (X,m0))!"""
    X, y = dedup(bits, in_names, out_name)
    m, n = X.shape
    X_aug = np.column_stack([np.ones(m, dtype=np.int64), X])
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    base_x = [pack(np.ones(m, dtype=np.int64))] + [pack(X[:, j]) for j in range(n)] + [pack(X[:, i] & X[:, j]) for i, j in pairs]
    y_pk = pack(y)
    rng = np.random.default_rng(77)

    # Build affine vectors on X
    lin = [np.zeros(m, dtype=np.int64) for _ in range(1 << (n + 1))]
    for mk in range(1, 1 << (n + 1)):
        lsb = mk & -mk
        lin[mk] = lin[mk ^ lsb] ^ X_aug[:, lsb.bit_length() - 1]

    best_rk = 99
    best_hit = None
    for tr in range(max_trials):
        l0 = int(rng.integers(1, 1 << (n + 1)))
        r0 = int(rng.integers(1, 1 << (n + 1)))
        m0 = lin[l0] & lin[r0]
        cols = base_x + [pack(m0)] + [pack(m0 & X[:, j]) for j in range(n)]
        if gf2_solve(cols, y_pk) is not None:
            rk, lin_t, prods = min_quad_rank_with_terms(np.column_stack([X, m0]), y, max_null=10)
            if rk is not None and rk < best_rk:
                best_rk = rk
                best_hit = (l0, r0, rk, lin_t, prods)
                if rk <= 1:
                    break
    return best_hit

def main():
    bits = load_care()

    print("=== 1. RESTORE (UNDIGITS) ALTERNATIVE ORDERINGS & SUBFUNCTIONS ===")
    tests_restore = [
        # Reorder q18 -> q20 -> q19!
        (["q18", "w21", "w22", "w23", "w24", "w25"], "q20"),
        (["q18", "q20", "w21", "w22", "w23", "w24", "w25"], "q19"),
        (["q18", "q20", "w21", "w22", "w23", "w24", "q21"], "q19"),  # after w25 undo!
        # Reorder q20 FIRST!
        (["q17", "w21", "w22", "w23", "w24", "w25"], "q20"),
        (["q17", "w20", "w21", "w22", "w23", "w24", "w25"], "q20"),
        (["q17", "q20", "w20", "w21", "w22", "w23", "w24", "w25"], "q18"),
        (["q17", "q20", "w20", "w21", "w22", "w23", "w24", "q21"], "q18"),
        (["q17", "q20", "w20", "w21", "w23", "w24", "w25"], "q18"),  # WITHOUT w22?!
        (["q17", "q20", "w20", "w21", "w22", "w23", "w24", "w25"], "q19"),
        # Reorder q19 FIRST!
        (["q17", "w20", "w21", "w22", "w23", "w24", "w25"], "q19"),
        (["q19", "w22", "w23", "w24", "w25"], "q20"),
        (["q17", "q19", "w20", "w21", "w22", "w23", "w24", "w25"], "q18"),
        (["q17", "q19", "q20", "w20", "w21", "w22", "w23", "w24", "w25"], "q18"),
        (["q17", "q19", "q20", "w20", "w21", "w23", "w24", "w25"], "q18"),  # WITHOUT w22?!
        (["q17", "q19", "q20", "w20", "w21", "w22", "w24", "w25"], "q18"),  # WITHOUT w23?!
        (["q17", "q19", "q20", "w20", "w21", "w22", "w23", "w25"], "q18"),  # WITHOUT w24?!
        (["q17", "q19", "q20", "w20", "w21", "w23", "w24", "q21"], "q18"),
        # Check q20 -> q19 -> q18 (WITHOUT w22 for q18?!):
        (["q17", "q19", "q20", "w20", "w21", "w22", "w23", "w24", "q21"], "q18"),
    ]
    for ins, out in tests_restore:
        r = check_fn(bits, ins, out)
        print(f"  {out}({','.join(ins)}): {r}")

    print("\n=== 2. RECODE (DIGITS) ALTERNATIVE ORDERINGS & SUBFUNCTIONS ===")
    tests_recode = [
        # Compute w24 BEFORE w23!
        (["q21", "q20", "q19", "q18", "q17", "w22"], "w24"),
        (["q21", "q20", "q19", "q18", "w22"], "w24"),
        (["q21", "q20", "q19", "w22"], "w24"),
        # Compute w25 BEFORE w23!
        (["q21", "q20", "q19", "q18", "q17", "w22"], "w25"),
        (["q21", "q20", "q19", "q18", "w22"], "w25"),
        (["q21", "q20", "q19", "w22"], "w25"),
        # Compute w23 AFTER w24 (and/or w25)! Can we HMR q20 or q19 or q18 BEFORE w23?!
        (["q21", "q19", "q18", "q17", "w22", "w24"], "w23"),  # without q20!
        (["q21", "q20", "q18", "q17", "w22", "w24"], "w23"),  # without q19!
        (["q21", "q20", "q19", "q17", "w22", "w24"], "w23"),  # without q18!
        (["w25", "q19", "q18", "q17", "w22", "w24"], "w23"),  # after w25 replaces q21, without q20!
        (["w25", "q20", "q18", "q17", "w22", "w24"], "w23"),  # without q19!
        (["w25", "q20", "q19", "q18", "q17", "w22", "w24"], "w23"),  # all avail!
        (["q21", "q20", "q19", "q18", "q17", "w22", "w24"], "w23"),
    ]
    for ins, out in tests_recode:
        r = check_fn(bits, ins, out)
        print(f"  {out}({','.join(ins)}): {r}")

    # Check MC of promising degree-3 hits!!
    print("\n=== 3. CHECKING MC OF PROMISING DEG-3 REORDERED FUNCTIONS ===")
    for ins, out in [
        (["q19", "w22", "w23", "w24", "w25"], "q20"),
        (["q18", "q20", "w21", "w22", "w23", "w24", "w25"], "q19"),
        (["q21", "q20", "q19", "q18", "w22"], "w24"),
        (["q21", "q20", "q19", "q18", "q17", "w22"], "w24"),
        (["q21", "q19", "q18", "q17", "w22", "w24"], "w23"),
        (["w25", "q19", "q18", "q17", "w22", "w24"], "w23"),
        (["q21", "q20", "q18", "q17", "w22", "w24"], "w23"),
        (["w25", "q20", "q18", "q17", "w22", "w24"], "w23"),
        (["q17", "q19", "q20", "w20", "w21", "w23", "w24", "w25"], "q18"),
        (["q17", "q19", "q20", "w20", "w21", "w22", "w23", "w24", "w25"], "q18"),
    ]:
        r = check_fn(bits, ins, out)
        if r is not None and r["deg"] == 3 and r["n"] <= 7:
            hit = check_deg3_mc(bits, ins, out, max_trials=6000)
            print(f"  MC check {out}({','.join(ins)}) [deg=3]: {f'MC={1+hit[2]} (l0={hit[0]},r0={hit[1]},prods={hit[4]})' if hit else 'None found in 6k'}")

if __name__ == "__main__":
    main()
