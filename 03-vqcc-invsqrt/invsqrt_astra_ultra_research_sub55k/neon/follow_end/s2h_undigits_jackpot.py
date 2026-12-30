import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys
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

def main():
    bits = load_care()

    print("=== 1. CHECK q18 WHEN q19, q20, q21 ARE ALREADY RESTORED!! ===")
    for ins in [
        ["q21", "q20", "q19", "q17", "w22", "w23"],
        ["q21", "q20", "q19", "q17", "w21", "w22", "w23"],
        ["q21", "q20", "q19", "q17", "w20", "w21", "w22", "w23"],
        ["q21", "q20", "q19", "q17", "w20", "w21", "w22"],       # WITHOUT w23!!
        ["q21", "q20", "q19", "q17", "w21", "w22"],              # WITHOUT w23, w20!!
        ["q20", "q19", "q17", "w21", "w22", "w23"],
        ["q20", "q19", "q17", "w20", "w21", "w22", "w23"],
        ["q19", "q17", "w20", "w21", "w22", "w23"],
        ["q19", "q17", "w20", "w21", "w22"],                     # WITHOUT w23, w24, w25!!
        ["q19", "q17", "w21", "w22", "w23"],
        ["q21", "q20", "q19", "q17", "w20", "w22", "w23"],
        ["w25", "q20", "q19", "q17", "w22", "w23"],
        ["w25", "q20", "q19", "q17", "w21", "w22", "w23"],
    ]:
        print(f"  q18({','.join(ins)}): {check_fn(bits, ins, 'q18')}")

    print("\n=== 2. CHECK q19 FIRST (FROM SUBSETS OF q17, w20..w25)!! ===")
    for ins in [
        ["w21", "w22", "w23", "w24", "w25"],
        ["w20", "w21", "w22", "w23", "w24", "w25"],
        ["q17", "w21", "w22", "w23", "w24", "w25"],
        ["q17", "w20", "w21", "w22", "w23", "w24", "w25"],
    ]:
        print(f"  q19({','.join(ins)}): {check_fn(bits, ins, 'q19')}")

    print("\n=== 3. CHECK q20 FIRST (FROM SUBSETS OF q17, w20..w25)!! ===")
    for ins in [
        ["w22", "w23", "w24", "w25"],
        ["w21", "w22", "w23", "w24", "w25"],
        ["w20", "w21", "w22", "w23", "w24", "w25"],
        ["q17", "w22", "w23", "w24", "w25"],
        ["q17", "w21", "w22", "w23", "w24", "w25"],
    ]:
        print(f"  q20({','.join(ins)}): {check_fn(bits, ins, 'q20')}")

    print("\n=== 4. CHECK q19 AFTER q20 AND q21 (WITHOUT q18!!) ===")
    for ins in [
        ["q21", "q20", "w21", "w22", "w23", "w24"],
        ["q21", "q20", "w21", "w22", "w23"],
        ["q21", "q20", "q17", "w21", "w22", "w23"],
        ["q21", "q20", "q17", "w20", "w21", "w22", "w23"],
        ["w25", "q20", "w21", "w22", "w23", "w24"],
        ["w25", "q20", "q17", "w21", "w22", "w23", "w24"],
        ["w25", "q20", "q17", "w20", "w21", "w22", "w23"],
    ]:
        print(f"  q19({','.join(ins)}): {check_fn(bits, ins, 'q19')}")

    print("\n=== 5. CHECK IF q18, q19, q20 SIMPLIFY WITH q16, q15, w19!! ===")
    # Quick scan on x=1..20000 (or care set including q16, q15, w19? Wait: first check exact minimal subsets above!)

if __name__ == "__main__":
    main()
