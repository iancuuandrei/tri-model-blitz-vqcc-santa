import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys
from pathlib import Path

ROOT_PARENT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
sys.path.insert(0, str(ROOT_PARENT / "research"))
import guard

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\base")
sys.path.insert(0, str(BASE))

import numpy as np
from prefix import solve as gf2_solve
import formulae as F
from s2e_q18_65T_verify import load_care, dedup, min_quad_rank_with_terms

def pack(v):
    return int.from_bytes(np.packbits(v.astype(np.uint8), bitorder="little"), "little")

def main():
    bits = load_care()
    # All 95 care states with all 11 variables!
    X18 = np.column_stack([bits[k] for k in F.q18["inputs"]]).astype(np.int64)  # 95 x 7
    y18 = bits["q18"].astype(np.int64)
    y19 = bits["q19"].astype(np.int64)
    y20 = bits["q20"].astype(np.int64)

    # q18's m0, m1, b=m0^m1, m2'(r_mk=56), a_new=m0^m2'
    m0 = (X18[:, 0] ^ X18[:, 1] ^ X18[:, 3] ^ X18[:, 5]) & X18[:, 4]
    m1 = (X18[:, 0] ^ X18[:, 1] ^ X18[:, 2] ^ X18[:, 4] ^ X18[:, 6] ^ m0) & (X18[:, 5] ^ X18[:, 6])
    b = m0 ^ m1
    m2p = (X18[:, 0] ^ X18[:, 1] ^ X18[:, 3] ^ X18[:, 4] ^ X18[:, 5] ^ b) & (X18[:, 2] ^ X18[:, 3] ^ X18[:, 4])
    a_new = m0 ^ m2p

    print("=== 1. JOINT (q18, q19) USING q18'S LIVE INTERMEDIATE b = m0 ^ m1 ===")
    for nm, M_in in [
        ("(X18, q18, b)", np.column_stack([X18, y18, b])),
        ("(X18, q18, m0)", np.column_stack([X18, y18, m0])),
        ("(X18, q18, m1)", np.column_stack([X18, y18, m1])),
        ("(X18, q18, b, a_new)", np.column_stack([X18, y18, b, a_new])),
        ("(X18, q18, m0, m1)", np.column_stack([X18, y18, m0, m1])),
        ("(X18, b)", np.column_stack([X18, b])),
        ("(X18, b, a_new)", np.column_stack([X18, b, a_new])),
    ]:
        rk19, lin19, pr19 = min_quad_rank_with_terms(M_in, y19, max_null=12)
        rk20, lin20, pr20 = min_quad_rank_with_terms(M_in, y20, max_null=12)
        print(f"  {nm:22s} -> q19 quad_rk={rk19}, q20 quad_rk={rk20}")
        if rk19 is not None and rk19 <= 4:
            print(f"    >>> JACKPOT q19!! rk={rk19}, lin={lin19}, prods={pr19}")
        if rk20 is not None and rk20 <= 3:
            print(f"    >>> JACKPOT q20!! rk={rk20}, lin={lin20}, prods={pr20}")

    # ALSO CHECK: What if we keep BOTH b (=q20 wire) AND compute q19 using 1 extra product m3?
    # Wait: if q19 is NOT deg-2 in (X18, q18, b), check if q19 IS deg-3 in (X18, q18, b)!
    # Even better: check if ANY r_mk in [56, 184, 246, 334, 384, 462] makes q19 deg-2 in (X18, q18, b, a_new)!
    print("\n=== 2. CHECK ALL 6 r_mk FOR q19 IN (X18, q18, b, a_new) ===")
    Xb = np.column_stack([X18, b])
    left_v = X18[:, 0] ^ X18[:, 1] ^ X18[:, 3] ^ X18[:, 4] ^ X18[:, 5] ^ b
    for r_mk in [56, 184, 246, 334, 384, 462]:
        r_idx = [j for j in range(8) if (r_mk >> (j + 1)) & 1]
        r_v = np.bitwise_xor.reduce([Xb[:, j] for j in r_idx], axis=0)
        an = m0 ^ (left_v & r_v)
        rk19, _, _ = min_quad_rank_with_terms(np.column_stack([X18, y18, b, an]), y19, max_null=10)
        print(f"  r_mk={r_mk:3d}: q19 quad_rk={rk19}")

    # 3. ALSO CHECK: q19's OWN (m0, m1) from small('q19') AND formulae.q19!
    # Does q18 become simpler given q19's (a, b) — i.e. compute q19's a, b FIRST?!
    # Wait: q19's inputs include q18, so can't compute q19's a, b before q18.
    # HOWEVER, what about w23's (a, b) from small('w23') -> does w24 become rank-1 (1.0 T instead of 2.0 T!) given w23's b?!
    print("\n=== 3. JOINT (w23, w24) USING w23'S LIVE INTERMEDIATES (a, b) ===")
    X23 = np.column_stack([bits[k] for k in F.w23["inputs"]]).astype(np.int64)  # [q21, q20, q19, q18, q17, w22]
    y23 = bits["w23"].astype(np.int64)
    y24 = bits["w24"].astype(np.int64)
    a23 = (X23[:, 0] ^ X23[:, 1] ^ X23[:, 4] ^ X23[:, 5]) & (X23[:, 2] ^ X23[:, 3] ^ X23[:, 4] ^ X23[:, 5])
    b23 = (X23[:, 1] ^ X23[:, 2] ^ a23) & (X23[:, 4] ^ X23[:, 5] ^ a23)
    for nm, M_in in [
        ("(X23, w23, a23)", np.column_stack([X23, y23, a23])),
        ("(X23, w23, b23)", np.column_stack([X23, y23, b23])),
        ("(X23, w23, a23, b23)", np.column_stack([X23, y23, a23, b23])),
        ("(q21,q20,q19,w22,w23,b23)", np.column_stack([X23[:, 0], X23[:, 1], X23[:, 2], X23[:, 5], y23, b23])),
        ("(q21,q20,q19,w22,w23,a23)", np.column_stack([X23[:, 0], X23[:, 1], X23[:, 2], X23[:, 5], y23, a23])),
    ]:
        rk24, lin24, pr24 = min_quad_rank_with_terms(M_in, y24, max_null=12)
        print(f"  {nm:28s} -> w24 quad_rk={rk24}")
        if rk24 is not None and rk24 <= 1:
            print(f"    >>> JACKPOT w24!! rk={rk24}, lin={lin24}, prods={pr24}")

    # 4. ALSO CHECK: q19's (a, b) -> does q20 become rank-1 (1.0 T instead of 2.0 T!) given q19's a or b?!
    print("\n=== 4. JOINT (q19, q20) USING q19'S LIVE INTERMEDIATES (a, b) ===")
    X19 = np.column_stack([bits[k] for k in F.q19["inputs"]]).astype(np.int64)  # [q18, w21, w22, w23, w24, w25]
    a19 = (X19[:, 0] ^ X19[:, 1] ^ X19[:, 5]) & (X19[:, 2] ^ X19[:, 3] ^ X19[:, 4] ^ X19[:, 5])
    b19 = (X19[:, 0] ^ X19[:, 1] ^ X19[:, 2] ^ X19[:, 4] ^ a19) & (X19[:, 5] ^ a19)
    # Also formulae.q19 m0, m1, m2!
    m0_19 = X19[:, 2] & X19[:, 4]
    m1_19 = (X19[:, 0] ^ X19[:, 1] ^ X19[:, 5]) & (X19[:, 2] ^ X19[:, 3] ^ X19[:, 5])
    m2_19 = (X19[:, 0] ^ X19[:, 1] ^ X19[:, 3] ^ X19[:, 5] ^ m0_19) & (X19[:, 4] ^ X19[:, 5] ^ m1_19)
    for nm, M_in in [
        ("(X19, q19, a19)", np.column_stack([X19, y19, a19])),
        ("(X19, q19, b19)", np.column_stack([X19, y19, b19])),
        ("(X19, q19, a19, b19)", np.column_stack([X19, y19, a19, b19])),
        ("(X19, q19, m0_19, m1_19)", np.column_stack([X19, y19, m0_19, m1_19])),
        ("(X19, q19, m2_19)", np.column_stack([X19, y19, m2_19])),
    ]:
        rk20, lin20, pr20 = min_quad_rank_with_terms(M_in, y20, max_null=12)
        print(f"  {nm:28s} -> q20 quad_rk={rk20}")
        if rk20 is not None and rk20 <= 1:
            print(f"    >>> JACKPOT q20!! rk={rk20}, lin={lin20}, prods={pr20}")

if __name__ == "__main__":
    main()
