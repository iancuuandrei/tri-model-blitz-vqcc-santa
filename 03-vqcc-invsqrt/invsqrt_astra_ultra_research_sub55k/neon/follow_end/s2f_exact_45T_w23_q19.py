import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys
import time
from pathlib import Path

ROOT_PARENT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
sys.path.insert(0, str(ROOT_PARENT / "research"))
import guard

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\base")
sys.path.insert(0, str(BASE))

import numpy as np
from prefix import solve as gf2_solve
import formulae as F
from logic import factors

def pack(v):
    return int.from_bytes(np.packbits(v.astype(np.uint8), bitorder="little"), "little")

def load_care():
    cache = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\tmp\care95.npy")
    states = np.load(cache)
    names = ["q17", "q18", "q19", "q20", "q21", "w20", "w21", "w22", "w23", "w24", "w25"]
    return {nm: (states >> i) & 1 for i, nm in enumerate(names)}

def dedup(bits, in_names, out_name):
    seen = {}
    rows, ys = [], []
    for i in range(len(bits[out_name])):
        k = tuple(int(bits[nm][i]) for nm in in_names)
        v = int(bits[out_name][i])
        if k in seen:
            assert seen[k] == v
            continue
        seen[k] = v
        rows.append(k); ys.append(v)
    return np.array(rows, dtype=np.int64), np.array(ys, dtype=np.int64)

def check_exact_45T_backwards(bits, fn_name):
    """
    EXACT EXHAUSTIVE test for 4.5-T CANDC schedule on 6-var function y(X) (47 care rows):
    In a 4.5-T schedule with budget=1:
      a = L0 & R0             (1 T)
      b = L1(x, a) & R1(x, a) (1 T)
      y = lin(x, b) ^ (L2(x, b) & R2(x, b)) ^ (L3(x) & R3(x))   [2 T, NO 'a' in outputs!!]
      (OR both output products use b: then y is quad_rank<=2 in (x, b), STILL only 2 linear factors of b:
       y = Q(x) ^ (b & L_b(x))!! Because b^2 = b, ANY degree-2 function of (x, b) is AFFINE in b:
       y = Q(x) ^ (b & L_b(x)) where Q(x) has degree <= 2 in x and L_b(x) is an affine form in x!!)
    WAIT A SECOND!! THAT'S 100% GENERAL!!
    EVERY degree-2 function of (x, b) has the EXACT form:
        y(x) = Q(x) ^ (b(x) & L_b(x))
    for SOME affine form L_b(x) (only 127 non-zero affine forms on 6 vars!!) and SOME quadratic Q(x)!!
    Therefore: ON THE SUBSET {x : L_b(x) == 0}, y(x) MUST EQUAL Q(x) (i.e. y(x) MUST HAVE DEGREE <= 2 ON {L_b == 0}!!)!
    Let's test ALL 127 affine forms L_b(x) EXHAUSTIVELY right now!!
    """
    prog = getattr(F, fn_name)
    X, y = dedup(bits, prog["inputs"], fn_name)
    m, n = X.shape  # 47 x 6
    X_aug = np.column_stack([np.ones(m, dtype=np.int64), X])
    # All 128 affine vectors
    aff = [np.zeros(m, dtype=np.int64) for _ in range(128)]
    for mk in range(1, 128):
        lsb = mk & -mk
        aff[mk] = aff[mk ^ lsb] ^ X_aug[:, lsb.bit_length() - 1]

    print(f"\n=== EXACT EXHAUSTIVE 127-FORM TEST FOR 4.5-T CANDC ON {fn_name} (m={m}, n={n}) ===")
    valid_Lb = []
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    for mk in range(2, 128):  # exclude constant 0 and constant 1 (y is not deg 2 on all 47 rows!)
        lb = aff[mk]
        z_idx = np.flatnonzero(lb == 0)
        if len(z_idx) == 0:
            continue
        Xz = X[z_idx]
        yz = y[z_idx]
        cols_z = [pack(np.ones(len(z_idx), dtype=np.int64))] + [pack(Xz[:, j]) for j in range(n)] + [pack(Xz[:, i] & Xz[:, j]) for i, j in pairs]
        sol = gf2_solve(cols_z, pack(yz))
        if sol is not None:
            valid_Lb.append((mk, len(z_idx), m - len(z_idx)))
    print(f"  Affine forms L_b where {fn_name} is deg<=2 on {{L_b == 0}}: {len(valid_Lb)} / 126!")
    for mk, nz, no in valid_Lb[:15]:
        print(f"    L_b mask={mk:3d} (|L_b=0|={nz}, |L_b=1|={no})")

    # ALSO TEST: what if L_b = const 1 (i.e. b appears linearly in y: y = Q(x) ^ b -> b = y ^ Q(x) has MC <= 2?!)
    # Check if y is deg <= 3 (already False for w23, q19!), wait: b = L1(x, a) & R1(x, a) CAN have deg 3 (if a in one factor)
    # OR deg 4? NO! a = L0 & R0 (deg 2), so (L1 ^ a) & R1 has deg <= 3, and (L1 ^ a) & (R1 ^ a) = L1&R1 ^ a&(1^L1^R1) ALSO has deg <= 3!!
    # WAIT A SECOND!! STOP EVERYTHING!!
    # b = L1(x, a) & R1(x, a) ALWAYS HAS DEGREE <= 3!!
    # So y = Q(x) ^ b ALWAYS HAS DEGREE <= 3!! Since w23 and q19 have DEGREE 4, L_b CANNOT BE CONSTANT 1 — L_b MUST BE NON-CONSTANT!!
    # AND for each valid L_b above: on {L_b == 1}, b = y ^ Q(x) MUST HAVE DEGREE <= 3 ON {L_b == 1}!!
    # Check WHICH of valid_Lb have a quadratic Q(x) (matching y on {L_b==0}) such that y ^ Q(x) is deg<=3 on {L_b==1} —
    # actually since Q(x) is deg<=2, y ^ Q(x) is deg<=3 on {L_b==1} IFF y ITSELF is deg<=3 on {L_b==1}!!
    # CHECK THAT RIGHT NOW!!
    from itertools import combinations
    triples = list(combinations(range(n), 3))
    deg3_ok = []
    for mk, nz, no in valid_Lb:
        o_idx = np.flatnonzero(aff[mk] == 1)
        Xo = X[o_idx]; yo = y[o_idx]
        cols3 = (
            [pack(np.ones(no, dtype=np.int64))]
            + [pack(Xo[:, j]) for j in range(n)]
            + [pack(Xo[:, i] & Xo[:, j]) for i, j in pairs]
            + [pack(Xo[:, i] & Xo[:, j] & Xo[:, k]) for i, j, k in triples]
        )
        if gf2_solve(cols3, pack(yo)) is not None:
            deg3_ok.append((mk, nz, no))
    print(f"  Of those, {fn_name} is ALSO deg<=3 on {{L_b == 1}}: {len(deg3_ok)}!!")
    for mk, nz, no in deg3_ok:
        # Check if b = y ^ Q(x) can be a SINGLE rank-1 product in (x, a) (i.e. b = (L1 ^ c*a) & (R1 ^ d*a) on {L_b == 1})!
        # Even simpler: check if y on {L_b == 1} has a rank-1 quadratic a = L0 & R0 such that y is deg<=2 in (x, a) on {L_b == 1}!!
        # Wait: if b = L1(x, a) & R1(x, a), then b IS degree <= 2 in (x, a)!!
        # So y = Q(x) ^ b IS DEGREE <= 2 IN (x, a) ON {L_b == 1}!!
        # CHECK ALL 1953 DISTINCT RANK-1 a = L0 & R0 ON {L_b == 1}!!
        o_idx = np.flatnonzero(aff[mk] == 1)
        Xo = X[o_idx]; yo = y[o_idx]
        base_o = (
            [pack(np.ones(no, dtype=np.int64))]
            + [pack(Xo[:, j]) for j in range(n)]
            + [pack(Xo[:, i] & Xo[:, j]) for i, j in pairs]
        )
        yo_pk = pack(yo)
        hits_a = []
        for l0 in range(1, 64):
            vl0 = aff[l0 << 1][o_idx]
            for r0 in range(l0 + 1, 64):
                va = vl0 & aff[r0 << 1][o_idx]
                cols_a = base_o + [pack(va)] + [pack(va & Xo[:, j]) for j in range(n)]
                if gf2_solve(cols_a, yo_pk) is not None:
                    hits_a.append((l0 << 1, r0 << 1))
        print(f"    L_b={mk:3d} (nz={nz}, no={no}): deg<=2 in (x, a) on {{L_b==1}} hits = {len(hits_a)} / 1953!")
        if hits_a:
            # Now check if ANY of those hits_a actually gives b = L1(x, a) & R1(x, a) with global Q(x) of rank <= 1 (4.5 T!!)!!
            # Wait: on ALL 47 rows, y = Q(x) ^ (L_b & b), where Q(x) has rank <= 1 (or even rank <= 2 if first+last both use Q -> no, 4.5 T allows ONLY 2 output products: first(b) and last(x)!)
            # Check what rank Q(x) has on {L_b == 0}!
            z_idx = np.flatnonzero(aff[mk] == 0)
            Xz = X[z_idx]; yz = y[z_idx]
            from s2e_q18_65T_verify import min_quad_rank_with_terms
            rk_z, lin_z, prods_z = min_quad_rank_with_terms(Xz, yz)
            print(f"      min_quad_rank on {{L_b==0}} = {rk_z} (need <= 1 for 4.5 T!!)")
            if rk_z <= 1:
                # Check if for ANY a in hits_a, we can pick Q(x) matching y on {L_b==0} with rank<=1 AND b = (y ^ Q(x)) on {L_b==1} is a SINGLE product (L1^a)&(R1^d*a)!!
                print(f"      >>> PROMISING CANDIDATE L_b={mk}, rk_z={rk_z}, {len(hits_a)} a-candidates!! Testing exact b...")
                # Construct Q(x) from (lin_z, prods_z) on ALL 47 rows
                Q_all = np.zeros(m, dtype=np.int64)
                for j in lin_z:
                    if j < 0: Q_all ^= 1
                    else: Q_all ^= X[:, j]
                for A_p, B_p in prods_z:
                    va_p = np.bitwise_xor.reduce([X[:, j] for j in A_p], axis=0)
                    vb_p = np.bitwise_xor.reduce([X[:, j] for j in B_p], axis=0)
                    Q_all ^= (va_p & vb_p)
                assert np.array_equal(Q_all[z_idx], yz)
                b_tgt = (y ^ Q_all)[o_idx]
                # Test if b_tgt on o_idx is rank-1 quadratic in (Xo, a) with NO extra linear term (or with linear term absorbed into L_b & linear -> which is deg 2 in x!!)!
                # WAIT A SECOND!! If b_tgt = L_extra(x) ^ (L1(x, a) & R1(x, a)), then L_b & L_extra(x) is JUST ONE MORE QUADRATIC TERM IN x (absorbed into first(x, b) = L_b & (L_extra ^ b)!!)!
                # SO b_tgt ONLY NEEDS TO HAVE QUAD RANK == 1 IN (Xo, a) ON o_idx!!
                for l0, r0 in hits_a[:40]:
                    va = aff[l0][o_idx] & aff[r0][o_idx]
                    rk_b, lin_b, prods_b = min_quad_rank_with_terms(np.column_stack([Xo, va]), b_tgt, max_null=8)
                    if rk_b is not None and rk_b <= 1:
                        print(f"      >>> JACKPOT 4.5-T {fn_name} FOUND!! L_b={mk}, a=({l0},{r0}), Q_prods={prods_z}, b_prods={prods_b}, b_lin={lin_b}!!")
                        break

def main():
    bits = load_care()
    check_exact_45T_backwards(bits, "w23")
    check_exact_45T_backwards(bits, "q19")

if __name__ == "__main__":
    main()
