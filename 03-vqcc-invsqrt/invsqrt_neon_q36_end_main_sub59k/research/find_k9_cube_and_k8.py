"""Find exact 3-mask cubes L9a & L9b & L9c == [k==9] on post (30b) & pre (25b), and dump k==8 cols!"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\src_v2")
import numpy as np
from scale import _pack
from rare import cols
from exception import adjust_pre_div2
from folded import correction
from numeric import main

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
h_cor = correction()
u = 2 * P + h_cor[(P >> 7) + 2048]
y, r = main(q_in, u)
v = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
post = cols(y, 25) + cols(v, 3) + cols(r, 2)

def find_cube_k9(name, bits, k_vec):
    ones = np.flatnonzero(k_vec == 9)
    zeros = np.flatnonzero(k_vec != 9)
    n = len(bits)
    one1 = (1 << len(ones)) - 1
    pks1 = [one1] + [_pack(b[ones]) for b in bits]
    # Find basis of linear masks == 0 on ones, plus particular == 1 on ones (const 1!)
    basis = {}
    nulls = []
    for j, w in enumerate(pks1):
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m)
                break
            a, b = basis[p]
            w ^= a; m ^= b
        else:
            nulls.append(m)
    # Masks == 1 on all k==9 are 1 ^ span(nulls)
    one0 = (1 << len(zeros)) - 1
    pks0 = [one0] + [_pack(b[zeros]) for b in bits]
    def eval0(m):
        acc = 0
        for j in range(n + 1):
            if (m >> j) & 1:
                acc ^= pks0[j]
        return acc
    null_v0 = [eval0(nm) for nm in nulls]
    # Sample/enumerate masks with small surviving zeros on zeros (243 bits)
    d = len(nulls)
    rng = np.random.default_rng(42)
    cands = []
    if d <= 15:
        cur_m, cur_v = 1, one0
        for g in range(1 << d):
            cands.append((cur_v.bit_count(), cur_m, cur_v))
            if g + 1 < (1 << d):
                bit = ((g + 1) & -(g + 1)).bit_length() - 1
                cur_m ^= nulls[bit]
                cur_v ^= null_v0[bit]
    else:
        # Enumerate 65536 masks + keep low-weight ones
        cur_m, cur_v = 1, one0
        for g in range(1 << 16):
            bc = cur_v.bit_count()
            if bc <= 115:
                cands.append((bc, cur_m, cur_v))
            if g + 1 < (1 << 16):
                bit = ((g + 1) & -(g + 1)).bit_length() - 1
                cur_m ^= nulls[bit]
                cur_v ^= null_v0[bit]
    cands.sort(key=lambda t: t[0])
    print(f"{name}: dim={d}, best single={cands[0][0]}/{len(zeros)}, pool={len(cands)}")
    # Check pairs (a, b) where (va & vb) can be killed completely by a 3rd mask c in 1 ^ span(nulls)!
    # A 3rd mask c == 1 on ones and == 0 on S = (va & vb) exists iff solve on (ones + S) succeeds!
    # Equivalently, in basis of nulls: linear system over GF(2) of size |S| x d has solution!
    # Check when |S| <= d + 2!
    top = cands[:600]
    found = None
    best_pair = 999
    for i in range(len(top)):
        mi, vi = top[i][1], top[i][2]
        for j in range(i + 1, len(top)):
            vab = vi & top[j][2]
            bc = vab.bit_count()
            if bc < best_pair:
                best_pair = bc
            if bc <= d + 3:
                # Check if there exists c in 1 ^ span(nulls) that is 0 on all bits of vab!
                # i.e. sum_{k} x_k * (null_v0[k] & vab) == vab!
                # Solve over GF(2) on the bc bit positions!
                bmap = {}
                for k, nv in enumerate(null_v0):
                    w = nv & vab
                    m = 1 << k
                    while w:
                        p = w.bit_length() - 1
                        if p not in bmap:
                            bmap[p] = (w, m)
                            break
                        aa, bb = bmap[p]
                        w ^= aa; m ^= bb
                z = vab
                sol = 0
                ok = True
                while z:
                    p = z.bit_length() - 1
                    if p not in bmap:
                        ok = False; break
                    aa, bb = bmap[p]
                    z ^= aa; sol ^= bb
                if ok:
                    mc = 1
                    for k in range(d):
                        if (sol >> k) & 1:
                            mc ^= nulls[k]
                    assert (vi & top[j][2] & eval0(mc)) == 0
                    found = (mi, top[j][1], mc, bc)
                    break
        if found:
            break
    if found:
        print(f"  >>> JACKPOT {name} EXACT 3-MASK CUBE [k==9]: L9=({found[0]}, {found[1]}, {found[2]}) (pair survived {found[3]} zeros -> 3rd killed ALL!)")
    else:
        print(f"  {name}: no 3-mask cube in top 600 (best pair={best_pair} zeros)")

find_cube_k9("post (30b)", post, k_route)
find_cube_k9("pre  (25b)", pre, k_orig)

# Dump k==8 datasets for /tmp/search_q1_deep!
base = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\research"
def dump_cols(path, bits, target):
    m = len(target)
    with open(path, "w") as f:
        f.write("1" * m + "\n")
        for j in range(30):
            if j < len(bits):
                f.write("".join("1" if int(bits[j][i]) else "0" for i in range(m)) + "\n")
            else:
                f.write("0" * m + "\n")
        f.write("".join("1" if int(target[i]) else "0" for i in range(m)) + "\n")

dump_cols(base + r"\post_k8_255.cols", post, (k_orig == 8).astype(np.int64))
dump_cols(base + r"\pre_k8_255.cols", pre, (k_orig == 8).astype(np.int64))
print("Dumped post_k8_255.cols and pre_k8_255.cols")
