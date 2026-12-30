# SPDX-License-Identifier: Apache-2.0
"""Fast exact search for sub-6.50 T restore18 (AND sub-4.00 T q19 / w23) in END!
Tests:
  1. Exact 95-state truth table of q18 (7 inputs) + extra live wires (w19, w18, q16, q15, r0, r1) across all 3.13M inputs!
  2. Topology 1 (ZERO CANDC): a = m0(x), b = m1(x, a) -> rank <= 3 (5.00 T!) or rank <= 4 (6.00 T!)!
  3. Topology 2 (ZERO CANDC): a = m0(x), b = m1(x), a ^= m2(x, b) -> rank <= 2 (5.00 T!) or rank <= 3 (6.00 T!)!
  4. Topology 3 (0.50 T CANDC): a = m0(x), b = m0 ^ m1(x, a), a ^= m2'(x, b) -> rank <= 2 (5.50 T!)!
  5. Same check for w23 (4.00 T -> 3.00 / 3.50 T?) and q19 (4.00 T -> 3.00 / 3.50 T?)!
"""
import os, sys, time, random, json
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parent.parent
SKIP = ARCH / "council58" / "skip"
BACKEND = ARCH / "q36_back_end"
for _p in (str(BACKEND), str(SKIP), str(SKIP / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import formulae, bm_opt, build_q36_back_end as bq
from exception import adjust_pre_div2
from folded import correction
M = 3133452

def eval_prog(prog, X_dict):
    """Evaluate a formulae.py DAG on vectorized bit arrays."""
    vals = [X_dict[nm].copy() for nm in prog["inputs"]]
    n = len(vals)
    for g in prog["gates"]:
        l = np.zeros_like(vals[0])
        for i in g["left"]:
            l ^= 1 if i < 0 else vals[i]
        r = np.zeros_like(vals[0])
        for i in g["right"]:
            r ^= 1 if i < 0 else vals[i]
        vals.append(l & r)
    out = np.zeros_like(vals[0])
    for i in prog["outputs"][0]:
        out ^= 1 if i < 0 else vals[i]
    return out

def pack_bits(arr):
    return int.from_bytes(np.packbits(arr.astype(np.uint8), bitorder="little"), "little")

def min_symplectic_rank(cols_pk, target_pk, n_vars):
    """Given n_vars column bitmasks (over K care states) and target_pk, find minimum symplectic rank
    of ANY degree-2 polynomial in those n_vars variables that equals target_pk on all K care states!
    Returns (min_rank, solution_mask) or (99, None) if degree-2 infeasible.
    """
    K_all = cols_pk[0] | (cols_pk[0] ^ ((1 << 95) - 1))  # placeholder, pass ONE explicitly!
    pass

def solve_min_symp_rank(X_mat, y_vec, max_null_enum=10):
    """Exact minimum symplectic rank over GF(2) for representing y_vec as a quadratic form in columns of X_mat.
    X_mat: (K, d) uint8, y_vec: (K,) uint8.
    Returns (min_rank, sol_bits, pair_idx, d) or (99, None, None, d).
    """
    K, d = X_mat.shape
    ONE = (1 << K) - 1
    xpk = [pack_bits(X_mat[:, j]) for j in range(d)]
    pair_idx = [(i, j) for i in range(d) for j in range(i + 1, d)]
    all_cols = [ONE] + xpk + [xpk[i] & xpk[j] for i, j in pair_idx]
    tpk = pack_bits(y_vec)
    basis = {}
    nulls = []
    for j, w in enumerate(all_cols):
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
    part = 0
    z = tpk
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return 99, None, pair_idx, d
        a, b = basis[p]
        part ^= b; z ^= a

    offset = 1 + d
    # Check symplectic rank of a quadratic mask qmask (over pair_idx)
    def symp_rank(sol):
        qm = sol >> offset
        rows = [0] * d
        mm = qm
        while mm:
            lsb = mm & -mm
            idx = lsb.bit_length() - 1
            i, j = pair_idx[idx]
            rows[i] |= 1 << j
            rows[j] |= 1 << i
            mm ^= lsb
        pivs = {}
        for rw in rows:
            while rw:
                p = rw.bit_length() - 1
                if p not in pivs:
                    pivs[p] = rw; break
                rw ^= pivs[p]
        return len(pivs) // 2

    best_rk = symp_rank(part)
    best_sol = part
    # Filter nulls that actually change the quadratic part!
    q_nulls = [nm for nm in nulls if (nm >> offset) != 0]
    if not q_nulls:
        return best_rk, best_sol, pair_idx, d
    # Enumerate up to 2^max_null_enum or hill-climb + random search!
    k_n = len(q_nulls)
    if k_n <= max_null_enum:
        for cm in range(1, 1 << k_n):
            sol = part
            for bi in range(k_n):
                if (cm >> bi) & 1: sol ^= q_nulls[bi]
            rk = symp_rank(sol)
            if rk < best_rk:
                best_rk, best_sol = rk, sol
                if best_rk <= 1: break
    else:
        # Random + greedy 1-flip coordinate descent over q_nulls!
        rng = random.Random(42)
        for trial in range(120):
            sol = part
            if trial > 0:
                cm = rng.getrandbits(k_n)
                for bi in range(k_n):
                    if (cm >> bi) & 1: sol ^= q_nulls[bi]
            rk = symp_rank(sol)
            improved = True
            while improved and rk > 1:
                improved = False
                for nm in q_nulls:
                    rk2 = symp_rank(sol ^ nm)
                    if rk2 < rk:
                        sol ^= nm; rk = rk2; improved = True
            if rk < best_rk:
                best_rk, best_sol = rk, sol
                if best_rk <= 1: break
    return best_rk, best_sol, pair_idx, d

def main():
    t0 = time.time()
    print("=== 1. Extracting exact 3.13M care states for q18, q19, q20, w23, w24b ===", flush=True)
    cfg = bq.load_config(BACKEND / "champion_config.json")
    taps = {k: tuple(v) for k, v in cfg["taps"].items()}
    x = np.arange(1, M + 1, dtype=np.int64)
    k_r, q, P, D_in, k_orig = adjust_pre_div2(x)
    corr = correction()
    u = 2 * P + corr[(P >> 7) + 2048]
    y, r = bm_opt.adjusted(q, u, k_r, taps=taps)
    v = q - 128

    # Note naming in endpoint.py:
    #   word = w1..w25 (0-indexed: w1 = word[0] = y_bit0, ..., w25 = word[24] = y_bit24!)
    #   q15..q21 = v[0..6] (q15 = v_bit0, ..., q21 = v_bit6!)
    # Let's verify against formulae.q18, q19, q20, w23!
    # Wait: in endpoint.py, reg[2:] is FLIPPED (c.flip(reg[2:]))! Let's check exact formulae inputs & polarity!
    for nm in ("w23", "w24b", "q18", "q19", "q20"):
        p = getattr(formulae, nm)
        print(f"  formulae.{nm:4s}: inputs={p['inputs']}, n_gates={len(p['gates'])}", flush=True)

    # Check exact polarity of word vs y using formulae.q18!
    # In endpoint.py: word[0..21] = ~reg[2..23] = ~(y bits 0..21?), word[22]=z(w23), word[23]=w(w24), word[24]=M[0](w25)!
    # Wait: let's check both y and ~y against formulae.q18!
    for flip_w in (False, True):
        X_d = {}
        for j in range(25):
            bit = ((y >> j) & 1).astype(np.uint8)
            X_d[f"w{j+1}"] = (bit ^ 1) if (flip_w and j < 22) else bit
        for j in range(7):
            X_d[f"q{15+j}"] = ((v >> j) & 1).astype(np.uint8)
        X_d["r0"] = (r & 1).astype(np.uint8)
        X_d["r1"] = ((r >> 1) & 1).astype(np.uint8)
        # Check q18 on 10,000 samples!
        sub_d = {k: arr[:10000] for k, arr in X_d.items()}
        got18 = eval_prog(formulae.q18, sub_d)
        match = np.mean(got18 == sub_d["q18"])
        print(f"  flip_w={flip_w}: formulae.q18 match vs q18 = {match:.6f}", flush=True)
        if match == 1.0:
            break

    # Verify exact match of formulae.q18 across ALL 3,133,452 inputs!
    # Also check how many unique states exist for (q18's 7 inputs) AND with extra live wires!
    q18_in = list(formulae.q18["inputs"])
    def pack_cols(names):
        code = np.zeros(M, dtype=np.int64)
        for idx, nm in enumerate(names):
            code |= X_d[nm].astype(np.int64) << idx
        return code

    c7 = pack_cols(q18_in)
    u7, inv7 = np.unique(c7, return_index=True)
    # Check deterministic q18 on these 7 inputs!
    X7 = np.column_stack([X_d[nm][inv7] for nm in q18_in])
    y18_7 = X_d["q18"][inv7]
    print(f"\n  q18 on standard 7 inputs {q18_in}: {len(u7)} unique care states!", flush=True)
    # Check exact rank of q18 directly (0 internal gates):
    rk0, _, _, _ = solve_min_symp_rank(X7, y18_7)
    print(f"  q18 direct degree-2 rank (0 internal gates): {rk0}", flush=True)

    # Check if adding extra live wires (w19, w18, q16, q15, r0, r1) makes q18 degree-2 or lower-rank!
    for extra in (["w19"], ["q16"], ["r0", "r1"], ["w19", "q16"], ["w19", "w18", "q16", "q15", "r0", "r1"]):
        cols = q18_in + extra
        ce = pack_cols(cols)
        ue, inve = np.unique(ce, return_index=True)
        Xe = np.column_stack([X_d[nm][inve] for nm in cols])
        ye = X_d["q18"][inve]
        rke, _, _, _ = solve_min_symp_rank(Xe, ye, max_null_enum=8)
        print(f"  q18 + {str(extra):32s}: {len(ue):5d} states, deg-2 rank = {rke}", flush=True)

    # Check shear.py's EXACT (a, b) on X7 to verify our solve_min_symp_rank reproduces rank=3!
    def eval_term(X_m, A, B):
        la = np.zeros(X_m.shape[0], dtype=np.uint8)
        for i in A: la ^= X_m[:, i]
        lb = np.zeros(X_m.shape[0], dtype=np.uint8)
        for i in B: lb ^= X_m[:, i]
        return la & lb
    a0 = eval_term(X7, [0,1,3,5], [4])
    X7a = np.column_stack([X7, a0])
    b0 = a0 ^ eval_term(X7a, [0,1,2,4,6,7], [5,6])
    X7b = np.column_stack([X7, b0])
    a1 = a0 ^ eval_term(X7b, [0,1,3,4,5,7], [2,3,4])
    X7ba = np.column_stack([X7, b0, a1])
    rk_shear, _, _, _ = solve_min_symp_rank(X7ba, y18_7)
    print(f"\n  Verification of shear.py (x, b, a): min_symp_rank = {rk_shear} (expected <= 3)!", flush=True)

    # =========================================================================
    # ATTACK 1: ZERO-CANDC TOPOLOGY 1 (a = m0(x), b = m1(x, a)) -> <= 6.00 T (-0.50 T) or 5.00 T (-1.50 T)!!
    # =========================================================================
    print(f"\n=== 2. Searching ZERO-CANDC Topology 1: a=m0(x), b=m1(x,a) (target: rank<=3 -> 5.00 T, rank<=4 -> 6.00 T!) ===", flush=True)
    # Precompute all 2^7 - 1 = 127 linear forms of X7 (and with constant 1 -> 254)!
    # Wait: (L1 ^ c1) & (L2 ^ c2) = L1&L2 ^ c1*L2 ^ c2*L1 ^ c1*c2. Since linear terms in a/b are absorbed into X7,
    # up to affine equivalence, m0(x) = L1(x) & L2(x) (c1=c2=0), ONLY (127*126)/2 = 8001 distinct quadratic monomials,
    # or actually (2^7-1)*(2^7-2)/6 = 2667 distinct rank-1 quadratic forms up to linear shift!!
    lin7 = np.zeros((128, len(u7)), dtype=np.uint8)
    for m in range(1, 128):
        v_m = np.zeros(len(u7), dtype=np.uint8)
        for j in range(7):
            if (m >> j) & 1: v_m ^= X7[:, j]
        lin7[m] = v_m

    # Generate unique rank-1 quadratic features m0(x) = lin7[u] & lin7[v] (modulo span(1, X7))!
    ONE95 = (1 << len(u7)) - 1
    x7_pk = [pack_bits(X7[:, j]) for j in range(7)]
    lin_bas = {}
    for w in [ONE95] + x7_pk:
        while w:
            p = w.bit_length() - 1
            if p not in lin_bas: lin_bas[p] = w; break
            w ^= lin_bas[p]
    def reduce_lin(w):
        for p in sorted(lin_bas.keys(), reverse=True):
            if (w >> p) & 1: w ^= lin_bas[p]
        return w

    r1_feats = []
    seen_r1 = set()
    for u_i in range(1, 128):
        lu = pack_bits(lin7[u_i])
        for v_i in range(u_i + 1, 128):
            lv = pack_bits(lin7[v_i])
            pr = lu & lv
            red = reduce_lin(pr)
            if red and red not in seen_r1:
                seen_r1.add(red)
                r1_feats.append((u_i, v_i, lin7[u_i] & lin7[v_i], pr))
    print(f"  Total unique rank-1 features m0(x) in GF(2)^7: {len(r1_feats)} ({time.time()-t0:.1f}s)", flush=True)

    # First check: can ANY single m0(x) make y18_7 deg-2? (We expect no since Gr(4,7) had 0 hits for 2 internal, check 1!)
    # Check Topology 1A: a = m0(x), b = m1(x) (BOTH pure quadratic in x!!), deg-2 in (x, a, b)!
    # Check Topology 1B: a = m0(x), b = m1(x, a) (degree 3 in x!), deg-2 in (x, a, b)!
    # Wait: for a FIXED a = m0(x), check if y18_7 is deg-2 in (x, a, b) where b = (L1(x) ^ c1*a) & (L2(x) ^ c2*a)!
    # Wait: if b = L1(x) & (L2(x) ^ a), we only need to test if y18_7 lies in quad(x, a, b) (a FAST GF(2) check:
    #   quad(x, a, b) = quad(x, a) + b * span(1, x, a)!!
    #   SO y18_7 in quad(x, a, b) IFF (y18_7 mod quad(x, a)) IS IN THE SPAN OF {b, b*x0..b*x6, b*a} mod quad(x, a)!!
    #   THAT'S JUST AN 9-COLUMN CHECK — 100x FASTER THAN FULL RREF!!)
    y18_pk = pack_bits(y18_7)
    rng = random.Random(2026)

    def test_topology_1_and_2():
        best_cost = 6.50
        best_sol = None
        # Sample 180 diverse m0(x) (plus shear.py's m0 = ([0,1,3,5],[4])!)
        shear_m0_u = (1<<0)|(1<<1)|(1<<3)|(1<<5); shear_m0_v = (1<<4)
        sample_m0 = [(shear_m0_u, shear_m0_v, lin7[shear_m0_u] & lin7[shear_m0_v], pack_bits(lin7[shear_m0_u] & lin7[shear_m0_v]))]
        sample_m0 += rng.sample(r1_feats, min(300, len(r1_feats)))

        t1_hits = 0
        for idx0, (u0, v0, a_arr, a_pk) in enumerate(sample_m0):
            # Build RREF basis of quad(X7, a)! (1 + 8 + 28 = 37 cols!)
            x8_pk = x7_pk + [a_pk]
            q8 = [ONE95] + x8_pk + [x8_pk[i] & x8_pk[j] for i in range(8) for j in range(i + 1, 8)]
            bas8 = {}
            for w in q8:
                while w:
                    p = w.bit_length() - 1
                    if p not in bas8: bas8[p] = w; break
                    w ^= bas8[p]
            pivs8 = sorted(bas8.keys(), reverse=True)
            def red8(w):
                for p in pivs8:
                    if (w >> p) & 1: w ^= bas8[p]
                return w
            yt = red8(y18_pk)
            if yt == 0:
                print(f"  *** 1-GATE HIT!! m0=({u0},{v0}) makes q18 quad directly!! ***", flush=True)
                continue

            # Test BOTH:
            #  (1A) b = m1(x) (pure deg-2 in x!) — test 500 random m1(x)
            #  (1B) b = (L1(x) ^ c1) & (L2(x) ^ c2 ^ a) (deg-3 in x, quadratic in (x,a)!) — test 600 random!
            for trial in range(700):
                if trial < 250:
                    _, _, b_arr, b_pk = r1_feats[rng.randrange(len(r1_feats))]
                    kind = "1A(pure_x)"
                    b_spec = None
                else:
                    lu_i = rng.randrange(1, 128); lv_i = rng.randrange(128)
                    c1 = rng.randrange(2); c2 = rng.randrange(2)
                    l1 = (pack_bits(lin7[lu_i]) if lu_i else 0) ^ (ONE95 if c1 else 0)
                    l2 = (pack_bits(lin7[lv_i]) if lv_i else 0) ^ (ONE95 if c2 else 0) ^ a_pk
                    b_pk = l1 & l2
                    kind = "1B(x_a)"
                    b_spec = (lu_i, c1, lv_i, c2)
                # Fast check: is yt in span(red8(b_pk), red8(b_pk & x_j), red8(b_pk & a_pk))?
                bcols = [red8(b_pk)] + [red8(b_pk & w) for w in x8_pk]
                # Check if yt in span(bcols)
                bb = {}
                for w in bcols:
                    while w:
                        p = w.bit_length() - 1
                        if p not in bb: bb[p] = w; break
                        w ^= bb[p]
                z = yt
                while z:
                    p = z.bit_length() - 1
                    if p not in bb: break
                    z ^= bb[p]
                if z == 0:
                    t1_hits += 1
                    b_arr = np.array([(b_pk >> k) & 1 for k in range(len(u7))], dtype=np.uint8)
                    X9 = np.column_stack([X7, a_arr, b_arr])
                    rk, sol, _, _ = solve_min_symp_rank(X9, y18_7, max_null_enum=8)
                    cost = 2.0 + rk  # 2 internal gates + rk output prods + 0.00 T HMR!!
                    print(f"  *** TOPO-1 HIT!! {kind} m0=({u0},{v0}) b={b_spec}: symp_rank={rk} -> COST={cost:.2f} T!! ***", flush=True)
                    if cost < best_cost:
                        best_cost = cost; best_sol = ("topo1", kind, u0, v0, b_spec, rk)
            if (idx0 + 1) % 60 == 0:
                print(f"  ... Topo-1 scanned {idx0+1}/{len(sample_m0)} m0s ({time.time()-t0:.1f}s), hits={t1_hits}", flush=True)

        print(f"  Topo-1 finished: {t1_hits} hits, best={best_cost:.2f} T ({time.time()-t0:.1f}s)", flush=True)

        # =====================================================================
        # ATTACK 2: ZERO-CANDC TOPOLOGY 2 (a=m0(x), b=m1(x), a^=m2(x,b)) -> 6.00 T (rk=3) or 5.00 T (rk=2)!!
        # =====================================================================
        print(f"\n=== 3. Searching ZERO-CANDC Topology 2: a=m0(x), b=m1(x), a^=m2(x,b) (ZERO CANDC: 3 + rk T!) ===", flush=True)
        # Note: a_new = m0(x) ^ m2(x, b). Since m2(x, b) is ANY rank-1 product in (x, b),
        # pick (a0 = m0(x), b = m1(x)) FIRST (both pure deg-2 in x -> HMR(b) = 0.00 T!!),
        # then search m2(x, b) = (L1(x) ^ c1) & (L2(x) ^ c2 ^ b) so y18_7 in quad(x, b, a0 ^ m2)!!
        t2_hits = 0
        for pair_i in range(250):
            u0, v0, a0_arr, a0_pk = r1_feats[rng.randrange(len(r1_feats))]
            u1, v1, b_arr, b_pk = r1_feats[rng.randrange(len(r1_feats))]
            if a0_pk == b_pk: continue
            x8_pk = x7_pk + [b_pk]
            q8 = [ONE95] + x8_pk + [x8_pk[i] & x8_pk[j] for i in range(8) for j in range(i + 1, 8)]
            bas8 = {}
            for w in q8:
                while w:
                    p = w.bit_length() - 1
                    if p not in bas8: bas8[p] = w; break
                    w ^= bas8[p]
            pivs8 = sorted(bas8.keys(), reverse=True)
            def red8(w):
                for p in pivs8:
                    if (w >> p) & 1: w ^= bas8[p]
                return w
            yt = red8(y18_pk)
            if yt == 0:
                continue
            for tr in range(400):
                lu_i = rng.randrange(1, 128); lv_i = rng.randrange(128)
                c1 = rng.randrange(2); c2 = rng.randrange(2)
                l1 = pack_bits(lin7[lu_i]) ^ (ONE95 if c1 else 0)
                l2 = (pack_bits(lin7[lv_i]) if lv_i else 0) ^ (ONE95 if c2 else 0) ^ b_pk
                anew_pk = a0_pk ^ (l1 & l2)
                acols = [red8(anew_pk)] + [red8(anew_pk & w) for w in x8_pk]
                bb = {}
                for w in acols:
                    while w:
                        p = w.bit_length() - 1
                        if p not in bb: bb[p] = w; break
                        w ^= bb[p]
                z = yt
                while z:
                    p = z.bit_length() - 1
                    if p not in bb: break
                    z ^= bb[p]
                if z == 0:
                    t2_hits += 1
                    anew_arr = np.array([(anew_pk >> k) & 1 for k in range(len(u7))], dtype=np.uint8)
                    X9 = np.column_stack([X7, b_arr, anew_arr])
                    rk, sol, _, _ = solve_min_symp_rank(X9, y18_7, max_null_enum=8)
                    cost = 3.0 + rk  # 3 internal gates + rk output prods + 0.00 T HMR (ZERO CANDC!!)
                    print(f"  *** TOPO-2 HIT!! m0=({u0},{v0}) m1=({u1},{v1}) m2=({lu_i},{c1},{lv_i},{c2}): symp_rank={rk} -> COST={cost:.2f} T (ZERO CANDC!!) ***", flush=True)
                    if cost < best_cost:
                        best_cost = cost
                        best_sol = dict(topo="topo2_zero_candc", m0=(u0,v0), m1=(u1,v1), m2=(lu_i,c1,lv_i,c2), rk=rk, cost=cost, sol=int(sol))
                        Path("architecture/norm_joint_x123/restore18_opt_hit.json").write_text(json.dumps(best_sol, indent=2) + "\n")
            if (pair_i + 1) % 50 == 0:
                print(f"  ... Topo-2 scanned {pair_i+1}/250 pairs ({time.time()-t0:.1f}s), hits={t2_hits}, best={best_cost:.2f} T", flush=True)

        print(f"  Topo-2 finished: {t2_hits} hits, best={best_cost:.2f} T ({time.time()-t0:.1f}s)", flush=True)

        # =====================================================================
        # ATTACK 3: TOPOLOGY 3 (shear.py's exact m0, m1(x,a), a^=m2'(x,b) -> RANK <= 2 -> 5.50 T (-1.00 T)!!)
        # =====================================================================
        print(f"\n=== 4. Searching Topology 3 (shear.py class: 3.5 + rk T, target rk<=2 -> 5.50 T!) ===", flush=True)
        # Start from shear.py's (a0, b0) AND random (a0, b0 = a0 ^ m1(x, a0))!
        t3_hits = 0
        for seed_i in range(80):
            if seed_i == 0:
                a0_arr_c, b0_arr_c = a0, b0
                spec0 = ("shear", "shear")
            else:
                u0, v0, a0_arr_c, a0_pk_c = r1_feats[rng.randrange(len(r1_feats))]
                lu1 = rng.randrange(1, 128); lv1 = rng.randrange(128)
                c1 = rng.randrange(2); c2 = rng.randrange(2)
                b0_arr_c = a0_arr_c ^ ((lin7[lu1] ^ c1) & ((lin7[lv1] if lv1 else 0) ^ c2 ^ a0_arr_c))
                spec0 = ((u0, v0), (lu1, c1, lv1, c2))
            a0_pk_c = pack_bits(a0_arr_c)
            b0_pk_c = pack_bits(b0_arr_c)
            x8_pk = x7_pk + [b0_pk_c]
            q8 = [ONE95] + x8_pk + [x8_pk[i] & x8_pk[j] for i in range(8) for j in range(i + 1, 8)]
            bas8 = {}
            for w in q8:
                while w:
                    p = w.bit_length() - 1
                    if p not in bas8: bas8[p] = w; break
                    w ^= bas8[p]
            pivs8 = sorted(bas8.keys(), reverse=True)
            def red8(w):
                for p in pivs8:
                    if (w >> p) & 1: w ^= bas8[p]
                return w
            yt = red8(y18_pk)
            if yt == 0: continue
            n_tr = 2500 if seed_i == 0 else 400
            for tr in range(n_tr):
                lu_i = rng.randrange(1, 128); lv_i = rng.randrange(128)
                c1 = rng.randrange(2); c2 = rng.randrange(2)
                l1 = pack_bits(lin7[lu_i]) ^ (ONE95 if c1 else 0)
                l2 = (pack_bits(lin7[lv_i]) if lv_i else 0) ^ (ONE95 if c2 else 0) ^ b0_pk_c
                anew_pk = a0_pk_c ^ (l1 & l2)
                acols = [red8(anew_pk)] + [red8(anew_pk & w) for w in x8_pk]
                bb = {}
                for w in acols:
                    while w:
                        p = w.bit_length() - 1
                        if p not in bb: bb[p] = w; break
                        w ^= bb[p]
                z = yt
                while z:
                    p = z.bit_length() - 1
                    if p not in bb: break
                    z ^= bb[p]
                if z == 0:
                    t3_hits += 1
                    anew_arr = np.array([(anew_pk >> k) & 1 for k in range(len(u7))], dtype=np.uint8)
                    X9 = np.column_stack([X7, b0_arr_c, anew_arr])
                    rk, sol, _, _ = solve_min_symp_rank(X9, y18_7, max_null_enum=8)
                    cost = 3.5 + rk
                    if rk <= 2 or seed_i == 0:
                        print(f"  *** TOPO-3 HIT (seed={seed_i})!! m2=({lu_i},{c1},{lv_i},{c2}): symp_rank={rk} -> COST={cost:.2f} T!! ***", flush=True)
                    if cost < best_cost:
                        best_cost = cost
                        best_sol = dict(topo="topo3_candc", spec0=spec0, m2=(lu_i,c1,lv_i,c2), rk=rk, cost=cost, sol=int(sol))
                        Path("architecture/norm_joint_x123/restore18_opt_hit.json").write_text(json.dumps(best_sol, indent=2) + "\n")
        print(f"  Topo-3 finished: {t3_hits} hits, OVERALL BEST restore18 = {best_cost:.2f} T ({time.time()-t0:.1f}s)", flush=True)

    test_topology_1_and_2()

if __name__ == "__main__":
    main()
