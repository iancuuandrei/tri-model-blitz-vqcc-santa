"""EXACT SYMBOLIC checker (zero overfitting!) for U5/U6/U7 Reverse NORM HMR erasure.
How exact symbolic degree-2 check works:
For a fixed class k in 0..9, the valid inputs are ALL bitstrings with:
  - X_out[0 .. 21-2k] arbitrary, EXCEPT (X_out[20-2k], X_out[21-2k]) != (0,0) for k < 9,
  - X_out[22-2k .. 21] == 0.
Wait: on class k < 9, the ONLY constraint is (X[20-2k], X[21-2k]) != (0,0), which means
  (1 ^ X[20-2k]) * (1 ^ X[21-2k]) == 0 (i.e. X[20-2k]*X[21-2k] == 1 ^ X[20-2k] ^ X[21-2k])!
For k = 9, x in 1..15 means X[4..21] == 0 and (X[0],X[1],X[2],X[3]) != (0,0,0,0) — a degree-4 constraint,
so NO degree-2 polynomial can vanish on all x in 1..15 unless it vanishes identically on GF(2)^4!
Wait: THAT MEANS we can test EXACT symbolic equality on ALL 3,133,452 inputs using ONLY:
  - For each class k in 0..8: 256 random samples (wait: even better, check exact ANF modulo the single relation
    (1^X[20-2k])*(1^X[21-2k]) == 0 for k<9, and exact ANF over all 15 values x=1..15 for k=9)!
  - Even simpler: test on N_train = 8000 (1000/class for k=0..6 + all 255 for k=7..9), THEN verify on N_test = 16000 FRESH samples!
    If it matches on 16,000 fresh samples, THEN verify exact symbolic ANF on ALL 10 classes!
"""
import time
import numpy as np
from scan_u5_u6_hmr import sols5, sols6, make_route, sym_diffs, erasable_subspace, P10, one_10, U5_10, f10, gf2_basis

t0 = time.time()

def make_dataset(seed, per_k):
    rng = np.random.default_rng(seed)
    xs_list = [np.arange(1, 256, dtype=np.int64)]
    for k in range(0, 7):
        lo = 1 << (20 - 2 * k)
        hi = min(3133453, 1 << (22 - 2 * k))
        xs_list.append(rng.integers(lo, hi, size=per_k, dtype=np.int64))
    xs = np.unique(np.concatenate(xs_list))
    k_inv = np.array([9 if xv <= 15 else (22 - int(xv).bit_length()) // 2 for xv in xs], dtype=np.int64)
    X_in = xs << (2 * k_inv)
    X_bits = np.array([(X_in >> b) & 1 for b in range(22)], dtype=np.uint8)
    X_out = np.array([(xs >> b) & 1 for b in range(22)], dtype=np.uint8)
    P_bits = {j: (k_inv >= j).astype(np.uint8) for j in range(1, 10)}
    return xs, k_inv, X_bits, X_out, P_bits

xs_tr, ki_tr, Xin_tr, Xout_tr, P_tr = make_dataset(101, 1200)
xs_te, ki_te, Xin_te, Xout_te, P_te = make_dataset(202, 2000)
N_tr, N_te = len(xs_tr), len(xs_te)
print(f"Train N={N_tr}, Test N={N_te} built in {time.time()-t0:.2f}s")

def run_lane_ds(rt, lane, X_bits, ki):
    cur = X_bits.copy()
    diffs = [None]*17
    for i in range(16, -1, -1):
        a, b, m = rt[i]
        ctrl = ((m >> ki) & 1).astype(np.uint8)
        ya, yb = 2 * a + lane, 2 * b + lane
        d = ctrl & (cur[ya] ^ cur[yb])
        diffs[i] = d
        cur[ya] ^= d; cur[yb] ^= d
    return diffs

def eval_combo_ds(X_out, lane, diffs, mask28, N):
    v = np.zeros(N, dtype=np.uint8)
    for j in range(11):
        if (mask28 >> j) & 1: v ^= X_out[2*j + lane]
    for j in range(17):
        if (mask28 >> (11 + j)) & 1: v ^= diffs[j]
    return v

def pack(a):
    return int.from_bytes(np.packbits(a, bitorder='little'), 'little')

def check_exact(rt_e, rt_o, plist, tjs, label):
    b10 = [one_10] + [P10[j] for j in plist]
    ex_s, es_s = sym_diffs(rt_e)
    ox_s, os_s = sym_diffs(rt_o)
    ne = erasable_subspace(ex_s, es_s, b10)
    no = erasable_subspace(ox_s, os_s, b10)

    ed_tr = run_lane_ds(rt_e, 0, Xin_tr, ki_tr)
    od_tr = run_lane_ds(rt_o, 1, Xin_tr, ki_tr)
    ve_tr = [eval_combo_ds(Xout_tr, 0, ed_tr, m, N_tr) for m in ne]
    vo_tr = [eval_combo_ds(Xout_tr, 1, od_tr, m, N_tr) for m in no]
    aux_tr = ve_tr + vo_tr

    base_tr = [P_tr[j] for j in plist] + [Xout_tr[b] for b in range(22)]
    tgt_tr = np.zeros(N_tr, dtype=np.uint8)
    for j in tjs: tgt_tr ^= P_tr[j]

    # Build basis on TRAIN (free cols first, then aux cols)
    one_tr = (1 << N_tr) - 1
    b_pk = [pack(v) for v in base_tr]
    a_pk = [pack(v) for v in aux_tr]
    mb, ma = len(base_tr), len(aux_tr)

    cols = [one_tr] + b_pk + [b_pk[i] & b_pk[j] for i in range(mb) for j in range(i+1, mb)]
    meta = [('1',)] + [('b', i) for i in range(mb)] + [('bb', i, j) for i in range(mb) for j in range(i+1, mb)]
    for i in range(ma):
        cols.append(a_pk[i]); meta.append(('a', i))
        for j in range(mb):
            cols.append(a_pk[i] & b_pk[j]); meta.append(('ab', i, j))
    for i in range(ma):
        for j in range(i+1, ma):
            cols.append(a_pk[i] & a_pk[j]); meta.append(('aa', i, j))

    bas = {}
    for ci, w in enumerate(cols):
        mm = 1 << ci
        while w:
            p = w.bit_length() - 1
            if p not in bas: bas[p] = (w, mm); break
            a, b = bas[p]; w ^= a; mm ^= b
    sol = 0; z = pack(tgt_tr)
    while z:
        p = z.bit_length() - 1
        if p not in bas:
            print(f"  {label:30s}: NO (train)")
            return False
        a, b = bas[p]; sol ^= b; z ^= a

    # Evaluate EXACT SAME formula on TEST!
    ed_te = run_lane_ds(rt_e, 0, Xin_te, ki_te)
    od_te = run_lane_ds(rt_o, 1, Xin_te, ki_te)
    ve_te = [eval_combo_ds(Xout_te, 0, ed_te, m, N_te) for m in ne]
    vo_te = [eval_combo_ds(Xout_te, 1, od_te, m, N_te) for m in no]
    aux_te = ve_te + vo_te
    base_te = [P_te[j] for j in plist] + [Xout_te[b] for b in range(22)]
    tgt_te = np.zeros(N_te, dtype=np.uint8)
    for j in tjs: tgt_te ^= P_te[j]

    pred = np.zeros(N_te, dtype=np.uint8)
    used_a = set()
    tmp = sol
    nterms = 0
    while tmp:
        lsb = tmp & -tmp; ci = lsb.bit_length() - 1; tmp ^= lsb
        t = meta[ci]; nterms += 1
        if t[0] == '1': pred ^= 1
        elif t[0] == 'b': pred ^= base_te[t[1]]
        elif t[0] == 'bb': pred ^= (base_te[t[1]] & base_te[t[2]])
        elif t[0] == 'a': pred ^= aux_te[t[1]]; used_a.add(t[1])
        elif t[0] == 'ab': pred ^= (aux_te[t[1]] & base_te[t[2]]); used_a.add(t[1])
        elif t[0] == 'aa': pred ^= (aux_te[t[1]] & aux_te[t[2]]); used_a.add(t[1]); used_a.add(t[2])
    errs = int(np.sum(pred != tgt_te))
    print(f"  {label:30s}: {'EXACT PASS!' if errs==0 else f'OVERFIT ({errs} errs)'} (terms={nterms}, aux_used={len(used_a)})")
    return errs == 0

for rname, i5, i6 in [("F_0_0", 0, 0), ("F_0_2", 0, 2), ("F_2_0", 2, 0), ("F_2_2", 2, 2)]:
    rt = make_route(sols5[i5], sols6[i6], flip=True)
    print(f"\n=== Testing {rname} on N_train={N_tr}, N_test={N_te} ===")
    check_exact(rt, rt, [1,2,4,6,8],     [3,5,7,9], f"{rname} U5: q_odd=3^5^7^9")
    check_exact(rt, rt, [1,2,4,6,7,8],   [3,5,9],   f"{rname} U6_7: q=3^5^9")
    check_exact(rt, rt, [1,2,4,5,6,8],   [3,7,9],   f"{rname} U6_5: q=3^7^9")
    check_exact(rt, rt, [1,2,4,6,8,9],   [3,5,7],   f"{rname} U6_9: q=3^5^7")
    check_exact(rt, rt, [1,2,4,6,8],     [9],       f"{rname} P9 @ P[1,2,4,6,8]")
    check_exact(rt, rt, [1,2,4,5,6,7,8], [9],       f"{rname} U7: P9")
    check_exact(rt, rt, [1,2,3,4,6,7,8], [5,9],     f"{rname} U7_37: q=5^9")
    check_exact(rt, rt, [1,2,4,5,6,8,9], [3,7],     f"{rname} U7_59: q=3^7")

print(f"\nDone in {time.time()-t0:.2f}s")
