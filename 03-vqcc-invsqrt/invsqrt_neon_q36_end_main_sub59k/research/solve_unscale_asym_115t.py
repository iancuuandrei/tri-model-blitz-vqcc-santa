# SPDX-License-Identifier: Apache-2.0
"""Solve 11.50 T unscale() (-1.50 T!) via asymmetric 1-product POST_FI:
  - POST_FI == 1 on k==8 (51), 0 on k==9 (12), 1 on <=68 of k==7 (192) -> Half 1 = Q_h1(rank=3) (3+1 T)
  - Half 0 (POST_FI == 0): 12 ones (k==9) vs ~124 zeros (k==7) -> w2_0 & v0 (1+1 = 2 T!)
  Total unscale(): 2 (and3) + 1 (POST_FI) + 1 (e1) + 2 (Half 0) + 4 (Half 1) + 0.5 (repay) + 1 (g=e&~F2) = 11.50 T!
"""
import numpy as np, random, time
from exception import adjust_pre_div2
from folded import correction
from numeric import main
from rare import cols

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
h_cor = correction()
u = 2 * P + h_cor[(P >> 7) + 2048]
y, r = main(q_in, u)
v = q_in - 128
post = cols(y, 25) + cols(v, 3) + cols(r, 2)
one255 = (1 << 255) - 1
C = [one255]
for col in post:
    m = 0
    for i, b in enumerate(col):
        if int(b):
            m |= 1 << i
    C.append(m)

def eval_lin(mask):
    res = 0; m = mask
    while m:
        lsb = m & -m
        res ^= C[lsb.bit_length() - 1]
        m ^= lsb
    return res

ones9 = [int(i) for i in np.flatnonzero(k_orig == 9)]
ones8 = [int(i) for i in np.flatnonzero(k_orig == 8)]
zeros7 = [int(i) for i in np.flatnonzero(k_orig == 7)]
ones9_m = sum(1 << i for i in ones9)
ones8_m = sum(1 << i for i in ones8)
zeros7_m = sum(1 << i for i in zeros7)

# Precompute 19-dim nullspace of k==9 (L == 1 on ones9)
C9 = [sum((1 << ri) for ri, idx in enumerate(ones9) if (cf >> idx) & 1) for cf in C]
piv9 = {}; nulls9 = []
for j in range(31):
    w = C9[j]; m = 1 << j
    while w:
        p = w.bit_length() - 1
        if p not in piv9: piv9[p] = (w, m); break
        w ^= piv9[p][0]; m ^= piv9[p][1]
    else:
        nulls9.append(m)
z = (1 << len(ones9)) - 1; sol9 = 0
while z:
    p = z.bit_length() - 1
    z ^= piv9[p][0]; sol9 ^= piv9[p][1]
base9_7 = eval_lin(sol9) & zeros7_m
nv9_7 = [(eval_lin(nm) & zeros7_m, nm) for nm in nulls9]

# Step 1: Collect good POST_FI candidates (1 on k==8, 0 on k==9, <=70 on k==7)!
# Constraint rows: ones8 (target 1) + ones9 (target 0) = 63 rows vs 62 unknowns (L0, B)!
# Wait: 63 eqs vs 62 unknowns -> 50% of random A's have exact solution!
rows63 = ones8 + ones9
C63 = [sum((1 << ri) for ri, idx in enumerate(rows63) if (cf >> idx) & 1) for cf in C]
t63 = (1 << len(ones8)) - 1  # 1 on ones8, 0 on ones9!

def check_half0_affine(z0_m):
    """Find w2_0 (1 on ones9) such that ones9 vs (w2_0 & z0_m) is affine-separable (v0)!"""
    # Gray code over 19-dim nullspace of ones9 masked to z0_m!
    cur_q = base9_7 & z0_m; cur_m = sol9
    nv_sub = [(qv & z0_m, nm) for qv, nm in nv9_7]
    min_c = cur_q.bit_count()
    best_m = cur_m; best_q = cur_q
    for g in range(1, 1 << len(nv_sub)):
        bit = (g & -g).bit_length() - 1
        cur_q ^= nv_sub[bit][0]; cur_m ^= nv_sub[bit][1]
        c = cur_q.bit_count()
        if c < min_c:
            min_c = c; best_m = cur_m; best_q = cur_q
        if c <= 18:
            # Check exact affine separability!
            act = ones9_m | cur_q
            rows = [i for i in range(255) if (act >> i) & 1]
            Cs = [sum((1 << ri) for ri, idx in enumerate(rows) if (cf >> idx) & 1) for cf in C]
            ts = sum((1 << ri) for ri, idx in enumerate(rows) if (ones9_m >> idx) & 1)
            piv = {}
            for j in range(31):
                w = Cs[j]; m = 1 << j
                while w:
                    p = w.bit_length() - 1
                    if p not in piv: piv[p] = (w, m); break
                    w ^= piv[p][0]; m ^= piv[p][1]
            zz = ts; v0_m = 0; ok = True
            while zz:
                p = zz.bit_length() - 1
                if p not in piv: ok = False; break
                zz ^= piv[p][0]; v0_m ^= piv[p][1]
            if ok:
                return (cur_m, v0_m, c)
    return (None, min_c, best_m)

def solve_q_h1(z1_m, rk, rng, trials=500):
    act = ones8_m | z1_m
    rows = [i for i in range(255) if (act >> i) & 1]
    C_sub = [sum((1 << ri) for ri, idx in enumerate(rows) if (cf >> idx) & 1) for cf in C]
    t_sub = sum((1 << ri) for ri, idx in enumerate(rows) if (ones8_m >> idx) & 1)
    base_piv = {}
    for j in range(31):
        w = C_sub[j]; m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in base_piv: base_piv[p] = (w, m); break
            w ^= base_piv[p][0]; m ^= base_piv[p][1]
    for tr in range(trials):
        Us = [rng.randrange(1, 1 << 31) for _ in range(rk)]
        piv = dict(base_piv); ci = 31
        for um in Us:
            uv = 0; mm = um
            while mm:
                lsb = mm & -mm; uv ^= C_sub[lsb.bit_length() - 1]; mm ^= lsb
            for j in range(31):
                w = uv & C_sub[j]
                if not w: ci += 1; continue
                m = 1 << ci
                while w:
                    p = w.bit_length() - 1
                    if p not in piv: piv[p] = (w, m); break
                    w ^= piv[p][0]; m ^= piv[p][1]
                ci += 1
        zz = t_sub; sol = 0; ok = True
        while zz:
            p = zz.bit_length() - 1
            if p not in piv: ok = False; break
            zz ^= piv[p][0]; sol ^= piv[p][1]
        if ok:
            l0 = sol & ((1 << 31) - 1)
            Vs = [(sol >> (31 * (ui + 1))) & ((1 << 31) - 1) for ui in range(rk)]
            return (tr + 1, l0, Us, Vs)
    return None

# Wait: we can ALSO flip POST_FI -> 1 ^ POST_FI if Half 0 has fewer zeros!
# Specifically: on k==7, we want z1 <= 71 (so Half 1 has <= 122 rows -> rank-3 Q_h1 solves in 1 trial!)
# AND z0 = 192 - z1 (~120) so Half 0 (12 ones vs ~120 zeros) has w2_0 with <=18 zeros!
# Wait: check what min_c Half 0 gets on ~120 zeros vs ~100 zeros!
rng = random.Random(2026)
t0 = time.time()
cands = []
for it in range(6000):
    A_m = rng.randrange(1, 1 << 31)
    A63 = 0; mm = A_m
    while mm:
        lsb = mm & -mm; A63 ^= C63[lsb.bit_length() - 1]; mm ^= lsb
    piv = {}
    for j in range(62):
        w = C63[j] if j < 31 else (A63 & C63[j - 31])
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in piv: piv[p] = (w, m); break
            w ^= piv[p][0]; m ^= piv[p][1]
    zz = t63; sol = 0; ok = True
    while zz:
        p = zz.bit_length() - 1
        if p not in piv: ok = False; break
        zz ^= piv[p][0]; sol ^= piv[p][1]
    if not ok: continue
    L0_m = sol & ((1 << 31) - 1); B_m = sol >> 31
    fi_val = eval_lin(L0_m) ^ (eval_lin(A_m) & eval_lin(B_m))
    assert (fi_val & ones8_m) == ones8_m and (fi_val & ones9_m) == 0
    z1_m = fi_val & zeros7_m
    c1 = z1_m.bit_count()
    if c1 <= 73:
        cands.append((c1, L0_m, A_m, B_m, z1_m))
cands.sort()
print(f"Found {len(cands)} POST_FI with c1<=73 in {time.time()-t0:.2f}s (min c1={cands[0][0] if cands else None})", flush=True)

for idx, (c1, L0_m, A_m, B_m, z1_m) in enumerate(cands[:15]):
    z0_m = zeros7_m ^ z1_m
    res0 = check_half0_affine(z0_m)
    if res0[0] is not None:
        w2_0, v0_m, c0 = res0
        print(f"  >>> HIT Half 0 = 2.0 T!! cand {idx}: c1={c1} (H1 rows={51+c1}), H0 surv={c0}", flush=True)
        res1 = solve_q_h1(z1_m, 3, rng, trials=500)
        if res1 is not None:
            tr, q_l0, Us, Vs = res1
            print(f"  >>> FULL 11.50 T UNSCALE SOLVED!! (-1.50 T!!)", flush=True)
            print(f"      POST_FI = ({L0_m}, {A_m}, {B_m})", flush=True)
            print(f"      H0 (2T) = (w2_0={w2_0}, v0={v0_m})", flush=True)
            print(f"      H1 (3T) = (L0={q_l0}, Us={Us}, Vs={Vs})", flush=True)
            break
    else:
        print(f"  cand {idx}: c1={c1} (z0={192-c1}), H0 best min_c={res0[1]}", flush=True)
