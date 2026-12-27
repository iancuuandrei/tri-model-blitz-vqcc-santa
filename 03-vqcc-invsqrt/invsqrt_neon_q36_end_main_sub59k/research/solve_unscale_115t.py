# SPDX-License-Identifier: Apache-2.0
"""1) Find [k==9] = w2_0 & w2_1 & v0 (3.00 T) via multi-start Gray code over 19-dim nullspace.
2) Find [k==8] = Q1(1) & Q2(2) (5.50 T) via exact Gray code over 11-dim nullspace -> unscale = 11.50 T (-1.50 T!).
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

# ---- PART 1: [k == 9] = w2_0 & w2_1 & v0 ----
ones9 = [int(i) for i in np.flatnonzero(k_orig == 9)]
ones9_m = sum(1 << i for i in ones9)
zeros9_m = one255 ^ ones9_m
C9 = [sum((1 << ri) for ri, idx in enumerate(ones9) if (cf >> idx) & 1) for cf in C]
# Find particular solution L_p == 1 on ones9 and 19 nullspace basis vectors L_n == 0 on ones9
piv9 = {}; nulls9 = []
for j in range(31):
    w = C9[j]; m = 1 << j
    while w:
        p = w.bit_length() - 1
        if p not in piv9:
            piv9[p] = (w, m)
            break
        w ^= piv9[p][0]; m ^= piv9[p][1]
    else:
        nulls9.append(m)
z = (1 << len(ones9)) - 1; sol9 = 0
while z:
    p = z.bit_length() - 1
    z ^= piv9[p][0]; sol9 ^= piv9[p][1]
print(f"[k==9] nullspace dim = {len(nulls9)}", flush=True)
base9_z = eval_lin(sol9) & zeros9_m
nv9_z = [(eval_lin(nm) & zeros9_m, nm) for nm in nulls9]

# Single Gray-code sweep to collect top 25 lowest-weight hyperplanes w2_0!
t0 = time.time()
cur_q = base9_z; cur_m = sol9
top_w0 = []
for g in range(1, 1 << len(nv9_z)):
    bit = (g & -g).bit_length() - 1
    cur_q ^= nv9_z[bit][0]; cur_m ^= nv9_z[bit][1]
    cnt = cur_q.bit_count()
    if cnt <= 96:
        top_w0.append((cnt, cur_q, cur_m))
top_w0.sort()
print(f"[k==9] found {len(top_w0)} hyperplanes <=96 in {time.time()-t0:.2f}s (min={top_w0[0][0]})", flush=True)

# Check pairs (w2_0, w2_1) to get s2 <= 18 (so affine v0 solves 12 + s2 <= 30 rows!)
k9_sol = None
for cnt0, q0, m0 in top_w0[:30]:
    # Sweep all w2_1 via Gray code masked by q0!
    cur_q = base9_z & q0; cur_m = sol9
    nv_sub = [(qv & q0, nm) for qv, nm in nv9_z]
    for g in range(1, 1 << len(nv_sub)):
        bit = (g & -g).bit_length() - 1
        cur_q ^= nv_sub[bit][0]; cur_m ^= nv_sub[bit][1]
        c2 = cur_q.bit_count()
        if c2 <= 21:
            # Check if affine v0 separates ones9 from cur_q!
            act_m = ones9_m | cur_q
            rows = [i for i in range(255) if (act_m >> i) & 1]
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
                assert (eval_lin(m0) & eval_lin(cur_m) & eval_lin(v0_m)) == ones9_m
                k9_sol = (m0, cur_m, v0_m, cnt0, c2)
                print(f">>> [k==9] 3-T SOLVED!! w2_0={m0} (s1={cnt0}), w2_1={cur_m} (s2={c2}), v0={v0_m} ({time.time()-t0:.2f}s)", flush=True)
                break
    if k9_sol:
        break

# ---- PART 2: [k == 8] = Q1(1) & Q2(2) via exact Gray code over 11-dim nullspace ----
ones8 = [int(i) for i in np.flatnonzero(k_orig == 8)]
ones8_m = sum(1 << i for i in ones8)
zeros8_m = one255 ^ ones8_m
C8 = [sum((1 << ri) for ri, idx in enumerate(ones8) if (cf >> idx) & 1) for cf in C]
t8 = (1 << len(ones8)) - 1
rng = random.Random(2026)

def eval_A8(A_m):
    A8 = 0; mm = A_m
    while mm:
        lsb = mm & -mm; A8 ^= C8[lsb.bit_length() - 1]; mm ^= lsb
    piv = {}; nulls = []
    for j in range(62):
        w = C8[j] if j < 31 else (A8 & C8[j - 31])
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in piv: piv[p] = (w, m); break
            w ^= piv[p][0]; m ^= piv[p][1]
        else:
            nulls.append(m)
    z = t8; sol = 0
    while z:
        p = z.bit_length() - 1
        if p not in piv: return None
        z ^= piv[p][0]; sol ^= piv[p][1]
    A_full = eval_lin(A_m)
    L0_b = sol & ((1 << 31) - 1); B_b = sol >> 31
    q_base = (eval_lin(L0_b) ^ (A_full & eval_lin(B_b))) & zeros8_m
    nvecs = []
    for nv in nulls:
        L0_n = nv & ((1 << 31) - 1); B_n = nv >> 31
        qn = (eval_lin(L0_n) ^ (A_full & eval_lin(B_n))) & zeros8_m
        if qn: nvecs.append((qn, nv))
    # Exact Gray code up to 13 dims!
    dim = min(len(nvecs), 13)
    best_s = q_base.bit_count(); best_sol = sol
    q_run = q_base; s_run = sol
    for g in range(1, 1 << dim):
        bit = (g & -g).bit_length() - 1
        q_run ^= nvecs[bit][0]; s_run ^= nvecs[bit][1]
        cnt = q_run.bit_count()
        if cnt < best_s:
            best_s = cnt; best_sol = s_run
    return best_s, best_sol

t1 = time.time()
best8 = (999, None, None)
restarts = 0
while time.time() - t1 < 12.0:
    restarts += 1
    A_m = rng.randrange(1, 1 << 31)
    r0 = eval_A8(A_m)
    if r0 is None: continue
    cur_s, cur_sol = r0
    if cur_s < best8[0]:
        best8 = (cur_s, A_m, cur_sol)
        print(f"  [k==8] t={time.time()-t1:.2f}s surv={cur_s} (total={51+cur_s})", flush=True)
    # 1-bit hill climb
    while time.time() - t1 < 12.0:
        imp = False
        bits = list(range(31)); rng.shuffle(bits)
        for b in bits:
            A2 = A_m ^ (1 << b)
            if not A2: continue
            r2 = eval_A8(A2)
            if r2 is not None and r2[0] < cur_s:
                cur_s, cur_sol = r2; A_m = A2; imp = True
                if cur_s < best8[0]:
                    best8 = (cur_s, A_m, cur_sol)
                    print(f"  [k==8] t={time.time()-t1:.2f}s surv={cur_s} (total={51+cur_s})", flush=True)
                if cur_s <= 40: break
        if not imp or cur_s <= 40: break
    if best8[0] <= 40: break

cur_s, A_m, cur_sol = best8
L0_m = cur_sol & ((1 << 31) - 1); B_m = cur_sol >> 31
q1_val = eval_lin(L0_m) ^ (eval_lin(A_m) & eval_lin(B_m))
assert (q1_val & ones8_m) == ones8_m
print(f"[k==8] DONE ({restarts} restarts, {time.time()-t1:.2f}s): surv={cur_s}, total={51+cur_s}, Q1=({L0_m},{A_m},{B_m})", flush=True)
# Test Q2(rank=2) and Q2(rank=3)
rows = [i for i in range(255) if (q1_val >> i) & 1]
C_sub = [sum((1 << ri) for ri, idx in enumerate(rows) if (cf >> idx) & 1) for cf in C]
t_sub = sum((1 << ri) for ri, idx in enumerate(rows) if (ones8_m >> idx) & 1)
base_piv = {}
for j in range(31):
    w = C_sub[j]; m = 1 << j
    while w:
        p = w.bit_length() - 1
        if p not in base_piv: base_piv[p] = (w, m); break
        w ^= base_piv[p][0]; m ^= base_piv[p][1]
for rk in (2, 3):
    found = None
    for tr in range(1000):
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
        z = t_sub; sol = 0; ok = True
        while z:
            p = z.bit_length() - 1
            if p not in piv: ok = False; break
            z ^= piv[p][0]; sol ^= piv[p][1]
        if ok:
            q2_l0 = sol & ((1 << 31) - 1)
            Vs = [(sol >> (31 * (ui + 1))) & ((1 << 31) - 1) for ui in range(rk)]
            found = (tr + 1, q2_l0, Us, Vs)
            break
    if found:
        print(f"  >>> [k==8] Q2(rank={rk}) SOLVED in {found[0]} trials!! L0={found[1]}, Us={found[2]}, Vs={found[3]}", flush=True)
        break
    else:
        print(f"  [k==8] Q2(rank={rk}): none in 1000 trials", flush=True)
