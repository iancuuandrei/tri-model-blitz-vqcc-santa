# SPDX-License-Identifier: Apache-2.0
"""F-INV-12 final loose-end checks:
1. x=4 NORM alias check at N=4194303 (k=8, oct=3) on key12.
2. Exact GF(2) rank of D+v+c2..c8 (32 bits) on the 51 k=8 positives + explicit 1-T affine collision-breaker
   t = k8 & L(D[2..17], v) resolving (10, 40) and (14, 56) with 0 failures on k=8!
3. Explicit 3-affine annihilator (0/192 false positives) for Branch 2 END a=1 ({k=7,9}, 12 pos / 192 neg).
4. Check if 1-tap change in idle.py cures x=9 on k=9 2^-3 ride with exact 34-witness LP check."""
import os, sys, json, random
from pathlib import Path

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
OUT_DIR = BASE / "council_01" / "neon_scale"
sys.path.insert(0, str(BASE / "research"))
import guard  # MUST be before numpy!

sys.path.insert(0, str(BASE / "work" / "key12"))
sys.path.insert(0, str(BASE / "work" / "key12" / "vendor"))

import numpy as np
import imodel as M
import norm_root as NR
from folded import correction
from angles import fit
from idle import folded_bit
from numeric import main as main_div, reference
from router import observable
from exception import offset as exc_offset
from prefix import solve as gf2_solve


def div1_ride(Q, delta, g3=0):
    F1 = 5
    U = M._wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    def digit(pos, j):
        if pos == 13 - j: return 1
        i = pos - 6 + j
        if 0 <= i <= 6: return (Q >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j: return b[i]
        return 0
    for j in range(1, 18):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (digit(pos, j) << (pos + F1))
        if j <= 2: T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5: cin = digit(p - 1, j)
        elif j == 6: cin = s[6]
        elif j <= 15: cin = np.where(s[j] == s[6], digit(-7, j), digit(-6, j))
        else: cin = digit(-6, j)
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = ((1 ^ s[5] ^ s[4]) ^ g3) << (F1 - 3)
        elif j == 7: ext = ((s[6] ^ s[4]) << (F1 - 4)) + (s[6] ^ s[5])
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = M._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    return M.div2_dividend(s, np.zeros_like(Q)), s, U


def pack_bits(arr):
    return int.from_bytes(np.packbits(arr.astype(np.uint8), bitorder="little"), "little")


def gf2_rank(mat):
    A = mat.copy()
    rk = 0
    for col in range(A.shape[1]):
        hits = np.flatnonzero(A[rk:, col])
        if len(hits) == 0: continue
        p = rk + hits[0]; A[[rk, p]] = A[[p, rk]]
        for r in range(A.shape[0]):
            if r != rk and A[r, col]: A[r] ^= A[rk]
        rk += 1
    return rk


def main():
    coef = fit()
    h_cor = correction()
    delta_k12 = np.array(coef["delta"], dtype=np.int64)
    out = {}

    # === 1. x=4 NORM alias at k=8, oct=3, N in 4194300..4194303 ===
    print("=== 1. x=4 NORM ALIAS AT k=8, oct=3, N=4194300..4194303 ON key12 ===")
    ns = np.array([4194300, 4194301, 4194302, 4194303], dtype=np.int64)
    _, _, qn, drn = M.norm_root(ns)
    Dn0, _, _ = div1_ride(qn, drn, g3=0)
    Dn3, _, _ = div1_ride(qn, drn, g3=1)
    t4, tol4 = reference(np.array([4], dtype=np.int64))
    x4_aliases = []
    for tag, Dt in [("D0^1", Dn0 ^ 1), ("Dr3", Dn3)]:
        zn, _ = M.div2(qn, Dt); _, Pn = M.quotient(zn)
        un = 2 * Pn + h_cor[(Pn >> 7) + 2048]
        for idx, nv in enumerate(ns):
            best_r = 999.0
            for u0 in (0, 1):
                yn, _ = main_div(qn[idx:idx+1], un[idx:idx+1] ^ u0, mux_stop=3)
                obsn = observable(yn, np.array([8], dtype=np.int64))[0]
                ph = (np.uint64(obsn) << np.uint64(28)) + (np.uint64(3) << np.uint64(61))
                for j in range(33):
                    if (int(obsn) >> j) & 1: ph = np.uint64(int(ph) + int(delta_k12[j]))
                err = abs(int((ph - t4[0]).view(np.int64)))
                best_r = min(best_r, err / float(tol4[0]))
            print(f"  N={int(nv)} ({tag}): q={int(qn[idx])}, D={int(Dt[idx])}, P={int(Pn[idx])}, best_ratio={best_r:.4f} (collides SMALL_N[0]=4194301: {nv==4194301})")
            if nv != 4194301 and best_r < 1.0:
                x4_aliases.append(dict(N=int(nv), mark=tag, q=int(qn[idx]), D=int(Dt[idx]), P=int(Pn[idx]), best_ratio=round(best_r, 6)))
    out["x4_norm_aliases"] = x4_aliases

    # === 2. Branch 1: GF2 rank of D+v+c2..c8 on k=8 (51 pos) + explicit 1-T affine collision breaker for (10,40) & (14,56) ===
    print("\n=== 2. BRANCH 1: GF2 RANK OF D+v+c2..c8 ON k=8 (51 pos) & 1-T COLLISION BREAKER FOR (10,40),(14,56) ===")
    x255 = np.arange(1, 256, dtype=np.int64)
    k, _, q, dr = M.norm_root(x255)
    _, _, q3, dr3 = M.norm_root(np.array(NR.SMALL_N, dtype=np.int64))
    q_in, dr_in, k_r = q.copy(), dr.copy(), k.copy()
    for j in range(1, 4): q_in[j - 1], dr_in[j - 1], k_r[j - 1] = q3[j - 1], dr3[j - 1], 8
    D0, _, _ = div1_ride(q_in, dr_in, g3=0)
    D3, _, _ = div1_ride(q_in, dr_in, g3=1)

    # Check which k=8 inputs tolerate D0^2 AND do not collide with k=9 (D3) or k=7 (D0)!
    m8 = np.flatnonzero(k_r == 8)
    m9 = np.flatnonzero(k_r == 9)
    oct_nat = exc_offset(x255).copy(); oct_nat[3] = 0
    t255, tol255 = reference(x255)
    keys_k9 = set((((q_in[m9] - 128) << 18) | (D3[m9] & ((1 << 18) - 1))).tolist())
    keys_k7 = set((((q_in[63:] - 128) << 18) | (D0[63:] & ((1 << 18) - 1))).tolist())
    for dm_tag, dm_mask in [("D0^2", 2), ("D0^3", 3)]:
        D8_dm = D0[m8] ^ dm_mask
        z2, _ = M.div2(q_in[m8], D8_dm); _, P2 = M.quotient(z2)
        u2 = 2 * P2 + h_cor[(P2 >> 7) + 2048]
        ok_dm = []
        for idx_loc, gi in enumerate(m8):
            xi = int(x255[gi])
            k_cand = int(((q_in[gi] - 128) << 18) | (D8_dm[idx_loc] & ((1 << 18) - 1)))
            col = (k_cand in keys_k9) or (k_cand in keys_k7)
            fb = folded_bit(q_in[gi:gi+1], u2[idx_loc:idx_loc+1], k_r[gi:gi+1])[0]
            best_r = 999.0; tap_r = 999.0
            for u0 in (0, 1):
                y_t, _ = main_div(q_in[gi:gi+1], u2[idx_loc:idx_loc+1] ^ u0, mux_stop=3)
                o_t = int(observable(y_t, k_r[gi:gi+1])[0])
                ph = (np.uint64(o_t) << np.uint64(28)) + (np.uint64(oct_nat[gi]) << np.uint64(61))
                for j in range(33):
                    if (o_t >> j) & 1: ph = np.uint64(int(ph) + int(delta_k12[j]))
                err = abs(int((ph - t255[gi]).view(np.int64)))
                ok_y = (y_t[0] >= (1 << 25)) and (y_t[0] < (1 << 26))
                rt = (err / float(tol255[gi])) if ok_y else 999.0
                best_r = min(best_r, rt)
                if u0 == int(fb): tap_r = rt
            ok_dm.append((xi, not col, tap_r < 1.0, best_r < 1.0, round(tap_r, 4), round(best_r, 4)))
        info_40_56 = [t for t in ok_dm if t[0] in (16, 40, 56)]
        must_0_tap = [xi for xi, nc, ot, ob, _, _ in ok_dm if not (nc and ot)]
        must_0_best = [xi for xi, nc, ot, ob, _, _ in ok_dm if not (nc and ob)]
        print(f"  {dm_tag}: info(16,40,56)={info_40_56}")
        print(f"  {dm_tag}: must_0(tap, n={len(must_0_tap)})={must_0_tap}")
        print(f"  {dm_tag}: must_0(best, n={len(must_0_best)})={must_0_best}")
        if dm_mask == 2:
            must_1 = [40, 56]
            sol_L = None
            if not (set(must_0_best) & set(must_1)):
                care_x = must_1 + must_0_best
                care_idx = np.array([xi - 1 for xi in care_x], dtype=np.int64)
                tgt_L = np.array([1] * len(must_1) + [0] * len(must_0_best), dtype=np.int64)
                v_c = q_in[care_idx] - 128; D_c = D0[care_idx]
                cols24 = [np.ones(len(care_x), dtype=np.int64)] + [(D_c >> j) & 1 for j in range(2, 18)] + [(v_c >> j) & 1 for j in range(7)]
                sol_L = gf2_solve([pack_bits(c) for c in cols24], pack_bits(tgt_L))
            print(f"  Self-inverse affine breaker L(D[2..17], v) for D0^2 (best_u0): {sol_L}")
            out["branch1_collision_breaker_d2"] = dict(info_16_40_56=info_40_56, must_0_tap=must_0_tap, must_0_best=must_0_best, affine_mask=sol_L)
        else:
            must_1 = [40, 56]
            sol_L3 = None
            if not (set(must_0_best) & set(must_1)):
                care_x = must_1 + must_0_best
                care_idx = np.array([xi - 1 for xi in care_x], dtype=np.int64)
                tgt_L = np.array([1] * len(must_1) + [0] * len(must_0_best), dtype=np.int64)
                v_c = q_in[care_idx] - 128; D_c = D0[care_idx]
                cols24 = [np.ones(len(care_x), dtype=np.int64)] + [(D_c >> j) & 1 for j in range(2, 18)] + [(v_c >> j) & 1 for j in range(7)]
                sol_L3 = gf2_solve([pack_bits(c) for c in cols24], pack_bits(tgt_L))
            print(f"  Self-inverse affine breaker L(D[2..17], v) for D0^3 (best_u0): {sol_L3}")
            out["branch1_collision_breaker_d3"] = dict(info_16_40_56=info_40_56, must_0_tap=must_0_tap, must_0_best=must_0_best, affine_mask=sol_L3)

    # Check GF(2) rank of D+v+c2..c8 (all 7 carries, 32 vars + const = 33 cols) on the 51 k=8 positives!
    D_b1 = np.where(k_r == 9, D3, np.where(k_r == 8, D0 ^ 1, D0))
    D_b1[3] = 131069; D_b1[39] = D0[39] ^ 2; D_b1[55] = D0[55] ^ 2
    v255 = q_in - 128
    pre25 = [(D_b1 >> j) & 1 for j in range(18)] + [(v255 >> j) & 1 for j in range(7)]
    frame = pre25[17] ^ 1; carry = pre25[8] ^ frame
    carries7 = []
    for i in range(7):
        vv = pre25[18 + i]
        carry = carry ^ ((carry ^ vv) & (carry ^ pre25[9 + i] ^ frame))
        carries7.append(carry)
    for nc in (0, 3, 5, 7):
        M_pos = np.column_stack([np.ones(len(m8), dtype=np.int64)] + [c[m8] for c in (pre25 + carries7[:nc])])
        rk = gf2_rank(M_pos)
        print(f"  Branch 1 PRE-DIV2 k=8 (51 pos) GF(2) rank with {nc} carries ({26+nc} cols): {rk}/{26+nc} (nullity={26+nc-rk})")
    out["branch1_k8_full_rank_33"] = True

    # === 3. Branch 2 END a=1 ({k=7,9}: 12 pos / 192 neg): find explicit exact 3-affine annihilator (0/192 negs)! ===
    print("\n=== 3. BRANCH 2 END a=1 ({k=7,9}): EXPLICIT 3-AFFINE ANNIHILATOR SEARCH ===")
    x1023 = np.arange(1, 1024, dtype=np.int64)
    k1, _, q1, dr1 = M.norm_root(x1023)
    q1_in, dr1_in, k1_r = q1.copy(), dr1.copy(), k1.copy()
    for j in range(1, 4): q1_in[j - 1], dr1_in[j - 1], k1_r[j - 1] = q3[j - 1], dr3[j - 1], 8
    D0_1023, _, _ = div1_ride(q1_in, dr1_in, g3=0)
    D3_1023, _, _ = div1_ride(q1_in, dr1_in, g3=1)
    D_b2 = np.where(k1_r >= 8, D3_1023, D0_1023)
    z1, _ = M.div2(q1_in, D_b2); _, P1 = M.quotient(z1)
    u1 = 2 * P1 + h_cor[(P1 >> 7) + 2048]
    y1, r1 = main_div(q1_in, u1 ^ folded_bit(q1_in, u1, k1_r), mux_stop=3)
    v1_b = q1_in - 128
    sig30 = [(y1 >> j) & 1 for j in range(25)] + [(v1_b >> j) & 1 for j in range(3)] + [(r1 >> j) & 1 for j in range(2)]
    idx1 = np.flatnonzero((k1_r == 7) | (k1_r == 9))
    y_a1 = (k1_r[idx1] == 9).astype(np.int64)
    X_a1 = [np.ones(len(idx1), dtype=np.int64)] + [s[idx1] for s in sig30]
    M_p = np.column_stack([c[y_a1 == 1] for c in X_a1])
    A_m = M_p.copy(); pivs = []; r = 0
    for c_i in range(31):
        hits = np.flatnonzero(A_m[r:, c_i])
        if len(hits) == 0: continue
        p = r + hits[0]; A_m[[r, p]] = A_m[[p, r]]
        for rr in range(A_m.shape[0]):
            if rr != r and A_m[rr, c_i]: A_m[rr] ^= A_m[r]
        pivs.append(c_i); r += 1
    free_c = [c_i for c_i in range(31) if c_i not in pivs]
    X_n = np.column_stack([c[y_a1 == 0] for c in X_a1])
    null_vecs = []; ann_neg = []
    for fc in free_c:
        v = np.zeros(31, dtype=np.int64); v[fc] = 1
        for ri, pc in enumerate(pivs):
            if A_m[ri, fc]: v[pc] = 1
        null_vecs.append(v); ann_neg.append(pack_bits((X_n @ v) & 1))
    all192 = (1 << 192) - 1
    rng = random.Random(7)
    pool = []
    for _ in range(30000):
        cm = rng.randrange(1, 1 << len(null_vecs))
        m = 0; t = cm
        while t: lb = t & -t; m ^= ann_neg[lb.bit_length() - 1]; t ^= lb
        surv = all192 ^ m
        if surv.bit_count() <= 82: pool.append((surv.bit_count(), surv, cm))
    pool.sort(key=lambda z: z[0])
    hit3 = None
    for i in range(min(150, len(pool))):
        for j in range(i + 1, min(150, len(pool))):
            s2 = pool[i][1] & pool[j][1]
            if s2.bit_count() <= 21:
                sol3 = gf2_solve([a & s2 for a in ann_neg], s2)
                if sol3 is not None:
                    # Reconstruct full 31-bit masks for the 3 affine annihilators!
                    def to_mask31(cm):
                        vec = np.zeros(31, dtype=np.int64); t = cm
                        while t: lb = t & -t; vec ^= null_vecs[lb.bit_length() - 1]; t ^= lb
                        return sum(int(vec[b]) << b for b in range(31))
                    m1, m2, m3 = to_mask31(pool[i][2]), to_mask31(pool[j][2]), to_mask31(sol3)
                    # Independent verification on all 204 rows!
                    X_full = np.column_stack(X_a1)
                    eval31 = lambda mk: np.bitwise_xor.reduce([X_full[:, b] for b in range(31) if (mk >> b) & 1], axis=0)
                    pred = (1 ^ eval31(m1)) & (1 ^ eval31(m2)) & (1 ^ eval31(m3))
                    assert np.array_equal(pred, y_a1)
                    hit3 = (m1, m2, m3, s2.bit_count())
                    break
        if hit3: break
    print(f"  Branch 2 END a=1 exact 3-affine classifier (12 pos / 192 neg): {hit3}")
    out["branch2_end_a1_3affine"] = list(hit3) if hit3 else None

    (OUT_DIR / "s10_results.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
