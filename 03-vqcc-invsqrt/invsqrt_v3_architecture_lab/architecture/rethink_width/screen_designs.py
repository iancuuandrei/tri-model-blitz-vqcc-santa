import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

ROOT = Path(r"C:\Users\Andrei\.t3\scratch\2026-12-28-aveam-noi-o-implementare-de-e2da9e8f")
F36 = ROOT / "architecture" / "chair" / "fusion36"
sys.path.insert(0, str(F36))
sys.path.insert(0, str(F36 / "vendor"))

import oracle, angles, idle, numeric, folded, router, exception
import invsqrt_fc_narrow as NW
from vendor import imodel as M

def section(t):
    print(f"\n{'='*72}\n{t}\n{'='*72}", flush=True)

cfg = oracle.config("root")
h_cor = folded.correction()

# ========================================================================
# TEST 1: INJECTIVITY & RECOVERY OF carry[0] WHEN DROPPING U[0] (slot)
# ========================================================================
section("TEST 1: DROPPING U[0] (slot) — INJECTIVITY OF P -> U>>1 & carry[0] RECOVERY")
P_all = np.arange(-262144, 262144, dtype=np.int64)
h_all = h_cor[(P_all >> 7) + 2048]
U_all = 2 * P_all + h_all
U19_all = U_all >> 1  # = P + (h_all >> 1)
n_uniq_all = len(np.unique(U19_all))
print(f"All 524,288 19-bit P -> U>>1: unique={n_uniq_all} / {len(P_all)} (collisions={len(P_all)-n_uniq_all})")

# Also check rounded-even h_cor: h_even = 2 * ((h_all + 1) >> 1) or 2 * (h_all >> 1)
U19_rnd = P_all + ((h_all + 1) >> 1)
print(f"All 524,288 19-bit P -> P + ((h+1)>>1): unique={len(np.unique(U19_rnd))} / {len(P_all)} (collisions={len(P_all)-len(np.unique(U19_rnd))})")

# Check exact reachable P across ALL 3,133,452 inputs in batches!
N = 3133452
P_seen = np.zeros(524288, dtype=bool)
for s in range(1, N + 1, 262144):
    xs = np.arange(s, min(s + 262144, N + 1), dtype=np.int64)
    _, _, P_b, _, _ = exception.adjust_pre_div2(xs)
    P_seen[P_b + 262144] = True
P_reach = np.flatnonzero(P_seen) - 262144
h_reach = h_cor[(P_reach >> 7) + 2048]
U19_reach = P_reach + (h_reach >> 1)
U19_rnd_reach = P_reach + ((h_reach + 1) >> 1)
print(f"Reachable P ({len(P_reach)} distinct values):")
print(f"  P -> P + (h>>1)      collisions: {len(P_reach) - len(np.unique(U19_reach))}")
print(f"  P -> P + ((h+1)>>1)  collisions: {len(P_reach) - len(np.unique(U19_rnd_reach))}")

# Check what carry[0] = T_old[0] ^ T_new[0] depends on in (T_new, L_new)!
# In folded.py:
# P = L_old + 128 * T_old (with L_old = P & 127, T_old = (P >> 7) & 4095)
# U = 2*P + h_cor = (h_cor & 1) + 2*L_new + 256*T_new
# Wait: L_new = (U >> 1) & 127, T_new = (U >> 8) & 4095
# carry[0] = ((T_old ^ T_new) & 1)  (Wait: check carry[0] and carry[1] from low_words!)
T_old = (P_all >> 7) & 4095
L_old = P_all & 127
L_new = U19_all & 127
T_new = (U19_all >> 7) & 4095
# Note: U19 = P + (h >> 1). Let lift = (T_new - T_old) mod 4096 (signed in -1..8? Wait: carry = (L_old + h_low) >> 7)
diff_T = (T_new - T_old) & 4095
diff_T = np.where(diff_T >= 2048, diff_T - 4096, diff_T)
print(f"  T_new - T_old range on all P: [{diff_T.min()}, {diff_T.max()}]")
# Check carry[0] = bit 0 of (L_old + (h_all >> 1)) >> 7? Actually in folded.py,
# T_new = T_old + lift_total, where carry[0] is bit 0 of (T_new - T_old) = (T_new ^ T_old) & 1!
# Wait: check folded.py: slot = carry[0] ^ T_new[0] = T_old[0]! So carry[0] = (T_old ^ T_new) & 1!
c0_bit = (T_old ^ T_new) & 1
# Check which bits of (L_new[0..6], T_new[0..11]) determine c0_bit on ALL P and on REACHABLE P!
for scope, mask_idx in [("ALL 524k P", np.arange(len(P_all))), ("REACHABLE P", np.flatnonzero(P_seen))]:
    ln, tn, c0 = L_new[mask_idx], T_new[mask_idx], c0_bit[mask_idx]
    # Test subsets: T_new (top k bits + low bits) + L_new[lo..6]
    print(f"  Dependency of carry[0] = (T_old^T_new)&1 on {scope}:")
    for l_lo in (6, 5, 4, 3, 2, 1, 0):
        # Test T_new[0..11] + L_new[l_lo..6]
        key = (tn << (7 - l_lo)) | (ln >> l_lo)
        order = np.argsort(key)
        ks, vs = key[order], c0[order]
        conf = int(np.sum((ks[1:] == ks[:-1]) & (vs[1:] != vs[:-1])))
        if conf == 0:
            print(f"    0 conflicts using T_new[0..11] + L_new[{l_lo}..6] ({12+7-l_lo} bits)")
            # Also try folded T_new (top 5 bits + bit 0..k)
            for t_keep in range(5, 12):
                # keep top 5 bits (T_new[7..11]) and low bits T_new[0..t_keep-6]
                t_sub = ((tn >> 7) << (t_keep - 5)) | (tn & ((1 << (t_keep - 5)) - 1))
                k2 = (t_sub << (7 - l_lo)) | (ln >> l_lo)
                o2 = np.argsort(k2)
                c2 = int(np.sum((k2[o2][1:] == k2[o2][:-1]) & (c0[o2][1:] != c0[o2][:-1])))
                if c2 == 0:
                    print(f"      -> ALSO 0 conflicts using T_new[7..11, 0..{t_keep-6}] + L_new[{l_lo}..6] ({t_keep + 7 - l_lo} bits)!")
                    break
            break
        else:
            print(f"    T_new[0..11] + L_new[{l_lo}..6]: {conf} conflicts")

# Check folded T_new[6..11] (6 bits) + L_new[5..6] etc.!
# Remember residue.py uses z = fold(T, 5) (5 bits: T[11] and T[6..10]^T[11]!) + L[6] + T_old[0]!
# Wait: h_cor only depends on P>>7 = T_old (12 bits), and h_cor >> 1 has low 7 bits added to L_old!
# Let's check exact h_cor >> 1 range!
print(f"  h_cor range: [{h_cor.min()}, {h_cor.max()}], (h_cor>>1) range: [{(h_cor>>1).min()}, {(h_cor>>1).max()}]")
# Check how many distinct values of (h_cor >> 1) & 127 exist, and does c0 depend on T_old[0..11]?
# Wait: T_old = P >> 7. Does h_cor change by more than 2 when T_old changes by 1?
dh = np.diff(h_cor >> 1)
print(f"  diff(h_cor >> 1) min={dh.min()}, max={dh.max()}, nonzero count={int(np.sum(dh != 0))}")

# ========================================================================
# TEST 2: EXACT BM_TAIL DROPPING reg[0] + ANGLE REFIT SCREEN
# ========================================================================
section("TEST 2: NUMERICAL PRECISION OF EVEN U (NO U[0]) + DROPPING reg[0] IN BM_TAIL")
def main_no_reg0(q, u_even, drop_tail_r0=True):
    """Exact replica of numeric.main, optionally dropping bit 0 throughout BM_TAIL."""
    d = 2 * q + 1
    v = (1 << 27) + u_even
    h = v // (2 * d)
    v = v - (2 * h + 1) * d
    y = 2 * h + (v >= 0)
    # Note: if u_even is even, after t=0, v is ALWAYS ODD!
    assert np.all((v & 1) == 1)
    for i in range(1, 8):
        s = (v < 0).astype(np.int64)
        if i == 2:
            ref = s
        a = (d >> (i - 1)) & 1
        b = (d >> max(0, i - 2)) & 1
        c = (
            s if i == 1
            else 1 - s if i == 2
            else np.where(s == ref, b, a) if i <= 3
            else a if i <= 6
            else (d >> 7) & 1
        )
        if drop_tail_r0:
            # Drop bit 0 of v! Only track v >> 1 (9-i bits, down to 1 bit at i=7!)
            # Equivalent to p = 1 for ALL i = 1..7, using carry-in c_bit!
            # Check what happens if we just use p=1 with (d>>(i+1)) + (d>>i & 1) or + c!
            # At i=1, v is odd (bit 0 = 1), so v = 2*w + 1!
            # Wait: in two's complement, (2w+1) - (1-2s)*(2*d_hi + d_0 + c)
            # Notice at i=1, in original: p=0, sub = (d>>1) + s.
            # If we keep ONLY bit 1..9-i (drop bit 0 at i=1..7, so p=1 everywhere):
            p = 1
            c_hi = (d >> i) & 1  # first discarded divisor bit, just like i=7!
            if i == 1:
                # We KNOW v_0 == 1! So in exact i=1: v - (1-2s)*((d>>1)+s):
                # bit 0 of ((d>>1)+s) is ((d>>1)&1) ^ s, and bit 0 of v is 1!
                # Carry out of bit 0 into bit 1 is EXACTLY s (if s=0: 1 - bit0 >= 0 so borrow 0; if s=1: 1 + bit0 >= 1 so carry = bit0)!
                # Wait: check exact carry into bit 1!
                # For s=0: (2w+1) - (2*(d>>2) + ((d>>1)&1)) = 2*(w - (d>>2)) + (1 - ((d>>1)&1)) -> NO borrow into bit 1!
                # For s=1: (2w+1) + (2*(d>>2) + ((d>>1)&1) + 1) = 2*(w + (d>>2) + 1) + ((d>>1)&1) -> carry +1 into bit 1!
                # So bit 1..8 update is EXACTLY: w -= (1-2s)*((d>>2) + s)!! ZERO APPROXIMATION AT i=1!
                c_hi = s
            v = (v & ~1) - (1 - 2 * s) * (((d >> (i + 1)) + c_hi) << 1)
            v = M._wrap(v, 10 - i)
            y = y * 2 + (v >= 0)
        else:
            p = int(i == 7)
            v -= (1 - 2 * s) * (((d >> (i + p)) + c) << p)
            v = M._wrap(v, 10 - i)
            y = y * 2 + (v >= 0)
    return y, v

# Test on 1..65535 + 100k random + witnesses, and refit LP angles!
rng = np.random.default_rng(7)
xs = np.unique(np.concatenate([
    np.arange(1, 65536, dtype=np.int64),
    np.array(angles.WITNESS, dtype=np.int64),
    rng.integers(65536, N + 1, 150000, dtype=np.int64),
    np.array([N - 1, N, 521286], dtype=np.int64),
]))
k, q, P, D_in, _ = exception.adjust_pre_div2(xs)
u = 2 * P + h_cor[(P >> 7) + 2048]
ta, to = numeric.reference(xs)
off = exception.offset(xs).astype(np.uint64) << 61

def fit_lp(xs, y, k, label):
    w = router.observable(y, k)
    err = ((w.astype(np.uint64) << 28) + off - ta).view(np.int64)
    A = ((w[:, None] >> np.arange(33)) & 1).astype(np.float64)
    # Maximize margin t subject to: -tol + t <= err + A @ d + b <= tol - t
    # Variables: [d_0..d_32, b, t] (35 vars). Minimize -t!
    # Scale by 1e9 for numerical stability of LP
    S = 1e9
    e_s = err / S
    tol_s = to / S
    # Iterative cutting plane (starts with 2000 hardest rows, adds all violators until 0!)
    # Initial old-angle eval
    e0 = err + cfg["bias"] + ((w[:, None] >> np.arange(33)) & 1) @ np.array(cfg["delta"], dtype=np.int64)
    sl0 = to - np.abs(e0)
    active = np.unique(np.concatenate([np.argsort(sl0)[:2000], np.arange(0, len(xs), max(1, len(xs)//2000))]))
    d_int, b_int = None, None
    for it in range(10):
        Aa = A[active]
        ea = e_s[active]
        ta_a = tol_s[active]
        m = len(active)
        # +A d + b + t <= tol - e
        # -A d - b + t <= tol + e
        M_ub = np.vstack([
            np.hstack([Aa, np.ones((m, 1)), np.ones((m, 1))]),
            np.hstack([-Aa, -np.ones((m, 1)), np.ones((m, 1))]),
        ])
        b_ub = np.concatenate([ta_a - ea, ta_a + ea])
        c_obj = np.zeros(35); c_obj[-1] = -1.0
        bounds = [(None, None)] * 35
        res = linprog(c_obj, A_ub=M_ub, b_ub=b_ub, bounds=bounds, method="highs")
        assert res.success, res.message
        d_int = np.round(res.x[:33] * S).astype(np.int64)
        b_int = int(np.round(res.x[33] * S))
        e_all = err + b_int + ((w[:, None] >> np.arange(33)) & 1) @ d_int
        sl_all = to - np.abs(e_all)
        worst = np.argsort(sl_all)[:500]
        if sl_all.min() >= res.x[34] * S - 50:
            break
        new_act = np.unique(np.concatenate([active, worst]))
        if len(new_act) == len(active):
            break
        active = new_act
    m_val = int(sl_all.min())
    import math
    charge = (33/4*(0.56*math.log2(2**64*33/(math.pi*m_val))+5.3) + 0.25) if m_val > 0 else float("inf")
    print(f"  {label:42s}: old_fails={int((sl0<=0).sum()):4d}, LP_margin={m_val:11d}, fails={int((sl_all<=0).sum()):3d}, worst_x={int(xs[np.argmin(sl_all)]):7d}, phase_eq={charge:.4f}")
    return m_val, charge, d_int, b_int

fit_lp(xs, numeric.main(q, u ^ idle.folded_bit(q, u, k))[0], k, "Control fusion36 (20b U + idle)")
fit_lp(xs, main_no_reg0(q, u & ~1, False)[0], k, "19b U (h>>1, no slot, exact BM_TAIL)")
fit_lp(xs, main_no_reg0(q, u & ~1, True)[0], k, "19b U (h>>1) + DROP reg[0] in BM_TAIL")
fit_lp(xs, main_no_reg0(q, (P + ((h_cor[(P >> 7) + 2048] + 1) >> 1)) << 1, False)[0], k, "19b U_rnd ((h+1)>>1, exact BM_TAIL)")
fit_lp(xs, main_no_reg0(q, (P + ((h_cor[(P >> 7) + 2048] + 1) >> 1)) << 1, True)[0], k, "19b U_rnd + DROP reg[0] in BM_TAIL")

# ========================================================================
# TEST 3: FIX y BIT INDEXING & CHECK (v, y_high) JOINT ENTROPY / AFFINE CODE
# ========================================================================
section("TEST 3: EXACT (v[7], y_high) STATE COUNTS & EARLY q-BIT RELEASE")
y_ref, r_ref = numeric.main(q, u ^ idle.folded_bit(q, u, k))
print(f"y_ref min={y_ref.min()} (0x{int(y_ref.min()):x}), max={y_ref.max()} (0x{int(y_ref.max()):x}), bit_length={int(y_ref.max()).bit_length()}")
# Note: in router.py, word has 25 bits (y[0..24] = y_ref & ((1<<25)-1))! Wait: is bit 25 ALWAYS 1?
print(f"  y_ref >> 25 unique values: {np.unique(y_ref >> 25)}")
y25 = y_ref & ((1 << 25) - 1)
v_bits = q - 128
for top_k in range(1, 10):
    y_top = y25 >> (25 - top_k)
    pairs = np.unique((v_bits << top_k) | y_top)
    print(f"  (v[7], y25[{25-top_k}..24] ({top_k}b)): {len(pairs):5d} / {1<<(7+top_k):5d} states (log2={np.log2(len(pairs)):.3f})")

# Check if y25[24] (w25), y25[23] (w24), y25[22] (w23), y25[21] (w22) are affine/low-deg functions of v
# AND check which v[b] bits are uniquely determined by (other_v, y25[lo..24])!
print("\nUnique recovery of v[b] from (other_v[6], y25[lo..24]):")
for b in range(7):
    vb = (v_bits >> b) & 1
    other_v6 = (v_bits & ((1 << b) - 1)) | ((v_bits >> (b + 1)) << b)
    for lo in (24, 23, 22, 21, 20, 19, 18, 17, 16):
        y_hi = y25 >> lo
        key = (other_v6 << (25 - lo)) | y_hi
        o = np.argsort(key)
        ks, vs = key[o], vb[o]
        conf = int(np.sum((ks[1:] == ks[:-1]) & (vs[1:] != vs[:-1])))
        if conf == 0:
            n_st = int(1 + np.sum(ks[1:] != ks[:-1]))
            print(f"  v[{b}] (q{15+b}) from (other_v6, y25[{lo}..24]): 0 conflicts, care_states={n_st}")
            break

# ========================================================================
# TEST 4: CAN F[2] (k>=4) BE FOLDED AT FOLD_K (ON D) OR AFTER DIV2 (ON P) OR DECODED CHEAPLY?
# ========================================================================
section("TEST 4: SCALE F[2] (k>=4) FOLDING AT D / P / U + DECODER COMPLEXITY")
# Check on x = 1..16383 (ALL k >= 4 inputs!) whether D' = D ± 1 or P' = P ± 1 has ANY valid sign!
x_hi = np.arange(1, 16384, dtype=np.int64)
k_h, q_h, P_h, D_h, _ = exception.adjust_pre_div2(x_hi)
ta_h, to_h = numeric.reference(x_hi)
off_h = exception.offset(x_hi).astype(np.uint64) << 61

def check_sign_feas(label, mode):
    slacks = []
    for sgn in (-1, 1):
        if mode == "D":
            z2, _ = M.div2(q_h, D_h + sgn)
            _, P2 = M.quotient(z2)
        elif mode == "P":
            P2 = P_h + sgn
        elif mode == "U":
            P2 = P_h
        u2 = (2 * P2 + h_cor[(P2 >> 7) + 2048]) if mode != "U" else (2 * P_h + h_cor[(P_h >> 7) + 2048] + sgn)
        y2, _ = idle.adjusted(q_h, u2, k_h)
        w2 = router.observable(y2, k_h)
        e2 = ((w2.astype(np.uint64) << 28) + off_h - ta_h).view(np.int64) + cfg["bias"] + ((w2[:, None] >> np.arange(33)) & 1) @ np.array(cfg["delta"], dtype=np.int64)
        slacks.append(to_h - np.abs(e2))
    best_sl = np.maximum(slacks[0], slacks[1])
    imp = int(np.sum(best_sl <= 0))
    print(f"  {label:20s}: fails(-1)={int((slacks[0]<=0).sum()):4d}, fails(+1)={int((slacks[1]<=0).sum()):4d}, IMPOSSIBLE(both fail)={imp:4d}, min_best_slack={int(best_sl.min()):11d}")

for md in ("D", "P", "U"):
    check_sign_feas(f"{md}' = {md} ± 1 (k>=4)", md)

# Also check: for next's V' = V + g*(2b-1), how hard is decoding g=[k>=4] from (y25, v[:3], r[0..1], F[:2])?
# Check if g has ANY low-degree approximation or exact quadratic/cubic over GF(2) on (y25, v[:3], r[0..1], F[:2])!
sel_cfg = json.loads((ROOT / "architecture" / "next" / "selector.json").read_text())
def eval_sel(u_w, q_w):
    res = np.zeros_like(u_w)
    for nm in sel_cfg["affine"]:
        res ^= ((u_w if nm[0]=="u" else q_w) >> int(nm[1:])) & 1
    ctrl = ((u_w if sel_cfg["control"][0]=="u" else q_w) >> int(sel_cfg["control"][1:])) & 1
    oth = np.zeros_like(u_w)
    for nm in sel_cfg["other_input"]:
        oth ^= ((u_w if nm[0]=="u" else q_w) >> int(nm[1:])) & 1
    return res ^ (ctrl & oth)

u_adj = u ^ idle.folded_bit(q, u, k)
g_b = (k >= 4).astype(np.int64)
v_pr = u_adj + g_b * (2 * eval_sel(u_adj, q) - 1)
y_pr, r_pr = numeric.main(q, v_pr)
y_pr25 = y_pr & ((1 << 25) - 1)
# Build 32-bit feature matrix X_end = [y_pr25(25), v[:3](3), r_pr(2), F[:2](2)]
# Test GF(2) linear separability (rank of [1, X_end] vs g_b) AND quadratic (degree 2) on 10,000 samples (5000 g=1, 5000 g=0)!
idx1 = np.flatnonzero(g_b == 1)[:4000]
idx0 = np.flatnonzero(g_b == 0)[:4000]
sub = np.concatenate([idx1, idx0])
cols = [np.ones(len(sub), dtype=np.uint8)]
for b in range(25): cols.append(((y_pr25[sub] >> b) & 1).astype(np.uint8))
for b in range(3):  cols.append(((v_bits[sub] >> b) & 1).astype(np.uint8))
for b in range(2):  cols.append(((r_pr[sub] >> b) & 1).astype(np.uint8))
for b in range(2):  cols.append((((np.minimum(k[sub], 7)) >> b) & 1).astype(np.uint8))
# Test degree-1 and degree-2 GF(2) solvability for g_b[sub]!
def pack_rows(col_list):
    return [int.from_bytes(np.packbits(c, bitorder="little"), "little") for c in col_list]
def gf2_in_span(col_pks, tgt_pk):
    basis = {}
    for w in col_pks:
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = w
                break
            w ^= basis[p]
    z = tgt_pk
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return False, len(basis)
        z ^= basis[p]
    return True, len(basis)

tgt_pk = pack_rows([g_b[sub].astype(np.uint8)])[0]
c1_pk = pack_rows(cols)
ok1, rk1 = gf2_in_span(c1_pk, tgt_pk)
# Degree 2: all pairs of 32 variables = 496 + 33 = 529 columns
c2 = list(cols)
for i in range(1, len(cols)):
    for j in range(i + 1, len(cols)):
        c2.append(cols[i] & cols[j])
ok2, rk2 = gf2_in_span(pack_rows(c2), tgt_pk)
print(f"next's V' decoder g=[k>=4] on 8,000 samples (32 END wires):")
print(f"  Degree <= 1 exact? {ok1} (basis rank {rk1}/{len(cols)})")
print(f"  Degree <= 2 exact? {ok2} (basis rank {rk2}/{len(c2)})")
# Also check on F[:2]==0 ONLY (k=4 vs k=0)!
idx1_0 = np.flatnonzero((g_b == 1) & ((k & 3) == 0))[:2000]
idx0_0 = np.flatnonzero((g_b == 0) & ((k & 3) == 0))[:2000]
sub0 = np.concatenate([idx1_0, idx0_0])
cols0 = [np.ones(len(sub0), dtype=np.uint8)]
for b in range(25): cols0.append(((y_pr25[sub0] >> b) & 1).astype(np.uint8))
for b in range(3):  cols0.append(((v_bits[sub0] >> b) & 1).astype(np.uint8))
for b in range(2):  cols0.append(((r_pr[sub0] >> b) & 1).astype(np.uint8))
c2_0 = list(cols0)
for i in range(1, len(cols0)):
    for j in range(i + 1, len(cols0)):
        c2_0.append(cols0[i] & cols0[j])
ok2_0, rk2_0 = gf2_in_span(pack_rows(c2_0), pack_rows([g_b[sub0].astype(np.uint8)])[0])
print(f"  On k in {{0,4}} ONLY (4,000 samples, 30 END wires): Degree <= 2 exact? {ok2_0} (basis rank {rk2_0}/{len(c2_0)})")
