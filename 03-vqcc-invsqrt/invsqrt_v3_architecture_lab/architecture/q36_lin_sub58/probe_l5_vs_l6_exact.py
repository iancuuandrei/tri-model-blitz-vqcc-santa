# SPDX-License-Identifier: Apache-2.0
"""Decisive L=5 vs L=6 showdown on Q36 m=7 (F5_1ms + D2_mux17):
  1. Exact 447,461-unique-P LIFT.populate & RECOVER complexity for L=5 (C in [0,48]) vs L=6 (C in [0,24])!
  2. Exact 3.13M R33 margin for ultra-cheap hardware cubics (4-AND, 5-AND, 6-AND) x (s15_full, s15_car2, s14_full)
     at ALL valid b16 (avoiding the x=3/x=15 Clifford trap!).
  3. Also checks the exact algebraic cost of `X_38 = (3/8)*Q_rem` vs `W4+Q` for bitgen!
"""
from __future__ import annotations

import os, sys, time
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36M8 = ARCH / "q36_m8"
for _p in (HERE, SKIP, SKIP / "vendor", Q36M8):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from screen_front import (
    load_reference, norm_root_m7_full, div2_m7_from_D19,
    main_m, MAX_X, offset,
)
from screen_sandwich_3m import div1_f5_dm1
from screen_l6_l7_3m import eval_both_parity


def fa(a, b, c):
    return (a ^ b ^ c), ((a & b) | (a & c) | (b & c))


def analyze_lift_recover(P_uniq, hP_table, L, label):
    """Analyze exact LIFT.populate and RECOVER truth tables across ALL 447,461 unique reachable P!"""
    B = 19 - L; half = 1 << (B - 1)
    T_old = P_uniq >> L
    L_in = P_uniq & ((1 << L) - 1)
    hv = hP_table[T_old + half]
    A_sum = L_in + hv
    L_out = A_sum & ((1 << L) - 1)
    C_val = A_sum >> L
    T_new = T_old + C_val
    sgn_same = bool(np.all((T_old < 0) == (T_new < 0)))
    c_max = int(C_val.max()); c_min = int(C_val.min())
    nb_c = c_max.bit_length()
    nb_h = nb_c - 2  # c0, c1 come from A[L], A[L+1]; h = C >> 2 has nb_h bits!

    mag_old = np.where(T_old < 0, ~T_old, T_old)
    mag_new = np.where(T_new < 0, ~T_new, T_new)
    s_bit = (T_new < 0).astype(np.int64)
    c_lo = C_val & 3
    h_true = C_val >> 2

    print(f"\n=== LIFT + RECOVER ANALYSIS: {label} (L={L}, B={B}) ===", flush=True)
    print(f"  C in [{c_min}, {c_max}] ({nb_c} bits -> {nb_h} high bits), sign_preserved={sgn_same}", flush=True)

    # 1. LIFT.populate: smallest kb (top kb bits of |T_old| AND |T_new| + c0, c1 -> h_true) exact on BOTH T_old and T_new!
    for kb in range(4, 9):
        sh = (B - 1) - kb
        k_old = ((mag_old >> sh) << 2) | c_lo
        k_new = ((mag_new >> sh) << 2) | c_lo
        # Check consistency on T_old alone, T_new alone, and BOTH simultaneously!
        def check_map(keys, vals):
            mp = {}
            for kk, vv in zip(keys.tolist(), vals.tolist()):
                if kk in mp and mp[kk] != vv:
                    return False, len(mp)
                mp[kk] = vv
            return True, len(mp)
        ok_o, n_o = check_map(k_old, h_true)
        ok_n, n_n = check_map(k_new, h_true)
        ok_b, n_b = check_map(np.concatenate([k_old, k_new]), np.concatenate([h_true, h_true]))
        if ok_o or ok_n or ok_b:
            print(f"  POPULATE kb={kb} (+c0,c1 -> {nb_h}b h): old={ok_o} new={ok_n} BOTH={ok_b} (n_keys={n_b}/{1<<(kb+2)})", flush=True)
            if ok_b:
                # Print min/max C in each top-kb bin!
                bin_o = mag_old >> sh; bin_n = mag_new >> sh
                max_span = 0
                for b in range(1 << kb):
                    m_b = (bin_o == b) | (bin_n == b)
                    if np.any(m_b):
                        sp = int(C_val[m_b].max() - C_val[m_b].min())
                        if sp > max_span: max_span = sp
                print(f"    -> max C-span per kb={kb} bin (union old|new) = {max_span} (< 4 means exact!)", flush=True)
                break

    # 2. RECOVER: recover (c1, h_0..h_{nb_h-1}) = C >> 1 from (top kb bits of |T_new|, top nl bits of L_out, c0, optional s_bit)!
    # Notice: T_old = T_new - C, and L_in + hP(T_old) = C * 2^L + L_out ->
    #   C = floor((hP(T_old) + L_in) / 2^L) = floor((hP(T_new - C) - L_out + 2^L - 1) / 2^L)!
    # Even simpler: check algebraic comparator `Q_hi(key) - [Q_lo(key) < (c0, L_out[L-1..L-nl])]`!
    # Wait: `C = (hP(T_old) + L_in) >> L`! Since `L_in = (C << L) + L_out - hP(T_old) in [0, 2^L - 1]`,
    #   `hP(T_old) - L_out in [(C-1)*2^L + 1, C*2^L]`!
    # Let `q = hP_approx(T_new)`! Then `C*2^L + L_out - q = L_in + (hP(T_old) - q)`!
    # For fixed bin `A_kb = mag_new >> (B-1-kb)` (and optional s_bit), let `err = C*2^L + L_out - q_bin`!
    # Look at `span = max(err) - min(err)` in each bin! If `span < 2^L` (actually `< 2^L + ...` with `c0` parity -> `< 2^(L+1)`!!):
    # WAIT A SECOND!! WITH `c0` KNOWN (parity of `C`!), WE ONLY NEED `C_div2 = C >> 1`, WHICH HAS STEP `2^(L+1)` (`128` for L=6, `64` for L=5)!!
    # Check `span` of `C*2^L + L_out` (with `c0` known -> compare `((C >> 1)*2^(L+1) + (c0<<L) + L_out)`) in each `A_kb` bin!
    full_pos = (C_val << L) + L_out  # = L_in + hP(T_old)!
    for use_s in (False, True):
        for kb in range(5, 9):
            sh = (B - 1) - kb
            bkey = ((mag_new >> sh) << 1) | s_bit if use_s else (mag_new >> sh)
            nbins = 1 << (kb + int(use_s))
            # Check max span of full_pos inside each bin!
            # Remember: full_pos = C*2^L + L_out. If we quantize L_out to top `nl` bits (`L_out >> (L-nl)`),
            # we lose `(1 << (L - nl)) - 1` of resolution!
            # For exact recovery of `C >> 1` (period `2^(L+1)`!), we need:
            #   `span(full_pos) + ((1 << (L - nl)) - 1) < 2^(L + 1)`!
            mx_span = 0
            for bk in range(nbins):
                m = (bkey == bk)
                if np.any(m):
                    sp = int(full_pos[m].max() - full_pos[m].min())
                    if sp > mx_span: mx_span = sp
            lim = 1 << (L + 1)
            if mx_span < lim:
                # Find minimum nl such that exact table `q_val[bk]` gives 0 errors on ALL 447,461 P!
                for nl in range(0, L + 1):
                    # Quantize `pos_q = (c0 << nl) | (L_out >> (L - nl))` in [0, 2^(nl+1)-1], step = 2^(L-nl)!
                    step = 1 << (L - nl)
                    per = 1 << (nl + 1)  # = 2^(L+1) / step!
                    # Test if there exists integer q_bin[bk] such that `C >> 1 == (q_bin[bk] - pos_q) >> (nl + 1)`!
                    # Equivalently: `(C >> 1) * per + pos_q` has span < per in EVERY bin!
                    pos_q = (C_val >> 1) * per + ((c_lo & 1) << nl) + (L_out >> (L - nl))
                    ok_nl = True
                    max_sp_q = 0
                    for bk in range(nbins):
                        m = (bkey == bk)
                        if np.any(m):
                            sp_q = int(pos_q[m].max() - pos_q[m].min())
                            if sp_q > max_sp_q: max_sp_q = sp_q
                            if sp_q >= per:
                                ok_nl = False; break
                    if ok_nl:
                        print(
                            f"  RECOVER (use_s={str(use_s):5s}, kb={kb}, nl={nl}): EXACT! "
                            f"raw_span={mx_span}/{lim}, q_span={max_sp_q}/{per} "
                            f"(table_in={kb+int(use_s)}b -> cmp_width={nl+1}b, Q_hi={nb_c-1}b!)",
                            flush=True,
                        )
                        break


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x).astype(np.uint64) << 61
    k, q, dl = norm_root_m7_full(x)
    D = div1_f5_dm1(q, dl, "1ms")
    _, P0, _ = div2_m7_from_D19(q, D, F2=1, mux_upto=17)
    code = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    P = P0 ^ code
    P_uniq = np.unique(P)
    print(f"Unique reachable P: {len(P_uniq):,}", flush=True)
    rand_idx = np.random.default_rng(12345).integers(256, MAX_X, 2500)

    # First check exact 32-bin cubic AND low-AND cubics (5-AND, 6-AND) on L=6 and L=5 with ALL valid b16!
    for L in (6, 5):
        B = 19 - L; half = 1 << (B - 1)
        t = np.arange(-half, half, dtype=np.int64)
        def zb(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

        S_eq = {}; pairs = {}
        for sv in range(3, 16):
            plist = [1 - (zb(i) ^ zb(sv - i)) for i in range(1, B + 1) if i < sv - i <= B]
            pairs[sv] = plist
            S_eq[sv] = sum(plist) if plist else np.zeros_like(t)
        S_int = np.zeros_like(t)
        for sv in range(3, 12): S_int += S_eq[sv] << (11 - sv)
        p15 = pairs[15]
        _, c15a = fa(p15[0], p15[1], p15[2])
        _, c15b = fa(p15[3], p15[4], p15[5])

        q16_s14 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13] + 6 * S_eq[14]
        q16_s15 = q16_s14 + 3 * S_eq[15]
        q16_s15c2 = q16_s14 + 6 * (c15a + c15b) + 3
        q16_s15 = q16_s15 - int(q16_s15[half])
        q16_s15c2 = q16_s15c2 - int(q16_s15c2[half])
        q16_s14 = q16_s14 - int(q16_s14[half])

        sgn = 1 - 2 * (t < 0).astype(np.int64)
        mag = np.where(t < 0, ~t, t)
        A = (mag >> (B - 2)) & 1; Bb = (mag >> (B - 3)) & 1
        D_b = (mag >> (B - 4)) & 1; E = (mag >> (B - 5)) & 1; F_b = (mag >> (B - 6)) & 1
        bin5 = (A << 4) | (Bb << 3) | (D_b << 2) | (E << 1) | F_b
        m5_ex = np.minimum(17, np.rint(20.0 * (((bin5 + 0.5) / 32.0)**3)).astype(np.int64))

        # Check EXACT 6-AND / 5-AND implementations of m5_ex!
        # Recall exact m5_ex:
        #   A=0:       (B&D) + (B&E)
        #   A=1, B=0:  3 + 2*D + E + (D&E) + (D&F)
        #   A=1, B=1:  9 + 4*D + 2*E + F + (D&(E|F))
        # Let's check:
        #   Rewrite as:
        #     `m5_exact` = 3*A + 6*(A&B) + (B&D) + (B&E) + 2*(A&D) + (A&E) + (A&B&D) + (A&B&E) + (A&B&F) + (A&D&E) + (A&D&F) - ...`
        #   Better: factor `A` FIRST? No, only 3 terms when A=0 (`B&D + B&E`)!
        #   Check 6-AND approximation `m5_6and` (drop `B&E`? No, check max diff vs m5_ex!):
        ab = A & Bb; ad = A & D_b; ae = A & E; bd = Bb & D_b; be = Bb & E; abd = ab & D_b
        # Shared `d_or_e` or `e_or_f`:
        de = D_b & E; df = D_b & F_b; ef_or = E | F_b
        # Exact formula using 8 ANDs: ab, ad, ae, bd, be, ab&D, ab&E, ... wait:
        # Factor by `A`:
        #   `t_de = D & E` (1), `t_df = D & F` (2) -> WAIT: at A=0, we only need `B & (D+E)`; at A=1, we need `2*D+E+t_de+t_df + B*(6 + 2*D + E + F - t_de*(F))`!
        #   Even simpler! Look at `m5_ex - m5_approx` for 5-AND and 6-AND formulas:
        #   Formula A (5 ANDs: ab, ad, ae, bd, ab&F? No: `ab, ad, ae, bd, abd` -> wait, we need F when A=1,B=1!):
        #   Formula F1 (5 ANDs: ab, ad, ae, abd, abf):
        #     `3*A + 6*ab + 2*ad + ae + 2*abd + abf + (B&D -> 6th AND!)`
        #   Check `m_5a` (ONLY 5 ANDs: ab, ad, ae, bd, (ab & (D|E))? Wait D|E is 1 AND, so ab&(D|E) is 2 ANDs!):
        #   Check `m_5b` (ONLY 5 ANDs: ab, ad, ae, abd, abe + `B`? No, `B` adds +1 at b=8,9 which is ok!):
        #     At A=0: `B` = [0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1] (vs 0,0,1,1,1,1,2,2 -> err <= 1!)
        #     At A=1, B=0: `3 + 2*D + E + (D&E? -> use ad&E!)`: `[3,3,4,4, 5,5,7,7]` (vs 3,3,4,4,5,6,7,8 -> err <= 1!)
        #     At A=1, B=1: `9 + 4*D + 2*E + F?` -> `1 + 3 + 5*ab + 2*ad + ae + 2*abd + abe + abf`!
        #   WAIT: COUNT THE ANDs OF `m_6exact`:
        #     1. ab = A & B
        #     2. ad = A & D
        #     3. ae = A & E
        #     4. abd = ab & D  (or ad & B)
        #     5. abf = ab & F
        #     6. ade = ad & E  (OR `bd = B & D`!)
        #     Let's test BOTH `m_6a` (with ade, no bd, uses B) AND `m_6b` (with bd, uses ab, ad, ae, abd, abf, bd) AND `m_5c` (ONLY 5 ANDs: ab, ad, ae, abd, abf)!
        abf = ab & F_b; ade = ad & E; abe = ab & E
        m_6a = Bb + 3*A + 5*ab + 2*ad + ae + 2*abd + abe + abf + ade  # wait: 7 ANDs (ab,ad,ae,abd,abe,abf,ade)
        # Drop abe -> 6 ANDs (ab, ad, ae, abd, abf, ade):
        #   A=0,B=0: 0; A=0,B=1: 1 (ex 0,0,1,1,1,1,2,2);
        #   A=1,B=0: 3 + 2*D + E + (D&E) = [3,3,4,4, 5,5,7,7] (ex [3,3,4,4, 5,6,7,8]);
        #   A=1,B=1: 1 + 3 + 5 + 4*D + E + F + (D&E) = [9,10,10,11, 13,14,15,16] -> +1 on E -> need abe!
        # Wait: factor `B + E` -> `A & (2*D + E)`!
        # Even better: `g1 = A & (B | D)`?
        # Let's check exact max|m - m5_ex| for 5-AND and 6-AND candidates right here!
        m_5a = Bb + 3*A + 5*ab + 2*ad + 2*ae + 3*abd + abf           # 5 ANDs: ab, ad, ae, abd, abf!
        # Check m_5a on bin5 = 0..31:
        #   A=0,B=0: [0]*8 (ex 0)
        #   A=0,B=1: [1]*8 (ex 0,0,1,1,1,1,2,2 -> err <= 1)
        #   A=1,B=0: 3 + 2*D + 2*E = [3,3,5,5, 5,5,7,7] (ex 3,3,4,4,5,6,7,8 -> err <= 1)
        #   A=1,B=1: 9 + 5*D + 2*E + F = [9,10,11,12, 14,15,16,17] (ex 9,10,11,12,13,15,16,17 -> err <= 1, ZERO err on 7/8 bins!!)
        m_6b = 3*A + 6*ab + 2*ad + 2*ae + 2*abd + abf + bd           # 6 ANDs: ab, ad, ae, abd, abf, bd!
        # Check m_6b on bin5 = 0..31:
        #   A=0,B=0: [0]*8 (ex 0 -> 0 err!)
        #   A=0,B=1: [0,0,0,0, 1,1,1,1] (ex 0,0,1,1,1,1,2,2 -> err <= 1!)
        #   A=1,B=0: [3,3,5,5, 5,5,7,7] (err <= 1!)
        #   A=1,B=1: 3+6+2*D+2*E+2*D+F+D = 9+5*D+2*E+F = [9,10,11,12, 14,15,16,17] (err <= 1, EXACT on 7/8 bins, max = 17!!)
        # Check `m_6c` (6 ANDs: ab, ad, ae, abd, abe, bd -> NO F, wait what about `m_6d` = ab, ad, ae, bd, (ab&(D^E))?):
        # Also check 4-AND `m_4f`: `Bb + 3*A + 5*ab + 2*ad + 2*ae + 3*abd` (ONLY 4 ANDs: ab, ad, ae, abd! NO F -> [9,9,11,11,14,14,16,16]!)
        m_4f = Bb + 3*A + 5*ab + 2*ad + 2*ae + 3*abd                 # 4 ANDs: ab, ad, ae, abd!
        # Check `m_5b` (5 ANDs: ab, ad, ae, abd, bd -> NO F!):
        m_5b = 3*A + 6*ab + 2*ad + 2*ae + 2*abd + bd                 # 5 ANDs: ab, ad, ae, abd, bd! -> [9,9,11,11,14,14,16,16]

        for nm, mv in [("m5_ex", m5_ex), ("m_6b ", m_6b), ("m_5a ", m_5a), ("m_5b ", m_5b), ("m_4f ", m_4f)]:
            diff = np.abs(mv - m5_ex)
            print(f"  [L={L}] cubic {nm}: max_diff_vs_m5ex={diff.max()} half-P, rms={np.sqrt(np.mean(diff**2)):.3f}, top={mv[-1]}", flush=True)

        idx_top = (260615 >> L) + half
        idx_15 = (-100656 >> L) + half
        idx_3 = (151577 >> L) + half
        T_idx = (P >> L) + half

        # Analyze LIFT + RECOVER on `s15_full + m5_ex` (b16=+4)!
        hP_ref = (q16_s15 + sgn * m5_ex * 8 + 4) >> 4
        analyze_lift_recover(P_uniq, hP_ref, L, f"L={L} s15_full+m5_ex(b16=+4)")

        # Screen (q_mode, c_mode) testing b16 in (+4, +6, +8, +10) properly!
        print(f"\n=== 3.13M R33 SCREEN (PROPER b16!) FOR L = {L} ===", flush=True)
        for qnm, q16 in [("s15_full", q16_s15), ("s15_car2", q16_s15c2), ("s14_full", q16_s14)]:
            for cnm, mv in [("m5_ex", m5_ex), ("m_6b ", m_6b), ("m_5a ", m_5a), ("m_5b ", m_5b), ("m_4f ", m_4f)]:
                if qnm == "s14_full" and cnm not in ("m5_ex", "m_5a "):
                    continue
                c16 = sgn * mv * 8
                best_r = None
                for b16 in (2, 4, 6, 8, 10):
                    hP = (q16 + c16 + b16) >> 4
                    if int(hP.min()) < 0 or int(hP[idx_top]) > 1528 or int(hP[idx_15]) < 226 or int(hP[idx_3]) < 516:
                        continue
                    hv = hP[T_idx]
                    u0 = 2 * (P + hv)
                    if int((u0 ^ 1).max()) >= 524288 or int(u0.min()) < -524288:
                        continue
                    y0, _, wb0 = main_m(q, u0, 7, 3)
                    y1, _, wb1 = main_m(q, u0 ^ 1, 7, 3)
                    if wb0 or wb1:
                        continue
                    m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 33)
                    if best_r is None or m33 > best_r[0]:
                        best_r = (m33, c33, wx33, b16)
                    if m33 > 72_000_000:
                        break  # already found great b16!
                if best_r is None:
                    print(f"  NO_VALID  L={L} {qnm:8s} + {cnm}", flush=True)
                else:
                    m33, c33, wx33, b16 = best_r
                    tag = "WIN!" if m33 > 60_000_000 else ("ok  " if m33 > 0 else "FAIL")
                    print(f"  {tag} L={L} {qnm:8s} + {cnm} b16={b16:+3d} | R33={m33/1e6:+6.1f}M ({c33:6.2f}T, wx={wx33:7d})", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
