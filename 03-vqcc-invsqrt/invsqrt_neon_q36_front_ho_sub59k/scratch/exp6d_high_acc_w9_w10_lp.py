"""Scratch Exp 6d: Find the EXACT minimum-hardware W9 NO-SLOT and W10 DD7 HO tables
that PASS all 3,133,452 inputs with `fold = P, CODE = (0, 1, 2, 3)` (giving k_live=3, C=5 in HO!!)!
Tests adding the tiny missing Walsh terms discovered in exp6:
  - `S_6 + S_126` = `-(Z[6] & ~(Z[1]^Z[2]))` (1 single bit!)
  - `s15` (`Z[3]^Z[12], Z[4]^Z[11], Z[5]^Z[10], Z[6]^Z[9], Z[7]^Z[8]`, weight -0.375 in C!)
  - `f6(Z[1..6])` vs `f5(Z[1..5]) + 1 bit`
  - Also tests `r1 = 0`, `r1 = 7`, `r1 = 6` (`r2 = 3`)!
"""
import sys, time, math
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
sys.path.insert(0, str(W44)); sys.path.insert(1, str(E38)); sys.path.insert(2, str(ASTRA))

import numeric as num44
from router import observable
from exception import offset
from fit import solve
import arithmetic as a38

N = 3133452
BS = 65536
CODE = np.array([0, 1, 2, 3], np.int64)

def price_rot(nrot, margin, baseT=2):
    if margin <= 0: return None
    eps = math.pi * margin / (2**64 * nrot)
    return (baseT + nrot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0

T = np.arange(-2048, 2048, dtype=np.int64)
X = (T + 0.5) * (2.0 ** -19)
ideal_C = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]

def best_kbit_lut(resid, bits):
    idx = np.zeros(len(T), dtype=np.int64)
    for b in bits: idx = (idx << 1) | Z[b]
    lut = np.zeros(1 << len(bits), dtype=np.int64)
    for k in range(1 << len(bits)):
        lut[k] = int(round(float(np.mean(resid[idx == k]))))
    return lut[idx], lut

def build_tables():
    tabs = {}
    w11 = np.full(len(T), 512, dtype=np.int64)
    w12 = np.full(len(T), 1024, dtype=np.int64)
    for i in range(1, 13):
        for j in range(i + 1, 13):
            if i + j <= 11: w11 -= (Z[i] ^ Z[j]) << (11 - i - j)
            if i + j <= 12: w12 -= (Z[i] ^ Z[j]) << (12 - i - j)

    p = [Z[1]^Z[11], Z[2]^Z[10], Z[3]^Z[9], Z[4]^Z[8], Z[5]^Z[7]]          # i+j=12 (5 bits)
    q = [Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]]  # i+j=13 (6 bits)
    r = [Z[2]^Z[12], Z[3]^Z[11], Z[4]^Z[10], Z[5]^Z[9], Z[6]^Z[8]]          # i+j=14 (5 bits)
    t15 = [Z[3]^Z[12], Z[4]^Z[11], Z[5]^Z[10], Z[6]^Z[9], Z[7]^Z[8]]        # i+j=15 (5 bits)
    s12, s13, s14, s15 = sum(p), sum(q), sum(r), sum(t15)
    z6_edge = Z[6] & (1 - (Z[1] ^ Z[2]))  # weight -1 in C! (kills BOTH S_6 and S_126!)

    # IMPORTANT: Remember in W10, `C = 2*(...) + (T & 1)` vs `C = base_C + f` where parity is fixed!
    # Wait: WHY did `make_w10` do `C ^= ((C ^ T) & 1)`?
    # Because `C ^ ((C ^ T) & 1)` replaces bit 0 of `C` with `T & 1`, which can add +-1 rounding error
    # ON TOP OF `round()`! Instead, round `C - (T & 1)` to EVEN (i.e. `2 * round((ideal_C - (T&1))/2) + (T&1)`)!
    # WAIT A SECOND!! CHECK THAT!!
    # `2 * round((ideal_C - (T&1))/2) + (T&1)` HAS HALF THE PARITY ROUNDING ERROR (`[-1,+1]` instead of `[-1.5,+1.5]`!)
    # AND IT MEANS BIT 0 OF `C` IS AUTOMATICALLY `T & 1`!!
    def make_w10_even(base_C, kbits=(1,2,3,4,5)):
        # Compute f_lut as EVEN integer (or general integer, then enforce parity via nearest-even!)
        # Wait: in hardware, `base_C` has some parity (e.g. `3*w12 - 3*(s13>>1)` has parity `w12 ^ (s13>>1)`),
        # and if we set `slot` (bit 0) to `T & 1` AFTER `mul3_fwd` (with ZERO extra T!), then bit 0 of `C` is `T & 1`
        # AND `C - (T & 1)` is `2 * floor(C_raw / 2)` (so `base_C` is truncated at bit 0, i.e., `base_C & ~1`, NOT `^1`!!).
        # Let's model BOTH exact hardware truncation `(base_C + f) & ~1 | (T & 1)` AND exact even rounding!
        # Wait: in hardware: `slot` carries into bit 1 of `W10` DURING `QUAD4` and `MUL3_FWD`!
        # Then AFTER `MUL3_FWD`, `W10[1..9]` holds `floor(W10_val / 2)`!!
        # So `2 * W10[1..9] + (T & 1)` = `(W10_val & ~1) + (T & 1)`!!
        # Look! Adding `+0.5` to `ideal_C - (T&1)` before `floor(.../2)` makes `(W10_val & ~1) + (T & 1)`
        # equal to the NEAREST integer with parity `T & 1` (ZERO extra parity error!)!!
        f_lut, _ = best_kbit_lut(ideal_C - base_C - (T & 1) + 0.5, kbits)
        val = base_C + f_lut
        return (val & ~1) + (T & 1)

    def make_w9(base_V, kbits=(1,2,3,4,5)):
        f_lut, _ = best_kbit_lut((ideal_C - (T & 1)) / 2.0 - base_V, kbits)
        return 2 * (base_V + f_lut) + (T & 1)

    # --- W10 hardware-exact candidates (slot freed after mul3_fwd -> TAIL into W9!) ---
    # 1. W10 + f5 + s13_ex + s14_jnt (ONLY fixing the parity rounding bug first!)
    tabs["W10_f5_s13_s14_ev"] = make_w10_even(3*w12 - np.rint(1.5*s13 + 0.75*s14).astype(np.int64))
    # 2. + z6_edge (1 bit!)
    tabs["W10_f5_s13_s14_z6"] = make_w10_even(3*w12 - np.rint(1.5*s13 + 0.75*s14).astype(np.int64) - z6_edge)
    # 3. + s15 (exact joint round of 1.5*s13 + 0.75*s14 + 0.375*s15)
    tabs["W10_f5_s13_14_15"] = make_w10_even(3*w12 - np.rint(1.5*s13 + 0.75*s14 + 0.375*s15).astype(np.int64))
    tabs["W10_f5_s13_14_15_z6"] = make_w10_even(3*w12 - np.rint(1.5*s13 + 0.75*s14 + 0.375*s15).astype(np.int64) - z6_edge)
    # 4. Super hardware-clean W10:
    #    Inside mul3: 3*w12 - 3*(s13 >> 1)  [ONLY 2 bits for s13>>1!]
    #    Post-mul3 TAIL (EVEN integer into W9 = bits 1..9! Wait: in W9 units, 1 unit = 2 in C!):
    #      Wait: if TAIL adds into W9 (units of 2 in C!), then TAIL only needs EVEN integers!
    #      Check `base_C = 3*w12 - 3*(s13>>1)`! Notice `3*(s13>>1)` has bit 0, and `w12` has bit 0,
    #      so `W10_val` after `mul3_fwd` has exact integer value `3*w12 - 3*(s13>>1)` (bit 0 carried into bit 1!).
    #      Then `TAIL` adds `2 * V_tail` into `W9`, where `V_tail = f5_V - (s13&1) - round(0.375*s14) ...`!!
    #      WAIT A SECOND!! CHECK THAT!!
    #      If `TAIL` adds into `W9` (units of 2 in C, AFTER freeing `slot`!!), we get `C = 5` for `TAIL` AND:
    #      `-1.5*(s13&1)` = `-0.75*(s13&1)` in W9 units!
    #      `-0.75*s14` = `-0.375*s14` in W9 units!
    #      Wait: `(2*(s13&1) + s14)` ranges `0..7` -> `-0.375 * (2*(s13&1) + s14)` ranges `0..-2.625` (ONLY 2 BITS `0..3` in W9 units!!)!
    #      TEST THAT RIGHT NOW!!
    M1314 = 2*(s13 & 1) + s14
    tabs["W10_tailW9_M1314"] = make_w10_even(3*w12 - 3*(s13 >> 1) - 2*np.rint(0.375*M1314).astype(np.int64))
    tabs["W10_tailW9_M1314_z6"] = make_w10_even(3*w12 - 3*(s13 >> 1) - 2*np.rint(0.375*M1314 + 0.5*z6_edge).astype(np.int64))
    tabs["W10_tailW9_M1314_s15"] = make_w10_even(3*w12 - 3*(s13 >> 1) - 2*np.rint(0.375*M1314 + 0.1875*s15).astype(np.int64))
    # 5. EVEN CLEANER W10: put `(s13>>1)` AND `s14>=3` (weight -3 in C!) INSIDE mul3,
    #    Wait: `4*(s13>>1) + 2*(s13&1) + s14 = 2*s13 + s14` (ranges `0..17`), weight = `-0.75` in C!
    #    DIVIDE `(2*s13 + s14)` BY `4`:
    #    `-0.75 * (2*s13 + s14) = -3 * ((2*s13 + s14) >> 2) - 0.75 * ((2*s13 + s14) & 3)`!!
    #    WHOA!! STOP!! STARE AT THAT IDENTITY!!
    #    `Q_mul3 = (2*s13 + s14) >> 2` (in `0..4`, 3 bits, weight -3 -> INSIDE `mul3`!!)
    #    `R_tail = (2*s13 + s14) & 3` (in `0..3` -> `-0.75*R_tail` = `0, -1, -2, -2` -> ONLY 1-2 BITS in TAIL!!)
    #    AND IT HAS ZERO APPROXIMATION ERROR ON BOTH s13 AND s14!!
    B1314 = 2*s13 + s14
    tabs["W10_f5_B1314_exact"] = make_w10_even(3*w12 - 3*(B1314 >> 2) - 2*((B1314 & 3) >= 2).astype(np.int64))
    tabs["W10_f5_B1314_z6"] = make_w10_even(3*w12 - 3*(B1314 >> 2) - np.rint(0.75*(B1314 & 3)).astype(np.int64) - z6_edge)
    tabs["W10_f6_B1314"] = make_w10_even(3*w12 - 3*(B1314 >> 2) - np.rint(0.75*(B1314 & 3)).astype(np.int64), (1,2,3,4,5,6))

    # --- W9 NO-SLOT candidates (C = 2*V + (T&1), -15 T CHEAPER THAN W10!!) ---
    # Exact same trick! In V-units:
    #   `-1.5*s12 - 0.75*s13 - 0.375*s14 = -0.375 * (4*s12 + 2*s13 + s14)`
    #   Let `K = 4*s12 + 2*s13 + s14` (ranges 0..37!).
    #   `-0.375 * K = -3 * (K >> 3) - 0.375 * (K & 7)`!
    #   `K >> 3` is in `0..4` (3 bits, INSIDE `mul3`!), `K & 7` is in `0..7` (`-round(0.375*(K&7))` in `0..-3`, ONLY 2 bits in TAIL!)
    tabs["W9_f5_s12_13_14_z6"] = make_w9(3*w11 - np.rint(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.5*z6_edge).astype(np.int64))
    tabs["W9_f6_s12_13_14"] = make_w9(3*w11 - np.rint(1.5*s12 + 0.75*s13 + 0.375*s14).astype(np.int64), (1,2,3,4,5,6))
    tabs["W9_f5_s12_13_14_15"] = make_w9(3*w11 - np.rint(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15).astype(np.int64))
    tabs["W9_f6_s12_13_14_15"] = make_w9(3*w11 - np.rint(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15).astype(np.int64), (1,2,3,4,5,6))
    # Also test W9 exact ceiling with ONLY f5 + exact round(resid):
    # Wait: why did W9_f5_s12_s13_s14_jnt fail while W9_ideal_round passed?! Let's check exact W9 without s15 vs with s15!
    tabs["W9_f6_s12_13_14_15_z7"] = make_w9(3*w11 - np.rint(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15 + 0.156*Z[7]).astype(np.int64), (1,2,3,4,5,6))

    for nm, C in tabs.items():
        e = C - ideal_C
        P_all = np.arange(-262144, 262144, dtype=np.int64)
        U_all = 2 * P_all + C[(P_all >> 7) + 2048]
        coll = len(U_all) - len(np.unique(U_all))
        print(f"  {nm:24s}: err=[{e.min():+5.2f},{e.max():+5.2f}] rms={np.sqrt(np.mean(e**2)):.2f} coll={coll}")
    return tabs

def main():
    tabs = build_tables()
    t0 = time.time()
    k_all = np.empty(N, np.int8)
    q_all = np.empty(N, np.int16)
    dr_all = np.empty(N, np.int32)
    tr_val = np.empty(N, np.uint64)
    tr_tol = np.empty(N, np.int64)
    for i in range(0, N, BS):
        x = np.arange(i + 1, min(i + BS, N) + 1, dtype=np.int64)
        k, n, q, dr = num44.M.norm_root(x)
        k_all[i:i+len(x)] = k; q_all[i:i+len(x)] = q; dr_all[i:i+len(x)] = dr
        tv, tt = num44.reference(x)
        tr_val[i:i+len(x)] = tv; tr_tol[i:i+len(x)] = tt

    p_r0 = np.empty(N, np.int32)
    p_r7 = np.empty(N, np.int32)
    for i in range(0, N, BS):
        sl = slice(i, min(i + BS, N))
        d = 2 * q_all[sl].astype(np.int64) + 1
        a0, _ = a38.div(d, 7, dr_all[sl].astype(np.int64), 5, 18, 5, 0, 0)
        p0, _ = a38.div(d, 7, ~a0, 8, 18, 2, 0, 3)
        p_r0[sl] = p0
        a7, _ = a38.div(d, 7, dr_all[sl].astype(np.int64), 5, 18, 5, 0, 7)
        p7, _ = a38.div(d, 7, ~a7, 8, 18, 2, 0, 3)
        p_r7[sl] = p7
    print(f"Precomputed in {time.time()-t0:.1f}s\n", flush=True)

    for nm, C_tab in tabs.items():
        for r1, p_all in [(0, p_r0), (7, p_r7)]:
            mask = np.empty(N, np.int64)
            err = np.empty(N, np.int64)
            u_over = 0
            for i in range(0, N, BS):
                sl = slice(i, min(i + BS, N))
                x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
                k = k_all[sl].astype(np.int64)
                q = q_all[sl].astype(np.int64)
                p = p_all[sl].astype(np.int64) ^ CODE[np.maximum(0, k - 7)]
                u = 2 * p + C_tab[(p >> 7) + 2048]
                u_over += int(np.sum((u >= 524288) | (u < -524288)))
                u = np.clip(u, -524288, 524287)
                y, _ = num44.main(q, u)
                w = observable(y, np.where(x <= 3, 8, k))
                mask[sl] = w & ((1 << 33) - 1)
                err[sl] = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tr_val[sl]).view(np.int64)
            err[:3] = 0
            fitres = solve(mask, err, tr_tol, 33, bound=1e13)
            m = int(fitres['fit']['margin'])
            crot = price_rot(33, m, baseT=2)
            print(f"{nm:24s} r1={r1} | ov={u_over} bad={fitres['fit']['bad']:6d} "
                  f"margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)
            if r1 == 0 and m <= 0:
                break  # skip r1=7 if r1=0 already failed!

if __name__ == "__main__":
    main()
