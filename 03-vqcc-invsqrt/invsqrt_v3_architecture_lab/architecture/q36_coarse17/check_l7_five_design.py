# SPDX-License-Identifier: Apache-2.0
"""10-second design check for L = 7 `FIVE` (s15_m5_7fix vs s15_m5_ex) & pebble-<=5 `RECOVER(c1)`:
  1. Exact decomposition of `s15_m5_7fix` and `s15_m5_ex` into `3 * (S_int + c12a + c12b + m123 + delta_A) + R_post`!
  2. Exact range of `r4 + delta_A` across all 4,096 values of T!
  3. Exact SAT synthesis of `post_val -> (Q_post, R_post)` AND pebble-<=5 `RECOVER(c1)`!
"""
from __future__ import annotations

import os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
for _p in (SKIP / "vendor", SKIP, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from synth_l7_lift_recover import solve_mc_bounded, eval_sol, fmt_sol
from synth_l7_rec_and_m5 import solve_mc_multivalid


def fa(a, b, c):
    return (a ^ b ^ c), ((a & b) | (a & c) | (b & c))


def main():
    L = 7; B = 12; half = 2048
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64); sgn = 1 - 2 * s
    mag = np.where(t < 0, ~t, t)
    def zb(i): return s if i == 1 else (~t >> (B - i)) & 1

    S_eq = {}; pairs = {}
    for sv in range(3, 16):
        plist = [1 - (zb(i) ^ zb(sv - i)) for i in range(1, B + 1) if i < sv - i <= B]
        pairs[sv] = plist; S_eq[sv] = sum(plist) if plist else np.zeros_like(t)
    S_int = np.zeros_like(t)
    for sv in range(3, 12): S_int += S_eq[sv] << (11 - sv)

    # Check the 4 rows of S_int + eq(5, 6)!
    r1 = sum((1 - (zb(1) ^ zb(j))) << (10 - j) for j in range(2, 11))  # 9 bits: sv=3..11
    r2 = sum((1 - (zb(2) ^ zb(j))) << (9 - j) for j in range(3, 10))   # 7 bits: sv=5..11
    r3 = sum((1 - (zb(3) ^ zb(j))) << (8 - j) for j in range(4, 9))    # 5 bits: sv=7..11
    r4 = sum((1 - (zb(4) ^ zb(j))) << (7 - j) for j in range(5, 8))    # 3 bits: sv=9..11
    eq56 = 1 - (zb(5) ^ zb(6))
    assert np.array_equal(r1 + r2 + r3 + r4 + eq56, S_int)

    p12, p13, p14, p15 = pairs[12], pairs[13], pairs[14], pairs[15]
    s12a, c12a = fa(p12[0], p12[1], p12[2])
    s12b, c12b = fa(s12a, p12[3], p12[4])
    s13a, c13a = fa(p13[0], p13[1], p13[2])
    s13b, c13b = fa(p13[3], p13[4], p13[5])
    s123, m123 = fa(s12b, c13a, c13b)
    s14a, c14a = fa(p14[0], p14[1], p14[2])
    s14b, c14b = fa(s14a, p14[3], p14[4])
    s15a, c15a = fa(p15[0], p15[1], p15[2])
    s15b, c15b = p15[3] ^ p15[4], p15[3] & p15[4]

    # Exact Q_rem in [0, 30]
    Q_rem = 8 * s123 + 4 * (s13a + s13b + c14a + c14b) + 2 * (s14b + c15a + c15b) + (s15a + s15b)
    q16_raw = 48 * (S_int + c12a + c12b + m123) + 3 * Q_rem
    q16_0 = int(q16_raw[half])
    print(f"q16_0 = {q16_0} = 48 * {q16_0 // 48} + {q16_0 % 48} (3 * {q16_0 // 48} = {3*(q16_0//48)} == {(3*(q16_0//48))%512} mod 512)", flush=True)
    q16_s15 = q16_raw - q16_0

    A = (mag >> 10) & 1; Bb = (mag >> 9) & 1; D_b = (mag >> 8) & 1; E = (mag >> 7) & 1; F = (mag >> 6) & 1
    ab = A & Bb; u = A ^ Bb ^ ab; ud = u & D_b; ue = u & E; ad = A & D_b; abd = ab & D_b; w = ab ^ ad ^ abd
    m5_7fix = 3 * A + 6 * ab + ud + ue + ad + 3 * abd + (w & E) + (w & F)
    m5_rem = 3 * A + ud + ue + ad - 3 * abd + (w & E) + (w & F)
    assert np.array_equal(m5_7fix, 6 * (ab + abd) + m5_rem)

    hp_7fix = (q16_s15 + 8 * sgn * m5_7fix + 6) >> 4
    post_val = (3 * Q_rem + 8 * sgn * m5_rem - 3) >> 4
    # Verify exact identity mod 512!
    # 3 * (S_int + c12a + c12b + m123 + sgn*(ab + abd) - 170) + post_val == hp_7fix!
    assert np.array_equal(3 * (S_int + c12a + c12b + m123 + sgn * (ab + abd) - 170) + post_val, hp_7fix)
    print(f"EXACT IDENTITY VERIFIED! post_val in [{post_val.min()}, {post_val.max()}]", flush=True)

    # Now mod 512: 3 * (-170) = -510 == +2 (mod 512)!
    # So hp_7fix == 3 * (S_int + c12a + c12b + m123 + sgn*(ab + abd)) + (post_val + 2) (mod 512)!
    # Let pv2 = post_val + 2 in [-1, +10]!
    # Shift pv2 + 3 in [+2, +13] (Wait: pv2 + 3 = 3*Q_post + R_post -> subtract 1 from A!)
    # Check: Q_post = (pv2 + 3) // 3 in [0, 4], R_post = (pv2 + 3) % 3 in [0, 2]!
    # Wait: what if we use pv2 + 1 -> NO, shift by a multiple of 3!
    # If we shift pv2 by +3: pv2 + 3 in [2, 13] -> Q_post = (pv2 + 3) // 3 in [0, 4] (3 bits!), subtract 1 from A!
    # Wait: what about pv2 in [-1, +10]:
    #   If pv2 == -1: Q_post = -1, R_post = 2 -> Q_post in [-1, +3], R_post in [0, 2]!
    # Check the EXACT range of `r4 + sgn*(ab + abd) + (pv2 // 3)` (NO extra constant!)!
    Qp_raw = (post_val + 2) // 3  # in [-1, +3]
    Rp_raw = (post_val + 2) % 3   # in [0, 2]
    assert np.array_equal((3 * (S_int + c12a + c12b + m123 + sgn * (ab + abd) + Qp_raw) + Rp_raw) & 511, hp_7fix & 511)
    comb = r4 + sgn * (ab + abd) + Qp_raw
    print(f"  Qp_raw in [{Qp_raw.min()}, {Qp_raw.max()}], Rp_raw in [{Rp_raw.min()}, {Rp_raw.max()}]", flush=True)
    print(f"  r4 + sgn*(ab+abd) + Qp_raw in [{comb.min()}, {comb.max()}]!!", flush=True)

    # Check if comb + 4 in [0, 15]?!
    print(f"  comb + 3 in [{(comb+3).min()}, {(comb+3).max()}] -> fits in 4 bits? {(comb+3).min() >= 0 and (comb+3).max() <= 15}", flush=True)
    # Wait: check `comb + 2` or `r4 + Qp_raw + (ab^s) + (abd^s) - 2*s`!
    # Notice `sgn*(ab + abd) = (ab ^ s) + (abd ^ s) - 2*s`!
    # Wait: what if `r4 + (ab^s) + (abd^s) + Qp_raw - 2*s + 3` is in `[0, 15]`?!
    # Adding `+3` to `r4` means subtracting `3` from `A` (`3*(-3) = -9` -> wait: `-3 = +509 = 0b111111101` in `Row 4`'s `src`!).
    # Wait: if `comb_u = comb + 4` is in `[0, 15]`:
    #   `comb = comb_u - 4 = comb_u + 508 (mod 512) = comb_u + 0b111111100`!
    #   Wait: `comb_u` is 4 bits (`0..15`), and `508 = 0b111111100` has bits `2..8` = `1`!
    #   Even cleaner: `comb_u - 16 = comb_u + 0b111110000` (bits 4..8 = `ONE`!!)!
    #   NO CARRY BETWEEN `comb_u` (bits 0..3) AND `0b111110000` (bits 4..8)!!
    #   WAIT A SECOND!! CHECK THAT!!
    #   If we shift `comb` by `+16`? No, `comb` is in `[-3, +12]` -> `comb + 4 in [1, 16]` or `comb + 3 in [0, 15]`!
    #   If `comb + 3 in [0, 15]`, then `comb = (comb + 3) - 3`! Wait: `-3` is NOT a multiple of 16, it's `-16 + 13`!
    #   Wait: `comb + 16 - 16`: if `comb + 3 in [0, 15]`, then `comb + 16 in [13, 28]` (5 bits).
    #   To avoid ANY overlap with bits `0..3`, we want `comb + 16` in `[0, 31]` (5 bits) -> wait: `comb + 16` has bits 4..8 = `ONE` except bit 4 = `comb_5[4] ^ 1`!!
    #   HOLD EVERYTHING!! CHECK THAT IDENTITY!!
    #   For ANY integer `x` in `[-16, +15]` (5-bit two's complement, `x_u = x & 31` has sign bit `x4 = (x < 0)`):
    #     - `x = (x & 15) + 16 * (-x4) = (x & 15) + (0b111110000 if x4 else 0)`!
    #     - Wait: if we ONLY have `x in [-3, +12]` -> `x + 4 in [1, 16]` or `x + 3 in [0, 15]`:
    #     - What about shifting **`A` by `-3` in `Row 1`?** No, `Row 1` is `9` bits!
    #     - What about **`Row 3`** (`r3` is 5 bits `0..31`, bits `5..8` are EMPTY!!)?
    #       In `Row 3`: `src = [r3[0], r3[1], r3[2], r3[3], r3[4], ONE, ONE, ONE, ONE]` adds `r3 - 32 (mod 512)` FOR `0.00 T`!!
    #       AND `32 = 16 + 16`! Wait: if `Row 3` adds `-32`, and `Row 4` adds `comb + 32`? No, `comb + 32` is 6 bits!
    #       What about **`Row 2`** (7 bits -> bits 7, 8 EMPTY -> `-128` for `0.00 T`!), **`Row 3`** (5 bits -> `-32`!), **`Row 4`** (bits 4..8 EMPTY -> `-16`!)!
    #       Wait: we ALREADY have `-170` = `3 * (-170) = +2 (mod 512)`!
    #       Check `3 * (-170 + 16) = 3 * (-154) = -462 == +50 (mod 512)` — wait: `512 - 16 = 496`!
    #       If `Row 4` adds `src = [u0, u1, u2, u3, ONE, ONE, ONE, ONE, ONE]` (`u - 16` where `u in [0, 15]` is 4 bits!!),
    #       then `u = comb + 16`? No, `comb` max is `+12`, so `comb + 16` goes up to `28` (> 15)!
    #       Aha! With `u` = 5 bits (`[u0, u1, u2, u3, u4, ONE, ONE, ONE, ONE]` = `u - 32`? No, `u4` is bit 4!),
    #       if `comb` is in `[-3, +12]` -> `comb + 16` is in `[13, 28]` (`5` bits `[u0..u4]`) and `src = [u0, u1, u2, u3, u4, ONE, ONE, ONE, ONE]` adds `(comb + 16) + 480 = comb + 496 = comb - 16`... wait: `u` has bit 4, so `u + 0b111100000 = u - 32`, NOT `u - 16`!
    #       Wait: `comb + 16` has `u4 = 1` when `comb >= 0` (`comb + 16 >= 16`) and `u4 = 0` when `comb < 0` (`comb + 16 < 16`)!
    #       SO `u4 == ~sign(comb)`!! And `comb = (comb & 15) + 0b111110000 * sign(comb)` — THAT'S LITERALLY STANDARD 5-BIT TWO'S COMPLEMENT (`[c0, c1, c2, c3, sn, sn, sn, sn, sn]`)!!
    #       Wait: even better!! Look at `3 * (S_int + ... - 170) + post_val` WITHOUT `Qp_raw` going negative!!
    #       Why did `Qp_raw` go to `-1`?! ONLY because `post_val + 2` had min `-1`!!
    #       What if we ALSO check `s15_m5_ex` AND check what `Q_post, R_post` look like when we shift `A` by **`-16`** in `Row 4` (`src[4..8] = ONE`)?!
    #       Wait: if `Row 4` adds `u - 16` (`src = [u0, u1, u2, u3, ONE, ONE, ONE, ONE, ONE]`, ONLY **4** variable wires `u0..u3`!!),
    #       then we added `-16` to `A`, which adds `3 * (-16) = -48` to `3*A`!
    #       No, we want `+16` in `comb` to match `-16` in `A`, which means `u = comb + 16` (range `13..28`, needs 5 bits)!
    #       Wait: why not shift `comb` by `+3`? Because `3` is NOT a power of 2 — WAIT: `comb + 3` is in `[0, 15]` (4 bits!), AND how do you subtract `3` from `A` for `0.00 T`?!
    #       SUBTRACT `3` FROM **`L_in` BEFORE `DIV3`? NO!**
    #       SUBTRACT `9` FROM `3*A`? NO!
    #       WAIT A SECOND!! **CAN YOU PUT `-3` INTO `Row 2` OR `Row 3`?**
    #       NO, `Row 2` is bits `0..6` (busy on bits 0,1)!
    #       **OH!! WAIT A SECOND!!** `512 - 3 = 509`! What is `3 * 170 = 510` -> `3 * (-170) = +2`!
    #       What is `3 * (-171) = -513 == -1 (mod 512)`!
    #       What is `3 * (-171 + 171)` = `0`! Wait: **`170` WAS ALREADY `S_int[0]`**!
    #       We want `A_new = A_0 + S_int + c12a + c12b + m123 + sgn*(ab+abd) + Qp_raw`!
    #       Just shift `Qp_raw` by **`+1`**: `Qp1 = Qp_raw + 1 in [0, 4]` (ALWAYS `>= 0`!), and subtract **`3`** from `3*A` -> Wait: subtracting `3` from `3*A` is subtracting `1` from `A` (`-1 = 511`)!
    #       OR even simpler: check **`comb_pos = r4 + sgn*(ab + abd) + Qp_raw`**! Why was `comb.min()` negative? Let's print the EXACT values of `t` where `comb < 0`!
    neg_ix = np.where(comb < 0)[0]
    print(f"  count(comb < 0) = {len(neg_ix)} / 4096 (min={comb.min()}, max={comb.max()})", flush=True)
    if len(neg_ix) > 0:
        for idx in neg_ix[:8]:
            print(f"    t={t[idx]}: r4={r4[idx]} s={s[idx]} ab={ab[idx]} abd={abd[idx]} Qp={Qp_raw[idx]} comb={comb[idx]}", flush=True)

    # ALSO CHECK `comb2 = r4 + (ab ^ s) + (abd ^ s) + Qp_raw` (moving `-2*s` into Row 2/3 or bit 1!)
    # Wait: `-2*s` is `-2` when `s=1` and `0` when `s=0`!
    # Even simpler: check `r4_s = r4 + sgn*(ab+abd) + Qp_raw` -> it's ONLY in `[-3, +12]` -> wait: check how many bits `r4_s` is!
    # If `comb in [-2, +12]`, `comb + 2 in [0, 14]`! Wait: how can we subtract `2` from `A` in `0.00 T`?!
    # **OH!! LOOK AT `DIV3_mtop(L[0..6])`!!**
    # In `DIV3_mtop`, we start with `A[0..6] = L[0..6]`, `A[7] = 0`, `A[8] = 0`, and compute `A = 3^-1 * L (mod 512)`.
    # What if we initialize **`A[7..8]` (which start `|0, 0>`!)** BEFORE `DIV3_mtop`?!
    # - `A_init = L + 128*b7 + 256*b8` -> `3^-1 * A_init = 3^-1 * L + 3^-1 * (128*b7 + 256*b8) (mod 512)`!!
    # - Compute `3^-1 * 128 (mod 512)` and `3^-1 * 256 (mod 512)`!!
    #   * `3 * 384 = 1152 == 128 (mod 512)` -> `3^-1 * 128 = 384 = -128 (mod 512)`!
    #   * `3 * 256 = 768 == 256 (mod 512)` -> `3^-1 * 256 = 256`!
    # Wait: those are multiples of 128! What about **AFTER `MUL3_plus_r` (`3*A + R`)**?!
    # Look at `DIV3_mtop`: `A[7], A[8]` start `0` -> adding `k` to `A` adds `3k` to `3*A`!
    # Look at `L_in`: we CANNOT change `L_in` before `DIV3` because `L_in` is arbitrary `0..127`!
    # Wait: how many bits is `comb` if we DON'T merge `r4` with `sgn*(ab+abd)+Qp_raw`, vs if we DO merge them?
    # Let's check: `r1` (9 bits), `r2` (7 bits), `r3` (5 bits), `r4` (3 bits) -> `4` rows!
    # Wait: **`emit_add_mtop` WITH `src = [c0, c1, c2, c3, sn, sn, sn, sn, sn]`** ALREADY TAKES ONLY **5** WIRES (`c0..c3, sn`)?
    # NO! `sn` is `comb < 0`, which is ONLY 1 wire! Wait: if `c0, c1, c2, c3, sn` are 5 wires, we have 5 free wires -> 0 free wires left for `NW.fwd`!
    # **UNLESS `comb >= 0` ALWAYS (4 WIRES `[c0, c1, c2, c3]`, 1 FREE WIRE FOR `NW.fwd`!)** — OR we check if `comb` is ONLY `< 0` when `s = 1`, so `sn = ...`!
    # WAIT A SECOND!! CHECK `r3` (`5` bits) + `sgn*(ab + abd) + Qp_raw`? NO, `r3` is 5 bits -> `r3 + ...` is 6 bits!
    # **OH!! WAIT A SECOND!!** Look at **`post_val`** WITHOUT moving `6*(ab + abd)` vs WITH moving `3*ab` ONLY!!
    # Look! What if we move ONLY `6*ab` (or `6*(ab + abd)`) into `A` as:
    #   `sgn * (ab + abd) = (ab ^ s) + (abd ^ s) - 2*s`
    #   where **`(ab ^ s)` goes into Row 4**, **`(abd ^ s)` goes into Row 3**, and **`-2*s` goes into `Row 1`**?
    #   NO! `Row 1` has `9` bits `mag[2..10]`! What is `mag[2..10] - 2*s`? Still 9 bits!
    #   WAIT: **`3 * (-2*s) = -6*s`**, which can STAY INSIDE `post_val`!!
    #   WAIT A SECOND!! CHECK THAT!!
    #   `3 * (ab ^ s + abd ^ s) - 6*s` -> `-6*s` is JUST `-6` when `s = 1` and `0` when `s = 0`!
    #   When `s = 1`: `post_val` is `((3*Q_rem + 8*(-m5_rem) - 3) >> 4)` -> adding `-6` makes it `-9..+2` (range `12`!).
    #   When `s = 0`: `post_val` is `((3*Q_rem + 8*(+m5_rem) - 3) >> 4)` -> range `0..+8`!
    #   Even simpler!! What if **`(ab ^ s)` and `(abd ^ s)` are ALWAYS `>= 0`** (`in {0, 1}`), AND we shift `post_val` so `Qp >= 0` ALWAYS?!
    #   Wait: check `s_adj = (post_val + 2 - 6*s)`!!
    s_adj = post_val + 2 - 6 * s
    print(f"  s_adj = post_val + 2 - 6*s in [{s_adj.min()}, {s_adj.max()}]", flush=True)

    # Check BOTH `s15_m5_7fix` AND `s15_m5_ex` with simple `post_full = (3*Q_rem + 8*sgn*m5 - 3) >> 4 + 2`!
    top5 = mag >> 6
    m5_ex = np.minimum(17, np.rint(20.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64))[top5]
    for nm, m5 in [("m5_7fix", m5_7fix), ("m5_ex", m5_ex)]:
        pf = ((3 * Q_rem + 8 * sgn * m5 - 3) >> 4) + 2
        print(f"  {nm:8s}: post_full (mod512 offset incl) in [{pf.min()}, {pf.max()}] (span={pf.max()-pf.min()})", flush=True)

    # Check exact pebble-<=5 SAT synthesis for L = 7 RECOVER(c1) on `s15_m5_7fix` AND `s15_m5_ex` simultaneously!
    print("\n=== CHECKING L = 7 RECOVER(c1) (SIMULTANEOUSLY VALID FOR BOTH s15_m5_7fix AND s15_m5_ex) ===", flush=True)
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 127
    hp_ex = (q16_s15 + 8 * sgn * m5_ex + 6) >> 4
    valid5 = np.ones((32, 16), dtype=bool)
    for hp in (hp_7fix, hp_ex):
        h = hp[To + half]; H = P + h
        reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
        S = Lin[reach] + h[reach]; C = S >> L; Lo = S & 127
        Tn = To[reach] + C; mn = np.where(Tn < 0, ~Tn, Tn)
        c0 = C & 1; c1 = (C >> 1) & 1
        a5 = mn >> 6; b3 = ((Lo >> 5) & 1) + 2 * ((Lo >> 6) & 1) + 4 * c0
        for r in range(16):
            ok = (((r - b3) >> 3) & 1) == c1
            valid5[a5[~ok], r] = False
    print(f"  Joint valid5 rows: {int(np.sum(np.any(valid5, axis=1)))}/32 (mean valid={valid5.sum(1).mean():.2f})", flush=True)

    # Check if a 7-AND solution with `g0, g1, g2` degree-2 (only inputs a4..a0!) exists -> PEBBLE <= 4!!
    # Wait: let's test the EXISTING 7-AND solution from check_l6_pop_sat.py first on BOTH!
    a5_t = np.arange(32, dtype=np.int64)
    a4 = (a5_t >> 4) & 1; a3 = (a5_t >> 3) & 1; a2 = (a5_t >> 2) & 1; a1 = (a5_t >> 1) & 1; a0 = a5_t & 1
    g0 = (a4 ^ a3 ^ a0) & (1 ^ a2 ^ a1 ^ a0)
    g1 = (1 ^ a0 ^ g0) & (1 ^ a4 ^ a3 ^ a1 ^ a0)
    g2 = (1 ^ a3) & (a4 ^ a3 ^ a2 ^ g1)
    g3 = (1 ^ a2 ^ g2) & (a4 ^ a1 ^ g0 ^ g2)
    g4 = (1 ^ a4 ^ a2 ^ g1 ^ g3) & (a4 ^ a3 ^ a0 ^ g1)
    g5 = (a4 ^ a1 ^ g4) & (1 ^ a2 ^ a1 ^ g0 ^ g2 ^ g4)
    g6 = (1 ^ a3 ^ g5) & (a4 ^ a3 ^ a1 ^ g1 ^ g2 ^ g3)
    q0 = a4 ^ a2 ^ a1 ^ g1 ^ g3 ^ g6
    q1 = a3 ^ a2 ^ g1 ^ g2 ^ g4
    q2 = 1 ^ a4 ^ a3 ^ a2 ^ g0 ^ g5 ^ g6
    q3 = a3 ^ a1 ^ g3 ^ g6
    qv = q0 + 2 * q1 + 4 * q2 + 8 * q3
    print(f"  Existing 7-AND q3 valid on BOTH? {all(valid5[i, qv[i]] for i in range(32))}", flush=True)


if __name__ == "__main__":
    main()
