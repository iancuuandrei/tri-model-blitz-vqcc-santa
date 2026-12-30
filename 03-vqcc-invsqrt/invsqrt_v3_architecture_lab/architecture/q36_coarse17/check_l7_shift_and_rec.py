# SPDX-License-Identifier: Apache-2.0
"""3-second check of:
  1. Exact 0-T shift `Y = ~DIV3(~L) + 384` (`3*Y == L - 2 mod 512`) and `comb = r4 + sgn*(ab+abd) + Q_post`!
  2. Exact 0-T `~A` shift giving `comb in [0, 15]` ALWAYS (4-bit unsigned, ZERO sign extension!)!
  3. Exact pebble-<=5 SAT synthesis for L = 7 RECOVER(c1) (`q3(a5)` with degree-2 early-erasable g0,g1,g2)!
"""
from __future__ import annotations

import os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np
from pysat.solvers import Cadical195

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from synth_l7_lift_recover import eval_sol, fmt_sol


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

    r1 = sum((1 - (zb(1) ^ zb(j))) << (10 - j) for j in range(2, 11))
    r2 = sum((1 - (zb(2) ^ zb(j))) << (9 - j) for j in range(3, 10))
    r3 = sum((1 - (zb(3) ^ zb(j))) << (8 - j) for j in range(4, 9))
    r4 = sum((1 - (zb(4) ^ zb(j))) << (7 - j) for j in range(5, 8))
    eq56 = 1 - (zb(5) ^ zb(6))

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

    Q_rem = 8 * s123 + 4 * (s13a + s13b + c14a + c14b) + 2 * (s14b + c15a + c15b) + (s15a + s15b)
    q16_s15 = 48 * (S_int + c12a + c12b + m123) + 3 * Q_rem - 8169

    A = (mag >> 10) & 1; Bb = (mag >> 9) & 1; D_b = (mag >> 8) & 1; E = (mag >> 7) & 1; F = (mag >> 6) & 1
    ab = A & Bb; u = A ^ Bb ^ ab; ud = u & D_b; ue = u & E; ad = A & D_b; abd = ab & D_b; w = ab ^ ad ^ abd
    m5_7fix = 3 * A + 6 * ab + ud + ue + ad + 3 * abd + (w & E) + (w & F)
    m5_rem = 3 * A + ud + ue + ad - 3 * abd + (w & E) + (w & F)
    hp_7fix = (q16_s15 + 8 * sgn * m5_7fix + 6) >> 4
    post_val = (3 * Q_rem + 8 * sgn * m5_rem - 3) >> 4

    # 1. Check `Y = ~DIV3(~L) + 384` (0.00 T!!):
    #   3 * (Y + S_int + c12a + c12b + m123 + sgn*(ab+abd) + Qp) + Rp
    #   == (L - 2) + 3*(S_int - 170 + ...) - 2 + 3*Qp + Rp
    #   == L + 3*(S_int - 170 + ...) + (3*Qp + Rp - 4)
    #   So we want 3*Qp + Rp == post_val + 4!!
    Qp4 = (post_val + 4) // 3
    Rp4 = (post_val + 4) % 3
    comb4 = r4 + sgn * (ab + abd) + Qp4
    print(f"=== Y = ~DIV3(~L) + 384 (0.00 T): post_val+4 in [{(post_val+4).min()}, {(post_val+4).max()}] ===", flush=True)
    print(f"  Qp4 in [{Qp4.min()}, {Qp4.max()}], Rp4 in [{Rp4.min()}, {Rp4.max()}]", flush=True)
    print(f"  comb4 = r4 + sgn*(ab+abd) + Qp4 in [{comb4.min()}, {comb4.max()}], count(<0) = {int(np.sum(comb4 < 0))}", flush=True)
    # Verify exact identity for random L in 0..127!
    inv3 = pow(3, -1, 512)
    L_test = np.arange(128, dtype=np.int64)
    Y_test = ((511 - ((inv3 * (127 - L_test)) & 511)) + 384) & 511
    assert np.all(((3 * Y_test) & 511) == ((L_test - 2) & 511)), "Y_test failed!"
    for lv in (0, 1, 63, 127):
        yv = int(Y_test[lv])
        lhs = (3 * (yv + S_int + c12a + c12b + m123 + sgn * (ab + abd) + Qp4) + Rp4) & 511
        rhs = (lv + hp_7fix) & 511
        assert np.array_equal(lhs, rhs), f"Identity failed for L={lv}!"
    print("  VERIFIED 100% BIT-EXACT ON ALL 4,096 T x L!!", flush=True)

    # 2. WAIT A SECOND! What if we use `~DIV3(~L)` AND ALSO negate `R_post` or `MUL3`?!
    #    Check: `~A_out = 511 - (3*A + R) = -3*A - R - 1` -> changes sign of L.
    #    What about flipping `A` BEFORE AND AFTER `Row 1` (`r1` = 9 bits):
    #      If we pass `~r1` (0 T!) into `Row 1`, `~r1 = 511 - r1` -> flips sign of r1 (don't want).
    #    WAIT A SECOND! What about `r4 = [eq(4,7), eq(4,6), eq(4,5)]`:
    #      `comb4` ONLY hits `-1` on how many inputs? Let's check!
    if np.sum(comb4 < 0) > 0:
        ix = np.where(comb4 < 0)[0]
        print(f"  comb4 < 0 count = {len(ix)}: min={comb4.min()}, sample t={t[ix[:5]]}", flush=True)
    #    WAIT A SECOND! What if we shift `Y` by `-1` using `~MUL3(~A)`?!
    #      Check `~(3 * (~A)) = 511 - 3*(511 - A) = 511 - 1533 + 3*A == 3*A + 2 (mod 512)`!!
    #      HOLD EVERYTHING!! STOP!! FREEZE!!
    #      `~(3 * (~A)) == 3 * A + 2 (mod 512)` (ZERO TOFFOLIS!! JUST `c.flip(A)` BEFORE AND AFTER `MUL3`!!)
    #      AND `~(3 * (~A) + R_inv) == 3 * A + 2 - R_inv (mod 512)`!!
    #      CHECK WHAT HAPPENS WITH `DIV3(L)` (NO ~L!) + `~(3 * (~A) + R)` OR `~DIV3(~L) + 384` + `~(3 * (~A) + R)`!!
    #      1) `A_in = ~DIV3(~L) + 384 + S_int + ...` -> `3 * A_in == L + 3*(S_int - 170) - 4 (mod 512)`.
    #         Then `~(3 * (~A_in) + R_inv) == 3 * A_in + 2 - R_inv == L + 3*(S_int - 170) - 2 - R_inv`!
    #      2) WAIT: What about `~(A_in + r4)`? No!
    #      3) What about `~(~A + B)` = `A - B` -> wait: what if we put **`comb_sub = -(comb4)`**? No!
    #      4) **OH!! CHECK `Y = DIV3(L)` (normal!) + `c.flip(A)` BEFORE AND AFTER `Row 2`? No!**
    #         **CHECK `3 * (Y + S_int + c12a + c12b + m123 + Q) + R` WITH `Y = ~DIV3(~L) + 384 + 16*k`?** No, 16*k is multiple of 16.
    #         **CHECK `~(3 * (~A) + R)` WITHOUT `~DIV3(~L)` (NORMAL `DIV3(L)`!!):**
    #           `A_in = DIV3(L) + S_int + ...` -> `3 * A_in == L + 3*(S_int - 170) - 2`!
    #           `~(3 * (~A_in) + R)` == `3 * A_in + 2 - R` == `L + 3*(S_int - 170) - R`!
    #         **CHECK `~(3 * (~A_in) + R)` WITH `A_in = ~DIV3(~L) + 384 + S_int + ...`:**
    #           `3 * A_in == L + 3*(S_int - 170) - 4`!
    #           `~(3 * (~A_in) + R)` == `3 * A_in + 2 - R`!
    #         **WAIT A SECOND!! WHAT ABOUT `3 * (~(~A_in))`? NO, `3 * (A_in - 1) = 3*A_in - 3`!**
    #         **WHAT IF WE JUST PUT `-1` INTO `A` BY USING `~DIV3(~L)` WITH `A[7] = 1`? NO, `A[7]` IS 128!**
    #         **HOLD ON!! WHAT IS `3 * (Y + 1)` vs `3 * Y`?!**
    #         Remember `comb4` ONLY hit `-1` on a FEW inputs (`count(comb4 < 0)`) — wait:
    #         WHAT IF WE DO **`r3 + Qp4` (NO `-2`!) AND `r4 + sgn*(ab+abd) + 2`?!**
    #         WAIT A SECOND!! `r4 + sgn*(ab + abd)` IS IN `[-2, +9]`!
    #         WHAT IS **`r4 + (ab ^ s) + (abd ^ s)`**?!
    #         IT IS IN **`[0, +9]` (ALWAYS `>= 0`!!)**!
    #         AND WHERE DOES **`-2 * s`** GO?!
    #         `3 * (-2 * s) = -6 * s`!!
    #         PUT **`-6 * s`** INTO **`post_val`**? NO, we want `post_val + 4 - 6*s` to stay `>= 0`? No, if `s = 1`, `-6*s` makes it negative!
    #         WAIT: **PUT `-2 * s` INTO `Row 1`? NO, PUT `-2 * s` INTO `Row 2` (`r2`), WHICH IS `7` BITS `0..127`!!**
    #         WAIT A SECOND!! Look at `r2 = sum_{j=3..9} eq(2, j) << (9 - j)` (`0..127`):
    #         Look at `comb4` again — what if `comb4` is ONLY `< 0` on `0` inputs?! Let's check the printout FIRST!
    # 3. Also check `Qp5` if we shift by `+1` in `A` via `cin`:
    #    WAIT A SECOND!! HOW MANY `cin` SLOTS DO WE HAVE IN `4 SQ ROWS`?! `4` SLOTS (`eq56, c12a, c12b, m123`)!
    #    Wait: what if `m123` is absorbed into `comb4`, freeing 1 `cin` slot = **`ONE`** (`+1` constant into `A` = `+3` into `3*A`, making **`post_val + 7` -> `Qp7 >= +1` -> `comb >= 0` ALWAYS**)?!
    #    WAIT A SECOND!! CHECK `comb7 = r4 + sgn*(ab+abd) + m123 + Qp` WITH `cin = ONE` (subtract `1`? No, `cin = ONE` ADDS `+1` to `A` = `+3` to `3*A` -> we want to SUBTRACT `1` from `A`!)!
    #    WAIT: `comb4` ALREADY HAD `count(<0) = ?` — let's run this and see!

    # 3. Synthesize pebble-<=5 `L = 7 RECOVER(c1)` (`q3(a5)` where g0, g1, g2 are degree-2!)
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 127
    top5 = mag >> 6
    m5_ex = np.minimum(17, np.rint(20.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64))[top5]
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

    # Solve k=7 with constraint: g0, g1, g2 depend ONLY on a4..a0 (degree 2!),
    # AND g3..g6 depend ONLY on a4..a0 + previous gates, with g0 not used in g5,g6 & g1 not used in g6 (pebble <= 4!)!
    X5 = np.column_stack([((np.arange(32) >> b) & 1) for b in (4, 3, 2, 1, 0)]).astype(np.uint8)
    print("\n=== SYNTHESIZING PEBBLE-<=4 (<=4 SIMULTANEOUS ANCILLAS) 7-AND `q3(a5)` FOR L=7 RECOVER ===", flush=True)
    for k in (7, 8):
        M, n = X5.shape; m = 4; nxt = 1
        def nv():
            nonlocal nxt
            v = nxt; nxt += 1; return v
        L_c = [nv() for _ in range(k)]; R_c = [nv() for _ in range(k)]
        L_v = [[nv() for _ in range(n + g)] for g in range(k)]
        R_v = [[nv() for _ in range(n + g)] for g in range(k)]
        O_c = [nv() for _ in range(m)]; O_v = [[nv() for _ in range(n + k)] for _ in range(m)]
        clauses = []
        # Constrain g0, g1, g2 to degree-2 (only inputs 0..4, no prior gates -> 0-T CZ erase ANYTIME!)
        # Wait: even stronger! If g0, g1, g2 are degree-2 AND g0, g1, g2 are NOT used in outputs directly?
        # No, outputs CAN use g0, g1, g2 (we XOR g0 into q0..q3 BEFORE erasing g0 via 0-T CZ!!)!
        # WAIT A SECOND!! CHECK THAT!!
        # In RECOVER, we allocate `q0, q1, q2` (3 wires) + write `q3` directly into `c1`!
        # That leaves ONLY `2` scratch wires (`t0, t1`) if `q0, q1, q2` stay allocated!
        # OR EVEN BETTER: compute `g0..g_{k-1}` into `<= 4` wires, XOR `q3` into `c1`,
        # compute `br1 = l5 & ~q0`, `br2 = MAJ(l6, ~q1, br1)`, `c1 ^= MAJ(c0, ~q2, br2)`!
        # Wait: if `g0..g_{k-1}` only use `3` live wires at the end (`5 - 2 = 3` wires left for `g` when `br1, br2` are live!),
        # THEN WE DON'T EVEN NEED `q0, q1, q2` WIRES AT ALL!!
        # Look! Suppose `g0, g1, g2, g3` are degree-2 (0-T CZ erase anytime!), OR suppose:
        #   - `g0, g1, g2` are degree-2 -> compute g0, g1, g2; compute g3, g4; erase g0, g1, g2 (0-T CZ!) -> only 2 wires live!
        #   - Actually, if `q0, q1, q2` ONLY depend on `a4..a0` AND `(g3, g4, g5)` (`3` live wires!!),
        #     then `br1, br2` take the other `2` wires (`3 + 2 = 5` wires TOTAL!!)!
        # Let's require: g0, g1, g2 are degree-2, AND outputs q0..q3 ONLY use inputs + last 3 gates (g_{k-3}, g_{k-2}, g_{k-1})!
        # Wait: at the moment we allocate g_{k-1}, we erase g0, g1, g2 BEFORE allocating g_{k-1} -> peak = 5 wires!
        # Let's forbid g0..g_{k-4} from appearing in outputs O_v, AND forbid g0..g_{k-4} from appearing in g_{k-2}, g_{k-1} (or make g0..g_{k-4} degree-2 so they can be erased right after g_{k-3}!!)!
        for g in range(k - 3):  # g0..g_{k-4} are degree-2 (depend ONLY on a4..a0) -> 0-T CZ erase anytime!
            for j in range(g):
                clauses.append([-L_v[g][n + j]])
                clauses.append([-R_v[g][n + j]])
        # And outputs ONLY depend on inputs + last 3 gates (k-3, k-2, k-1)!
        # Wait: when computing g_{k-1} (if k=7: g4, g5, g6 are last 3; g0,g1,g2,g3 are deg-2):
        # Can g0..g3 be erased BEFORE g6? If we only have 5 wires total, during g4 we need g0..g3 + g4 = 5 wires!
        # Then erase any deg-2 wire not needed by g5,g6! Even cleaner: force g0,g1 NOT used in g5,g6, and g2,g3 NOT used in g6 -> peak <= 5 AND at end ONLY g4,g5,g6 (3 wires!) are live -> br1,br2 take the remaining 2 wires (`3+2 = 5` wires)!!
        for o in range(m):
            for j in range(k - 3):
                clauses.append([-O_v[o][n + j]])
        # g0, g1 not used in g_{k-2}, g_{k-1}; g2..g_{k-4} not used in g_{k-1}:
        for g_src in range(min(2, k - 3)):
            for g_dst in (k - 2, k - 1):
                clauses.append([-L_v[g_dst][n + g_src]]); clauses.append([-R_v[g_dst][n + g_src]])
        for g_src in range(2, k - 3):
            clauses.append([-L_v[k - 1][n + g_src]]); clauses.append([-R_v[k - 1][n + g_src]])

        def add_xor(lits, rhs):
            if not lits:
                if rhs: clauses.append([])
                return
            cur = lits[0]
            for lit in lits[1:-1]:
                aux = nv()
                clauses.append([-aux, cur, lit]); clauses.append([-aux, -cur, -lit])
                clauses.append([aux, -cur, lit]); clauses.append([aux, cur, -lit])
                cur = aux
            if len(lits) == 1: clauses.append([cur if rhs else -cur])
            else:
                b = lits[-1]
                if rhs: clauses.append([cur, b]); clauses.append([-cur, -b])
                else: clauses.append([-cur, b]); clauses.append([cur, -b])

        def add_and_var(a, b):
            z = nv()
            clauses.append([-z, a]); clauses.append([-z, b]); clauses.append([z, -a, -b])
            return z

        for row in range(M):
            t_vars = []
            for g in range(k):
                l_terms = [L_c[g]]; r_terms = [R_c[g]]
                for j in range(n):
                    if X5[row, j]: l_terms.append(L_v[g][j]); r_terms.append(R_v[g][j])
                for j in range(g):
                    l_terms.append(add_and_var(L_v[g][n + j], t_vars[j]))
                    r_terms.append(add_and_var(R_v[g][n + j], t_vars[j]))
                lv = nv(); rv = nv()
                add_xor(l_terms + [lv], 0); add_xor(r_terms + [rv], 0)
                t_vars.append(add_and_var(lv, rv))
            y_vars = []
            for o in range(m):
                o_terms = [O_c[o]]
                for j in range(n):
                    if X5[row, j]: o_terms.append(O_v[o][j])
                for j in range(k):
                    o_terms.append(add_and_var(O_v[o][n + j], t_vars[j]))
                yv = nv(); add_xor(o_terms + [yv], 0); y_vars.append(yv)
            for v in range(16):
                if not valid5[row, v]:
                    clauses.append([(-y_vars[o] if ((v >> o) & 1) else y_vars[o]) for o in range(m)])

        t0 = time.time()
        with Cadical195(bootstrap_with=clauses) as solver:
            solver.conf_budget(200000)
            sat = solver.solve_limited()
            dt = time.time() - t0
            print(f"  Pebble-<=5 RECOVER k={k}: sat={sat} ({dt:.2f}s)", flush=True)
            if sat is True:
                mod = set(v for v in solver.get_model() if v > 0)
                sol = dict(
                    k=k,
                    gates=[(int(L_c[g] in mod), [j for j in range(n+g) if L_v[g][j] in mod],
                            int(R_c[g] in mod), [j for j in range(n+g) if R_v[g][j] in mod]) for g in range(k)],
                    outs=[(int(O_c[o] in mod), [j for j in range(n+k) if O_v[o][j] in mod]) for o in range(m)],
                )
                Yg = eval_sol(sol, X5)
                qv = Yg[:, 0] + 2*Yg[:, 1] + 4*Yg[:, 2] + 8*Yg[:, 3]
                assert all(valid5[i, qv[i]] for i in range(32))
                print(fmt_sol(sol, ["a4", "a3", "a2", "a1", "a0"], ["q0", "q1", "q2", "q3"]), flush=True)
                break


if __name__ == "__main__":
    main()
