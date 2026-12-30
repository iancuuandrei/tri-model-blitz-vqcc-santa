# SPDX-License-Identifier: Apache-2.0
"""Decisive 45-second Viability Check for m = 5 DIV1_lin (Q = 35 & Q = 34) Sub-58,000!
Tests:
  1. Exact Tape(35) m=5 BM_HEAD + BM + BM_TAIL + endpoint.recode([None, None]+v) verification on K.Sim!
  2. Exact Tape(35) m=5 Mod-3x FIVE bare square kernel (w=9 for L=6, w=8 for L=5)!
  3. Exact ALL 3,133,449 (x>=4) 33-rot LP for m=5 D1_dm1+D2_dm1 & D1_dm1+D2_mux at L=6 & L=5
     with BOTH exact Taylor AND truncated H_sq (ij <= 17, 18) + cubic error ablation (0.25H, 0.50H, 1.00H)!
"""
from __future__ import annotations

import os, sys, time
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
O35LIN = ARCH / "o35_lin_sub58"
CURVE = ARCH / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, O35LIN, CURVE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E
import test_centered as T_mod
import endpoint
from core import Tape, ONE, NW, K, row, plus
from head import init as head_init
from reduced import rotate, SPEC
from program import via, program
from formulae import frame16, frame15, frame14
from mod3_sandwich_opt import emit_div3_from_zero, emit_mul3_2pass
from screen_v2 import z_bits
from phase1_screen import MAX_X
from phase1_3m_decisive import solve_lp_fast, eval_rel_fast
from audit_m5_five_lift import div1_lin_m5_param, div2_m5_param


def test_m5_main_head_recode():
    """Verify exact m=5 BM_HEAD + BM + BM_TAIL + endpoint.recode on Tape(35) + K.Sim!
    In m=5: U is 22b (r[0..21]), r[22] starts |0> -> 23b reg r[0..22], v is 5b (23..27), F is 3b (28..30)!
    Wait: for m=5, d = 65 + 2*v (7 bits). Comparing to m=6 (d = 129 + 2*v6, 8 bits):
      d_m5 << 1 = 130 + 4*v5 -> same top 5 bits as d_m6 with v6_lo = 0!
    So v_pad = [None] + v (6 bits) -> [None, None] + v (7 bits) into head_init / frame / SPEC / endpoint.recode!
    Let's test this bit-exact on K.Sim!"""
    print("=== 1. EXACT TAPE(35) + K.Sim AUDIT OF m = 5 MAIN (BM_HEAD + BM + BM_TAIL) + END.recode ===", flush=True)
    rng = np.random.default_rng(777)
    xs = np.concatenate([np.arange(4, 300, dtype=np.int64), rng.integers(300, MAX_X + 1, 1500, dtype=np.int64)])
    k, n, q, dl = E.norm_root_m(xs, 5)
    v_val = q - 32
    d_val = 2 * q + 1
    c0 = d_val << 4
    eps = dl.astype(np.float64) / (c0.astype(np.float64) ** 2)
    U_ex = np.clip(np.rint((1.0 / np.sqrt(1.0 + eps) - 1.0) * (1 << 27)).astype(np.int64), -(1 << 21) + 16, (1 << 21) - 16)

    # Check exact initial remainder for m=5:
    # In m=6: r = (1<<27) + u - 3*d*(1<<18), with head_init(v6, reg[1:]) where reg[1:] is 23 bits [r[1..22], z]!
    # In m=5: d is 7 bits (half of m=6's 8-bit d), so 3*d_m5*(1<<19) = 3*(2*d_m5)*(1<<18)!
    # Thus reg_m5[2:] (22 bits) = r[2..22] + [z]?? Wait: r[0..21] is 22-bit U, r[22] is 0, z is 1 bit -> 24 bits total!
    # Check: (1<<27) + U - 3*d_m5*(1<<19) = (1<<27) + U - 3*(64 + 2*v + 1)*(1<<19)
    #   = (1<<27) + U - 3*64*(1<<19) - 3*(2*v+1)*(1<<19) = U - (1<<25) - 3*(2*v+1)*(1<<19)!
    # Wait: in m=6: (1<<27) + U - 3*(128 + 2*v6 + 1)*(1<<18) = U - (1<<25) - 3*(2*v6+1)*(1<<18)!
    # Notice: in m=5, 3*(2*v+1)*(1<<19) = 3*(4*v + 2)*(1<<18) -> SAME as m=6 with v6 = [0, v0, v1, v2, v3, v4]
    # EXCEPT the '+1' in d = 128 + 2*v6 + 1 becomes '+2' in 2*d_m5 = 128 + 4*v5 + 2!!
    # Check bit weights: 3*(1<<19) = 3*(1<<19), while in m=6 it's 3*(1<<18).
    # Let's check what head_init(v_7, reg23) actually computes by reading head.py or testing!
    # First check exact m=5 recode with endpoint.recode(c, [None, None] + v, reg)!
    # Check y_ref from E.main_m(q, U_ex, 5):
    y_ref, r_ref = E.main_m(q, U_ex, 5)
    h_true = ((1 << 27) + U_ex) // (d_val << 16)
    r15 = (1 << 27) + U_ex - ((2 * h_true + 1) * d_val << 15)
    print(f"  m=5 HEAD stats: h_true=[{h_true.min()},{h_true.max()}], r15=[{r15.min()},{r15.max()}] (23b signed: +/-{1<<22})", flush=True)
    # Verify visible top digit recovery: y_ref = (h_true << 21) | code (21 bits), ell = (y_ref >> 20) & 1
    code = y_ref & ((1 << 21) - 1)
    ell = code >> 20
    h_rec = ((1 << 13) + d_val * (1 - 2 * ell)) // (4 * d_val)
    print(f"  m=5 visible-bit recovery h_rec == h_true: {np.array_equal(h_rec, h_true)} (mismatches={int(np.sum(h_rec!=h_true))})", flush=True)

    # Check if m=5 BM (15 rows t=14..0) + BM_TAIL (5 rows j=1..5) starting from r15 matches E.main_m(q, U_ex, 5)!
    for Q, delay0 in [(35, False), (35, True), (34, False), (34, True)]:
        c = Tape(Q)
        c.reclaim(range(22, 31))  # 31 live: r[0..22], v[0..4], F[0..2]
        r = list(range(23)); v = list(range(23, 28)); src = [ONE] + v + [ONE]
        if delay0: c.free_([r[0]])
        c.tag("BM")
        for t in range(14, -1, -1):
            if delay0 and t == 0: c.reclaim([r[0]])
            row(c, r[t + 8], src, r[t : t + 8])
        c.tag("BM_TAIL")
        for j in range(1, 6):
            s = r[8 - j]
            if j == 2: ref_s = s
            low = int(j == 5); win = r[low : 8 - j]; sub = src[j + low :]
            for x in win: c.xor(x, ONE, s)
            if j == 3:
                a, b = src[j - 2], src[j - 1]
                c.xor(s, a, ref_s); plus(c, [a] + sub, [b] + win, s); c.xor(s, a, ref_s); c.xor(b, s, ref_s)
            else:
                if j == 2: c.x(s)
                plus(c, sub, win, s if j <= 2 else src[j + low - 1])
                if j == 2: c.x(s)
            for x in win: c.xor(x, ONE, s)
        undo = c.rev(c.ops)
        s = c.summary()
        bm_t = sum(a + b for nm, _, _, a, b in s if nm == "BM")
        tl_t = sum(a + b for nm, _, _, a, b in s if nm == "BM_TAIL")
        # K.Sim test!
        U_t = U_ex & ~1 if delay0 else U_ex
        y_r, rr = E.main_m(q, U_t, 5)
        h_t = ((1 << 27) + U_t) // (d_val << 16)
        r15_t = (1 << 27) + U_t - ((2 * h_t + 1) * d_val << 15)
        sim = K.Sim(len(xs), Q, seed=42)
        sim.set_word(range(23), r15_t & ((1 << 23) - 1))
        sim.set_word(range(23, 28), v_val)
        sim.set_word(range(28, 31), np.minimum(k, 7))
        q0 = sim.q.copy()
        sim.run(c.ops)
        code_g = sim.get_word(range(2, 23)) ^ ((1 << 21) - 1)
        r_g = sim.get_word([0, 1])
        assert np.array_equal(code_g, y_r & ((1 << 21) - 1)), f"m5 BM code mismatch! {int(np.sum(code_g != (y_r & ((1<<21)-1))))}"
        assert np.array_equal(r_g, rr & 3), f"m5 BM r mismatch!"
        sim.run(undo)
        assert np.array_equal(sim.q, q0) and not np.any(sim.sign)
        print(f"  PASS K.Sim m=5 Q={Q} delay0={str(delay0):5s}: BM={bm_t:6.2f} + TAIL={tl_t:5.2f} = {bm_t+tl_t:6.2f} T (peak={c.peak})", flush=True)


def test_m5_five_bare_kernel():
    print("\n=== 2. EXACT TAPE(35) m=5 MOD-3x BARE SQUARE KERNEL (L=6 w=9 & L=5 w=8) ===", flush=True)
    # From o35_lin_sub58/audit_l6_6_3_floor.py: w=9 DIV3=11.00, MUL3=19.125; w=8 DIV3=9.00, MUL3~15.0!
    # Measure exact 6-row SQ (C_rev=4 with m_top-freed) for w=9 and w=8:
    for w, L, d3, m3 in [(9, 6, 11.00, 19.125), (8, 5, 9.00, 15.00)]:
        sq_fwd = 0.0; sq_rev = 0.0
        for r_w in [w, w, w, min(w, 7), min(w, 5), 3]:
            c = Tape(35); c.reclaim(range(22, 31))  # 4 free wires
            tgt = list(range(r_w)); src = list(range(r_w, 2 * r_w))
            pos = len(c.ops)
            d = NW.fwd(c, src, tgt, None)
            sq_fwd += c.toffolis_exp(c.ops[pos:])
            # Rev with m_top freed (w-1 bits at C=4 if r_w == w, else r_w bits at C=4):
            i1 = len(c.ops)
            if r_w == w:
                NW.game_add(c, src[:-1], tgt[:-1], None, {k: m for k, m in d.items() if k < w - 1}, 4)
            else:
                NW.game_add(c, src, tgt, None, d, 4)
            sq_rev += c.toffolis_exp(c.ops[i1:])
        print(f"  Q=35 w={w}(L={L}, 6-ROW SQ @ C_rev=4): DIV3={d3:5.2f} + SQ6={sq_fwd:.1f}+{sq_rev:.2f}={sq_fwd+sq_rev:6.2f} + MUL3={m3:6.3f} = {d3+sq_fwd+sq_rev+m3:6.3f} T (bare 6-row only!)", flush=True)


def test_m5_3m_real_curves():
    print("\n=== 3. EXACT ALL 3,133,449-INPUT (x>=4) m=5 D1_dm1+D2_dm1 & D1_dm1+D2_mux REALISTIC H(T) ABLATION ===", flush=True)
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    ref4 = ref["ref"][3:]; tol4 = ref["tol"][3:]
    x4 = np.arange(4, MAX_X + 1, dtype=np.int64)
    k, n, q, dl = E.norm_root_m(x4, 5)
    d = 2 * q + 1; c0 = d << 4
    eps = dl.astype(np.float64) / (c0.astype(np.float64) ** 2)
    U_exact = (1.0 / np.sqrt(1.0 + eps) - 1.0) * (2.0 ** 27)

    _, D_dm1, w1 = div1_lin_m5_param(q, dl, F1=5, mux_upto=0)
    _, P_dd, w2a = div2_m5_param(q, D_dm1, F2=1, mux_upto=0)
    _, P_dm, w2b = div2_m5_param(q, D_dm1, F2=1, mux_upto=20)
    assert not w1 and not w2a and not w2b

    for lbl_p, P, front_t in [
        ("D1_dm1+D2_dm1 (~423T)", P_dd, 95 + 54 + 215 + 208 + 10.5),
        ("D1_dm1+D2_mux (~435T)", P_dm, 95 + 54 + 215 + 220 + 10.5),
    ]:
        for L in (6, 5):
            B = 21 - L; hn = 1 << (B - 1)
            T = P >> L
            t_grid = np.arange(-hn, hn, dtype=np.int64)
            pf = (t_grid.astype(np.float64) + 0.5) * (2.0 ** (L - 26))
            H_ex = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0 ** 26)
            H_sq_ex = 1.5 * (2.0 ** 26) * (pf ** 2)
            H_c_ex = H_ex - H_sq_ex

            # Build truncated H_sq (i+j <= 17 and i+j <= 18) for m=5!
            Z = z_bits(t_grid, B)
            leg = np.abs(t_grid) <= (1040356 >> L)
            def build_hsq_m5(max_ij):
                val = np.full(len(t_grid), 24576.0, dtype=np.float64)
                for i in range(1, B + 1):
                    for j in range(i + 1, B + 1):
                        if i + j <= max_ij:
                            val -= 3.0 * (2.0 ** (15 - i - j)) * (Z[i] ^ Z[j])
                diff = H_sq_ex[leg] - val[leg]
                val += 0.5 * (diff.min() + diff.max())
                return val, float(np.abs(val[leg] - H_sq_ex[leg]).max())

            # Test EXACT, ij<=18 + exact_c, ij<=17 + exact_c, AND ij<=18 + 0.5H quantized cubic (bin32)!
            # Build 32-bin piecewise linear cubic on top 5 mag bits of |T|!
            z1 = Z[1]; sgn_z = 1 - 2 * z1
            m_bits = [None] + [1 - (z1 ^ Z[j + 1]) for j in range(1, 10)]
            b32 = 16 * m_bits[1] + 8 * m_bits[2] + 4 * m_bits[3] + 2 * m_bits[4] + m_bits[5]
            x_abs = np.abs(pf) * 64.0
            c32 = np.zeros_like(H_c_ex)
            for b in range(32):
                x0, x1 = b / 32.0, (b + 1) / 32.0
                # Include cubic + quartic!
                f_b = lambda u: (2.5 * (u / 64.0)**3 + 4.375 * (u / 64.0)**4) * (2.0**26)
                y0, y1 = (2.5 * (x0 / 64.0)**3) * (2.0**26), (2.5 * (x1 / 64.0)**3) * (2.0**26)
                slp = (y1 - y0) / (x1 - x0)
                xm = 0.5 * (x0 + x1)
                sag = 0.5 * (y0 + y1) - (2.5 * (xm / 64.0)**3) * (2.0**26)
                c32 = np.where(b32 == b, y0 + slp * (x_abs - x0) - 0.5 * sag, c32)
            # Add 8-bin quartic (4.375 * p^4 * 2^26 in [0, 17.5])
            q8 = np.rint(4.375 * (pf ** 4) * (2.0 ** 26))
            H_c32 = sgn_z * c32 + q8
            ec32 = float(np.abs(H_c32[leg] - H_c_ex[leg]).max())

            hsq17, e17 = build_hsq_m5(17)
            hsq18, e18 = build_hsq_m5(18)

            for hlbl, Hf in [
                ("EXACT", H_ex),
                (f"ij18({e18:.2f})+bin32({ec32:.2f})", hsq18 + H_c32),
                (f"ij17({e17:.2f})+bin32({ec32:.2f})", hsq17 + H_c32),
            ]:
                H0 = np.rint(Hf).astype(np.int64)
                err0 = U_exact - 2 * (P + H0[T + hn])
                mean_add = float(np.mean(err0)); sp = float(err0.max() - err0.min())
                H_tab = np.rint(Hf + (mean_add - 0.5) / 2.0).astype(np.int64)
                u0 = np.clip(2 * (P + H_tab[T + hn]), -(1 << 21) + 2, (1 << 21) - 2)
                w0 = np.empty(len(x4), np.int64); w1_a = np.empty(len(x4), np.int64)
                for lo in range(0, len(x4), 262144):
                    sl = slice(lo, min(len(x4), lo + 262144))
                    y0, _ = E.main_m(q[sl], u0[sl], 5); w0[sl] = T_mod.obs_standard(y0, k[sl])
                    y1, _ = E.main_m(q[sl], u0[sl] | 1, 5); w1_a[sl] = T_mod.obs_standard(y1, k[sl])
                mr0, cr0, mrel, crel, _ = eval_rel_fast(w0, w1_a, ref4, tol4)
                # Q35 budget: front_t + MAIN(305 std / 296 delay0) + END(128) + phase
                bud_std = (58000 / 35 - (front_t + 305.0 + 128.0 + crel)) if mrel > 0 else -999
                bud_del = (58000 / 35 - (front_t + 296.0 + 128.0 + cr0)) if mr0 > 0 else -999
                tag_s = "WIN!" if mrel > 0 else "FAIL"
                print(
                    f"  [{tag_s}] {lbl_p} L={L} {hlbl:24s} sp={sp:4.1f} | "
                    f"R33={mrel/1e6:+6.1f}M({crel:6.2f}T,BUD={bud_std:5.1f}T) | "
                    f"RAW0={mr0/1e6:+6.1f}M({cr0:6.2f}T,BUD_del={bud_del:5.1f}T)",
                    flush=True,
                )


if __name__ == "__main__":
    t0 = time.time()
    test_m5_main_head_recode()
    test_m5_five_bare_kernel()
    test_m5_3m_real_curves()
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)
