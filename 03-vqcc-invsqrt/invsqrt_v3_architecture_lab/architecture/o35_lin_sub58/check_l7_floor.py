# SPDX-License-Identifier: Apache-2.0
"""Decisive exact Tape(35) floor & LIFT A7_new / A4 feasibility audit for Q=35 m=6 DIV1_lin (L=7 & L=6):
  1. Exact Tape(35) K.Sim-verified cost of:
       - Mod-3x sandwich at w=9, C=4 (7+2!) vs w=10, C=3 (7+3!)
       - 5 bare square rows row(5..1) at (w=9, C=4) vs (w=10, C=3)
       - Fractional i+j=14,15,16[,17] MAJ compressors
  2. Exact full-domain (all legal Ps) LIFT decodability for C in [0, 48] (L=7) and C in [0, 95] (L=6):
       - Forward A_k (T_old + C mod 2^c -> C >> c)
       - Reverse R1 A_k_new (T_new + L_out_hi + C[0] -> C[1] [, C[2]])!
  3. Exact 3.13M REL33 check of `oct8_with_q4` (0.49 H error!) + `H_sq(ij<=16/17)` on 641..664T L=7!
"""
from __future__ import annotations

import os, sys, time, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
CURVE = ARCH / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, CURVE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core
from core import Tape, ONE, NW, K, plus
import explore_short as E
import test_centered as T_mod
from screen_v2 import z_bits
from phase1_screen import eval_relaxed_m6, h_taylor_m6, MAX_X
from diagnose_err_wall import build_H_sq_trunc
from mod3_sandwich_opt import _comp_c, _erase_c, _pay_c, _xor_maj_ccx


def measure_five_sq_exact():
    """Exact Tape(35) audited cost of Mod-3x sandwich + 5 bare square rows at (7+2: w=9, C=4) and (7+3: w=10, C=3)."""
    print("=== 1. EXACT TAPE(35) AUDIT: MOD-3x SANDWICH + 5 BARE SQUARE ROWS ===", flush=True)
    # A) Measure DIV3_from_zero for (nL=7, n_pad=2 -> w=9, entry free=6 -> exit free=4!)
    c = Tape(35); c.tag("DIV3_7_2"); c.reclaim(range(22, 29))  # 6 free!
    L_w = list(range(7))
    start = len(c.ops)
    pad = [c.alloc()[0] for _ in range(2)]  # 4 free!
    A = L_w + pad  # w = 9
    debts = {}
    c.cx(A[0], A[1])
    prev = c.alloc()[0]; _comp_c(c, None, A[1], A[0], prev)
    for i in range(2, 7):
        c.cx(A[i - 1], A[i]); c.cx(prev, A[i])
        nxt = c.alloc()[0]; _comp_c(c, prev, A[i], A[i - 1], nxt)
        debts[i - 1] = c.hmr(prev); c.free_([prev]); prev = nxt
    # i=7 (A[7]=0): x7 = x6 ^ c7, c8 = x6 | c7
    c.cx(A[6], A[7]); c.cx(prev, A[7])
    c8 = c.alloc()[0]
    c.x(A[6]); c.x(prev); c.and_compute(A[6], prev, c8); c.x(prev); c.x(A[6]); c.x(c8)
    debts[6] = c.hmr(prev); c.free_([prev])
    # i=8 (A[8]=0): x8 = x7 ^ c8
    c.cx(A[7], A[8]); c.cx(c8, A[8])
    debts[7] = c.hmr(c8); c.free_([c8])
    def undo_d3_72():
        # Free=4! Recover c8 on A[8], c7 on A[7], erase & free A[8] -> Free=5!
        c.cx(A[7], A[8]); c.z(A[8], debts[7])
        c.cx(A[6], A[7]); c.z(A[7], debts[6])
        c.x(A[8]); c.x(A[6]); c.x(A[7]); c.and_erase(A[6], A[7], A[8]); c.x(A[7]); c.x(A[6])
        # Now 5 free wires, 5 carries c2..c6 -> ZERO GHOSTS!
        cw = {}; cur = None
        for i in range(1, 6):
            wi = c.alloc()[0]; _comp_c(c, cur, A[i], A[i - 1], wi); c.z(wi, debts[i]); cw[i + 1] = wi; cur = wi
        _erase_c(c, cw[6], A[6], A[5], A[7], free=True)
        for i in range(6, 1, -1):
            c.cx(A[i - 1], A[i]); c.cx(cw[i], A[i])
            _erase_c(c, None if i == 2 else cw[i - 1], A[i - 1], A[i - 2], cw[i], free=True)
        c.cx(A[0], A[1])
    c.install(start, undo_d3_72, spares=c.free[:])
    f_d3, r_d3 = c.toffolis_exp(c.ops), c.toffolis_exp(c.rev(c.ops))
    # Verify on all 128 inputs!
    xs = np.arange(128, dtype=np.int64); inv3 = pow(3, -1, 512)
    sim = K.Sim(128, 35, seed=7); sim.set_word(L_w, xs); q0 = sim.q.copy()
    sim.run(c.ops); assert np.array_equal(sim.get_word(A), (xs * inv3) & 511)
    sim.run(c.rev(c.ops)); assert np.array_equal(sim.q, q0) and not sim.sign.any()
    print(f"  PASS DIV3_from_zero (7+2, w=9, 6->4 free): fwd={f_d3:5.2f} rev={r_d3:5.2f} TOT={f_d3+r_d3:6.2f} T", flush=True)

    # B) Measure MUL3_2pass at (w=9, C=4 free!)
    c2 = Tape(35); c2.tag("MUL3_w9_C4"); c2.reclaim(range(22, 31))  # 4 free!
    A2 = list(range(9))
    s2 = len(c2.ops)
    od = {}
    def ad(k, b): od.setdefault(k, []).append(b)
    # Pass 1 (C=4): c2..c4 (HMR c2, c3 -> 2 open debts), keep c4; compute c5, c6, c7 (ALL 4 WIRES USED!);
    # update A[8] (CCX), A[7..5] (and_erase c7, c6, c5), A[4] (HMR c4 -> open debt)!
    c_cur = c2.alloc()[0]; _comp_c(c2, None, A2[1], A2[0], c_cur)
    c3 = c2.alloc()[0]; _comp_c(c2, c_cur, A2[2], A2[1], c3); ad(2, c2.hmr(c_cur)); c2.free_([c_cur])
    c4 = c2.alloc()[0]; _comp_c(c2, c3, A2[3], A2[2], c4); ad(3, c2.hmr(c3)); c2.free_([c3])
    c5 = c2.alloc()[0]; _comp_c(c2, c4, A2[4], A2[3], c5)
    c6 = c2.alloc()[0]; _comp_c(c2, c5, A2[5], A2[4], c6)
    c7 = c2.alloc()[0]; _comp_c(c2, c6, A2[6], A2[5], c7)
    c2.cx(A2[7], A2[8]); _xor_maj_ccx(c2, c7, A2[7], A2[6], A2[8])
    c2.cx(A2[6], A2[7]); c2.cx(c7, A2[7]); _erase_c(c2, c6, A2[6], A2[5], c7)
    c2.cx(A2[5], A2[6]); c2.cx(c6, A2[6]); _erase_c(c2, c5, A2[5], A2[4], c6)
    c2.cx(A2[4], A2[5]); c2.cx(c5, A2[5]); _erase_c(c2, c4, A2[4], A2[3], c5)
    c2.cx(A2[3], A2[4]); c2.cx(c4, A2[4]); ad(4, c2.hmr(c4)); c2.free_([c4])
    # Pass 2: c2, c3 (ONLY 2 WIRES!! ZERO GHOSTS!!); update A[3], A[2], A[1]!
    c2w = c2.alloc()[0]; _comp_c(c2, None, A2[1], A2[0], c2w)
    c3w = c2.alloc()[0]; _comp_c(c2, c2w, A2[2], A2[1], c3w)
    c2.cx(A2[2], A2[3]); c2.cx(c3w, A2[3]); _erase_c(c2, c2w, A2[2], A2[1], c3w)
    c2.cx(A2[1], A2[2]); c2.cx(c2w, A2[2]); _erase_c(c2, None, A2[1], A2[0], c2w)
    c2.cx(A2[0], A2[1])
    def undo_m3_c4():
        c2.cx(A2[0], A2[1])
        rg = {}
        # Keep c4, c5, c6, c7 (4 wires -> ONLY 2 ghosts g2, g3!!)!
        c_cur = c2.alloc()[0]; _comp_c(c2, None, A2[1], A2[0], c_cur)
        for b in od.get(2, []): c2.z(c_cur, b)
        kept = {}
        for i in range(2, 8):
            c2.cx(A2[i - 1], A2[i]); c2.cx(c_cur, A2[i])
            if i < 7:
                nxt = c2.alloc()[0]; _comp_c(c2, c_cur, A2[i], A2[i - 1], nxt)
                for b in od.get(i + 1, []): c2.z(nxt, b)
                if i < 4:
                    rg[i] = c2.hmr(c_cur); c2.free_([c_cur])
                else:
                    kept[i] = c_cur
                c_cur = nxt
            else:
                c2.cx(A2[7], A2[8]); _xor_maj_ccx(c2, c_cur, A2[7], A2[6], A2[8])
                kept[i] = c_cur
        for k_i in (7, 6, 5):
            _erase_c(c2, kept[k_i - 1], A2[k_i - 1], A2[k_i - 2], kept[k_i], free=True)
        rg[4] = c2.hmr(kept[4]); c2.free_([kept[4]])
        # Pay ghosts {2, 3, 4} conditionally (g4 -> compute c2, c3 (2*0.5=1.0T) + CZ g4; g3 -> c2 (1*0.25=0.25T); g2 -> 0T CZ)!
        for mg in (4, 3, 2):
            gb = rg[mg]
            c2.push_cond(gb)
            if mg == 2:
                c2.cz(A2[0], A2[1], gb)
            else:
                ws = {}
                w2 = c2.alloc()[0]; _comp_c(c2, None, A2[1], A2[0], w2); c2.z(w2, rg[2]); ws[2] = w2
                for ki in range(3, mg):
                    wk = c2.alloc()[0]; _comp_c(c2, ws[ki - 1], A2[ki - 1], A2[ki - 2], wk); c2.z(wk, rg[ki]); ws[ki] = wk
                _pay_c(c2, ws[mg - 1], A2[mg - 1], A2[mg - 2], gb)
                for ki in range(mg - 1, 2, -1):
                    _erase_c(c2, ws[ki - 1], A2[ki - 1], A2[ki - 2], ws[ki], free=True)
                _erase_c(c2, None, A2[1], A2[0], ws[2], free=True)
            c2.pop_cond()
            for lo in range(2, mg):
                c2.bit_store0(rg[lo], gb)
    c2.install(s2, undo_m3_c4)
    f_m3, r_m3 = c2.toffolis_exp(c2.ops), c2.toffolis_exp(c2.rev(c2.ops))
    xs9 = np.arange(512, dtype=np.int64)
    sim2 = K.Sim(512, 35, seed=9); sim2.set_word(A2, xs9); q0 = sim2.q.copy()
    sim2.run(c2.ops); assert np.array_equal(sim2.get_word(A2), (3 * xs9) & 511)
    sim2.run(c2.rev(c2.ops)); assert np.array_equal(sim2.q, q0) and not sim2.sign.any()
    print(f"  PASS MUL3_2pass     (7+2, w=9, C=4 free):  fwd={f_m3:5.2f} rev={r_m3:5.2f} TOT={f_m3+r_m3:6.2f} T  (SANDWICH = {f_d3+r_d3+f_m3+r_m3:.2f} T!)", flush=True)

    # C) Exact Tape(35) cost of 5 bare square rows (widths 3, 5, 7, 9, 9/10 into w-bit tgt with cin=wire) at (w=9,C=4) and (w=10,C=3)!
    for label, w, C_free, row_lens in [
        ("5-ROW SQ (7+2: w=9,  C=4)", 9,  4, [3, 5, 7, 9, 9]),
        ("5-ROW SQ (7+3: w=10, C=3)", 10, 3, [3, 5, 7, 9, 10]),
    ]:
        c3 = Tape(35); c3.tag("SQ5"); c3.reclaim(range(22, 35 - C_free))
        tgt = list(range(w)); src_pool = list(range(w, w + 11))
        tot_f = tot_r = 0.0
        for rl in row_lens:
            src = src_pool[:rl] + [None] * (w - rl)
            cin = src_pool[10]
            i0 = len(c3.ops)
            plus(c3, src, tgt, cin)
            tot_f += c3.toffolis_exp(c3.ops[i0:])
            tot_r += c3.toffolis_exp(c3.rev(c3.ops[i0:]))
        print(f"  EXACT {label}: fwd={tot_f:5.2f} rev={tot_r:6.2f} TOT={tot_f+tot_r:6.2f} T", flush=True)


def check_lift_recovery_exact():
    """Exact full-domain (all legal Ps) LIFT forward A_k AND reverse R1 (T_new -> C[1], C[2]) decodability!"""
    print("\n=== 2. EXACT FULL-DOMAIN LIFT DECODABILITY (C in [0, 48] at L=7, C in [0, 95] at L=6) ===", flush=True)
    for tag, db_nm, L in [
        ("664T_L7", "f5muxs_d2m19s", 7),
        ("649T_L7", "f5muxs_d2dm1s", 7),
        ("630T_L6", "f5dm1s_d2dm1s", 6),
    ]:
        db = np.load(HERE / f"db_{db_nm}.npy", mmap_mode="r")
        P = np.unique(db["p"].astype(np.int64))
        B = 20 - L; hn = 1 << (B - 1)
        H_tab = h_taylor_m6(L, 0) >> 1
        T = P >> L; L_in = P & ((1 << L) - 1)
        H_v = H_tab[T + hn]
        S = L_in + H_v
        L_out = S & ((1 << L) - 1)
        C = S >> L
        T_new = T + C
        mag_old = np.where(T < 0, ~T, T)
        mag_new = np.where(T_new < 0, ~T_new, T_new)
        s_old = (T < 0).astype(np.int64)
        s_new = (T_new < 0).astype(np.int64)
        print(f"  [{tag} L={L}] unique Ps={len(P):,} | C=[{C.min()},{C.max()}] | sign_flips={int(np.sum(s_old!=s_new))}", flush=True)

        # Forward: min k of mag_old determining (C >> c_bits) given (C & ((1<<c_bits)-1)) (with/without s_old)
        for cb in (2, 3):
            c_mod = C & ((1 << cb) - 1); c_hi = C >> cb
            for use_s in (False, True):
                for kb in range(3, 9):
                    top = mag_old >> (B - 1 - kb)
                    key = (top << (cb + int(use_s))) | (c_mod << int(use_s)) | (s_old if use_s else 0)
                    pairs = np.unique((key << 8) | c_hi)
                    if len(np.unique(pairs >> 8)) == len(pairs):
                        print(f"    FWD (L+{cb}) s={int(use_s)}: min_k = A{kb} (c_hi in [0,{c_hi.max()}], {len(pairs)} states)", flush=True)
                        break

        # Reverse R1: min k of mag_new + top `lb` bits of L_out + C[0] + s_new determining C[1] (and C[2])!
        c0 = C & 1; c1 = (C >> 1) & 1; c2 = (C >> 2) & 1
        for lb in (1, 2, 3):
            l_hi = L_out >> (L - lb)
            for use_s in (False, True):
                for kb in range(6, 10):
                    top = mag_new >> (B - 1 - kb)
                    key = (top << (lb + 1 + int(use_s))) | (l_hi << (1 + int(use_s))) | (c0 << int(use_s)) | (s_new if use_s else 0)
                    p1 = np.unique((key << 1) | c1)
                    if len(np.unique(p1 >> 1)) == len(p1):
                        p12 = np.unique((key << 2) | (c2 << 1) | c1)
                        c2_ok = (len(np.unique(p12 >> 2)) == len(p12))
                        print(f"    REV R1 (lbits={lb}, s={int(use_s)}): C[1] exact at A{kb}_new (C[2] also exact={c2_ok})!", flush=True)
                        break


def check_oct8_with_q4():
    """Test true `oct8_with_q4` (linear fit of 80*x^3 + 1.09375*x^4 per octant -> 0.49 H err!) + H_sq(ij<=16/17)!"""
    print("\n=== 3. EXACT 3.13M CHECK: oct8_with_q4 (0.49 H!) + H_sq(ij<=16/17) ===", flush=True)
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    ref_arr = ref["ref"]; tol = ref["tol"]

    for tag, db_nm, fT, L in [
        ("664T_L7", "f5muxs_d2m19s",   664.5, 7),
        ("649T_L7", "f5muxs_d2dm1s",   649.0, 7),
        ("646T_L7", "f5dm1_1ms_d2m19", 646.0, 7),
        ("641T_L7", "f5m17s_d2dm1s",   641.5, 7),
        ("630T_L6", "f5dm1s_d2dm1s",   630.5, 6),
    ]:
        db = np.load(HERE / f"db_{db_nm}.npy", mmap_mode="r")
        p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
        B = 20 - L; hn = 1 << (B - 1)
        t_grid = np.arange(-hn, hn, dtype=np.int64)
        Z = z_bits(t_grid, B)
        p_mid = (t_grid.astype(np.float64) + 0.5) * (1 << L)
        pf = p_mid / (2.0**26)
        H_ex = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0**26)
        leg = np.abs(t_grid) <= (520224 >> L)

        # True 8-octant linear fit of BOTH cubic + quartic (separate + and - slopes -> same 0-AND octant basis!):
        # Actually, fit symmetric cubic (80*x^3 -> 0.47H) + exact piecewise-linear quartic (1.09*x^4 -> 0.04H)!
        z1 = Z[1]; sgn_z = 1 - 2 * z1
        m_bits = [None] + [1 - (z1 ^ Z[j + 1]) for j in range(1, 11)]
        oc = 4 * m_bits[1] + 2 * m_bits[2] + m_bits[3]
        x_abs = np.abs(pf) * 128.0
        c_oct3 = np.zeros_like(H_ex); c_oct4 = np.zeros_like(H_ex)
        for o in range(8):
            x0, x1 = o / 8.0, (o + 1) / 8.0
            for fn, arr in [(lambda z: 80.0 * z**3, c_oct3), (lambda z: (35.0/32.0) * z**4, c_oct4)]:
                y0, y1 = fn(x0), fn(x1)
                slp = (y1 - y0) / (x1 - x0)
                sag = 0.5 * (y0 + y1) - fn(0.5 * (x0 + x1))
                arr[:] = np.where(oc == o, y0 + slp * (x_abs - x0) - 0.5 * sag, arr)
        H_cub_q4 = sgn_z * c_oct3 + c_oct4

        for mij in (16, 17):
            hsq, _ = build_H_sq_trunc(Z, L, mij)
            H_tab = np.rint(hsq + H_cub_q4).astype(np.int64)
            e_tot = float(np.abs(H_tab[leg] - H_ex[leg]).max())
            u = 2 * p + 2 * H_tab[(p >> L) + hn]
            ovf = int(np.sum(u > 1048574))
            u = np.minimum(u, 1048574)
            w0 = np.empty(MAX_X, np.int64); w1 = np.empty(MAX_X, np.int64)
            for lo in range(0, MAX_X, 262144):
                sl = slice(lo, min(MAX_X, lo + 262144))
                y0, _ = E.main_m(q[sl], u[sl], 6); w0[sl] = T_mod.obs_standard(y0, k[sl])
                y1, _ = E.main_m(q[sl], u[sl] | 1, 6); w1[sl] = T_mod.obs_standard(y1, k[sl])
            mr, _, mrel, ch, wx = eval_relaxed_m6(w0, w1, ref_arr, tol, n_rot=33)
            bud = 58000.0 / 35.0 - (fT + 500.50 + ch)
            tg = "WIN!" if mrel > 0 else "FAIL"
            print(f"  {tg} {tag:8s} ij<={mij} oct8+q4 (err={e_tot:.2f}H) ovf={ovf:2d} | REL33={mrel/1e6:+6.1f}M({ch:6.2f}T) | BUD={bud:6.2f}T", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    measure_five_sq_exact()
    check_lift_recovery_exact()
    check_oct8_with_q4()
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)
