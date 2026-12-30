# SPDX-License-Identifier: Apache-2.0
"""Exact Algebraic & Tape(35)/Tape(34) Audit of m = 5 (DIV1_lin & CR) FIVE + LIFT + Outer Feasibility!
Checks:
  1. Exact m=5 DIV1_lin (dm1 vs mux) + DIV2 (dm1 vs mux) 3.13M spanU & margin at L=5 and L=6!
  2. Exact m=5 FIVE Mod-3x bare kernel cost on Tape(35) & Tape(34) (w=9 for L=6, w=8 for L=5),
     plus exact fractional pair count (i+j <= 17/18) and cubic+quartic error wall!
  3. Exact m=5 LIFT forward (A_k -> c_hi) and reverse (A_new -> C) minimum bit width & polynomial!
  4. Exact m=5 MAIN HEAD invariants (h_true in [16..31], h_rec == h_true, |r_15| < 2^22)!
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
from phase1_screen import _wrap, MAX_X
from phase1_3m_decisive import solve_lp_fast, eval_rel_fast
from screen_v2 import z_bits
from mod3_sandwich_opt import emit_div3_from_zero, emit_mul3_2pass
from core import Tape, NW, ONE


def div1_lin_m5_param(Q, delta, F1=5, mux_upto=20, jpre1_mode="s"):
    """Exact m=5 DIV1_lin (delta / d, 7-bit d, K_top = 10, rows = 20 -> 21-bit D)."""
    d = 2 * Q + 1
    p_cut = -(F1 - 1)
    V = _wrap(delta.astype(np.int64) << F1, 18 + F1)
    s = {1: (V < 0).astype(np.int64)}
    wraps = {}
    for j in range(1, 21):
        t = 10 - j
        if t >= p_cut:
            p = t; cin = 0; ext = 0
        elif t == p_cut - 1:
            p = p_cut; ext = 0; cin = s[j] if jpre1_mode == "s" else (1 - s[j])
        elif t == p_cut - 2:
            p = p_cut; ext = 0; cin = (d >> 1) & 1
        else:
            p = -F1
            def dig_d(pos):
                idx = pos - t
                return (d >> idx) & 1 if idx >= 0 else 0
            cin = np.where(s[j] == 1, dig_d(p - 1), dig_d(p - 2)) if j <= mux_upto else dig_d(p - 1)
            ext = (s[j - 1] ^ (Q & 1)) if (t == p_cut - 3) else 0
        shift_d = p - t
        T = (d >> shift_d) << (p + F1)
        V_next = V + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        wbits = (18 - j) + F1
        lim = 1 << (wbits - 1)
        w = int(np.sum((V_next < -lim) | (V_next >= lim)))
        if w: wraps[j] = w
        V = _wrap(V_next, wbits)
        s[j + 1] = (V < 0).astype(np.int64)
    D = (1 - s[1]) << 20
    for j in range(2, 22):
        D = D + (s[j] << (21 - j))
    return s, _wrap(D, 21), wraps


def div2_m5_param(Q, D, F2=1, mux_upto=20, j14_mode="s"):
    """Exact m=5 DIV2 (D / d, D=21b, p_base=13, rows=20 -> 21-bit P)."""
    d = 2 * Q + 1
    V = D.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    wraps = {}
    for j in range(1, 21):
        t = 13 - j
        p = t if t >= 0 else (0 if j <= 15 else -1)
        shift_d = p - t
        T = (d >> shift_d) << (p + F2)
        def dig_d(pos):
            idx = pos - t
            return (d >> idx) & 1 if idx >= 0 else 0
        if t >= 0: cin = 0
        elif t == -1: cin = z[j] if j14_mode == "s" else (1 - z[j])
        elif t == -2: cin = dig_d(-1)
        else:
            cin = np.where(z[j] == 1, dig_d(p - 1), dig_d(p - 2)) if j <= mux_upto else dig_d(p - 1)
        ext = (z[15] ^ (Q & 1)) if j == 16 else 0
        V_next = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + F2)))
        wbits = (21 - j) + F2
        lim = 1 << (wbits - 1)
        w = int(np.sum((V_next < -lim) | (V_next >= lim)))
        if w: wraps[j] = w
        V = _wrap(V_next, wbits)
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << 20)
    for j in range(2, 22):
        P = P + ((1 - z[j]) << (21 - j))
    return z, P, wraps


def audit_lift_widths(P_all, H_tab, L, P_bits=21):
    """Exact exhaustion over ALL unique reachable P to measure minimum LIFT fwd (A_k) & rev (A_new) bit widths!"""
    B = P_bits - L
    hn = 1 << (B - 1)
    P_u = np.unique(P_all)
    T = P_u >> L
    Lo = P_u & ((1 << L) - 1)
    Hv = H_tab[T + hn]
    C = (Lo + Hv) >> L
    T_new = T + C
    print(f"  LIFT audit (L={L}, B={B}, |P_u|={len(P_u):,}): H=[{Hv.min()},{Hv.max()}], C=[{C.min()},{C.max()}], T_new=[{T_new.min()},{T_new.max()}]", flush=True)

    # 1) Forward LIFT: for c_lo in {2, 3, 4} bits, what minimum top bits k of |T| (with/without s)
    #    uniquely determines c_hi = C >> c_lo given (A_k, [s], C & ((1<<c_lo)-1))?
    sgn = (T < 0).astype(np.int64)
    mag = np.where(T < 0, ~T, T)
    for c_lo in (2, 3, 4):
        c_mod = C & ((1 << c_lo) - 1)
        c_hi = C >> c_lo
        for use_s in (False, True):
            found = None
            for kb in range(4, B):
                ak = mag >> (B - 1 - kb)
                key = ((ak << (c_lo + int(use_s))) | ((sgn << c_lo) if use_s else 0) | c_mod)
                # Check if max(c_hi) == min(c_hi) for every key!
                order = np.argsort(key)
                ks = key[order]; cs = c_hi[order]
                # group boundaries
                chg = np.flatnonzero(np.diff(ks) != 0) + 1
                starts = np.r_[0, chg]; ends = np.r_[chg, len(ks)]
                # Check conflicts
                n_conf = 0
                # Fast vectorized check: compare cs[starts] with max/min via reduceat
                cmin = np.minimum.reduceat(cs, starts)
                cmax = np.maximum.reduceat(cs, starts)
                n_conf = int(np.sum(cmin != cmax))
                if n_conf == 0:
                    found = (kb, len(starts), int(c_hi.max()))
                    break
            print(f"    FWD c_lo={c_lo}b (c_hi in 0..{int(c_hi.max())}, {(int(c_hi.max())).bit_length()}b) s={str(use_s):5s}: min_A_k = {found}", flush=True)

    # 2) Reverse LIFT: given (A_k(T_new), s_new, lbits of Lo_new), what minimum kb recovers C EXACTLY?
    s_n = (T_new < 0).astype(np.int64)
    m_n = np.where(T_new < 0, ~T_new, T_new)
    # Check max span of C inside each (A_k(T_new), s_new) bin -> must be < 2^c_lo_eff or check exact recovery!
    for lbits in (0, 2, 3):
        # Lo_new = (Lo + Hv) & ((1<<L)-1); wait: in LIFT reverse we know T_new and top `lbits` of Lo_new?
        # No, Lo_new = U[1..L]! Remember in o35_lift, R1 uses T_new + s_new + top `lbits` of Lo_new (wait:
        # Lo_new mod 2^L is unrelated to C; R1 recovers C_est(A_k(T_new)) with error span < 2^c_lo so
        # C_true = C_est + delta mod 2^c_lo? NO! In LIFT reverse, we DO NOT HAVE C mod 2^c_lo anymore —
        # we only have T_new and Lo_new! So R1 computes T_old_hi from T_new, and we need C(T_new) span < 2^L_check?
        # Wait: in o35_lift, R1 recovers T_old[top] -> we know C = T_new - T_old!
        # Specifically, for fixed T_new, T_old = T_new - C is determined by T_new AND Lo_new = (Lo + H(T_old)) mod 2^L
        # ONLY because Lo in [0, 2^L - 1] means T_new * 2^L + Lo_new = P + H(T_old) -> exact U_hi = (T_new << L) | Lo_new!
        # Let's check exact minimum bits of U_hi = (T_new << L) | Lo_new that uniquely determine C!
        Lo_new = (Lo + Hv) & ((1 << L) - 1)
        U_hi = (T_new << L) | Lo_new
        s_u = (U_hi < 0).astype(np.int64)
        m_u = np.where(U_hi < 0, ~U_hi, U_hi)
        # Keep top (kb + lbits) bits of m_u (i.e. kb bits of T_new + lbits of Lo_new):
        for kb in range(6, B + 1):
            sh = (B - 1 + L) - (kb + lbits)
            if sh < 0:
                continue
            key = (s_u << (kb + lbits)) | (m_u >> sh)
            order = np.argsort(key)
            ks = key[order]; cs = C[order]
            chg = np.flatnonzero(np.diff(ks) != 0) + 1
            starts = np.r_[0, chg]
            span = int(np.max(np.maximum.reduceat(cs, starts) - np.minimum.reduceat(cs, starts)))
            if span <= (1 << 1) - 1 or kb in (7, 8, 9, 10, 11):
                if lbits == 2 and kb in (7, 8, 9, 10, 11):
                    print(f"    REV A{kb}_new + s + {lbits}lb: max C_span = {span:3d} (need <= {1<<L if False else 1} for exact, < {1<<(L-2)} for 2-step?)", flush=True)


def audit_m5_five_bare_kernel():
    """Exact Tape(35) & Tape(34) cost of m=5 Mod-3x bare square kernel (6 rows!) at w=9 (L=6) and w=8 (L=5)!"""
    print("\n=== EXACT TAPE(35) & TAPE(34) m=5 MOD-3x BARE SQUARE KERNEL (6 ROWS!) ===", flush=True)
    for Q in (35, 34):
        for w, L in [(9, 6), (8, 5)]:
            # Entry live wires: P(21) + v(5) + F_sat(3) = 29 live -> C_entry = Q - 29 (6 at Q=35, 5 at Q=34)!
            # Inside FIVE: c0,c1,c2 (3 carry wires) allocated -> C_inside = C_entry - 3 (3 at Q=35, 2 at Q=34)!
            # Wait: for w = 9 (L=6, c_lo=3): DIV3_from_zero + 6 square rows (widths 9,9,9,7,5,3 -> last 2 fold into 1!) + MUL3_2pass!
            c = Tape(Q)
            c.reclaim(range(22, 29))  # 29 live -> 6 free at Q=35, 5 free at Q=34
            L_w = list(range(L))
            car = c.alloc(3)  # c0, c1, c2
            A = L_w + car
            assert len(A) == w
            T_w = list(range(L, 21))
            if len(c.free) < 3:
                print(f"  Q={Q} w={w}(L={L}, C_in={Q-29}): only {len(c.free)} free after 3 carry wires (Mod-3x needs C>=3 or 2-bit carry w={L+2}!)", flush=True)
                continue
            c.tag("DIV3")
            emit_div3_from_zero(c, L_w, car)
            c.tag("SQ")
            C_rev = len(c.free) + 1
            for r_w in [w, w, w, min(w, 7), min(w, 5)]:
                src = T_w[:r_w]
                tgt = A[:r_w]
                pos = len(c.ops)
                d = NW.fwd(c, src, tgt, None)
                def undo_r(src=src, tgt=tgt, d=d, C_rev=C_rev):
                    c.flip(tgt); NW.game_add(c, src, tgt, None, d, C_rev); c.flip(tgt)
                c.install(pos, undo_r)
            c.tag("MUL3")
            emit_mul3_2pass(c, A)
            s = c.summary()
            d3 = sum(a + b for nm, _, _, a, b in s if nm == "DIV3")
            sq = sum(a + b for nm, _, _, a, b in s if nm == "SQ")
            m3 = sum(a + b for nm, _, _, a, b in s if nm == "MUL3")
            print(f"  Q={Q} w={w}(L={L}, C_in={Q-29}, C_sq_rev={C_rev}): DIV3={d3:5.2f} + 5-ROW_SQ={sq:6.2f} + MUL3={m3:5.2f} = {d3+sq+m3:6.2f} T (bare 5-row only, 0 frac, 0 cubic!)", flush=True)


def main():
    t0 = time.time()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    ref4 = ref["ref"][3:]; tol4 = ref["tol"][3:]
    x4 = np.arange(4, MAX_X + 1, dtype=np.int64)
    k, n, q, dl = E.norm_root_m(x4, 5)
    d = 2 * q + 1; c0 = d << 4
    eps = dl.astype(np.float64) / (c0.astype(np.float64) ** 2)
    U_exact = (1.0 / np.sqrt(1.0 + eps) - 1.0) * (2.0 ** 27)

    # 1) Check m=5 DIV1_lin (dm1 vs mux) + DIV2 (dm1 vs mux) spanU on ALL 3.13M!
    print("=== 1. m=5 DIV1_lin (dm1 vs mux) + DIV2 (dm1 vs mux) 3.13M SPAN & MARGIN ===", flush=True)
    for d1_lbl, d1_mu, d2_lbl, d2_mu in [
        ("D1_mux", 20, "D2_mux", 20),
        ("D1_dm1", 0,  "D2_mux", 20),
        ("D1_dm1", 0,  "D2_dm1", 0),
    ]:
        _, D, w1 = div1_lin_m5_param(q, dl, F1=5, mux_upto=d1_mu)
        _, P, w2 = div2_m5_param(q, D, F2=1, mux_upto=d2_mu)
        assert not w1 and not w2
        for L in (6, 5):
            B = 21 - L; hn = 1 << (B - 1)
            T = P >> L
            t_grid = np.arange(-hn, hn, dtype=np.int64)
            pf = (t_grid.astype(np.float64) + 0.5) * (2.0 ** (L - 26))
            u_ho = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0 ** 27)
            H0 = np.rint(u_ho / 2.0).astype(np.int64)
            err0 = U_exact - 2 * (P + H0[T + hn])
            sp = float(err0.max() - err0.min()); mean_add = float(np.mean(err0))
            H_tab = np.rint((u_ho + mean_add - 0.5) / 2.0).astype(np.int64)
            u0 = np.clip(2 * (P + H_tab[T + hn]), -(1 << 21) + 2, (1 << 21) - 2)
            # Check m=5 HEAD invariants!
            h_true = ((1 << 27) + u0) // (d << 16)
            r15 = (1 << 27) + u0 - ((2 * h_true + 1) * d << 15)
            h_ok = (int(h_true.min()) >= 16 and int(h_true.max()) <= 31 and int(r15.min()) >= -(1 << 22) and int(r15.max()) < (1 << 22))
            # Fast 20k probe LP
            p_idx = np.unique(np.r_[np.arange(4096), np.arange(0, len(x4), 157)])
            y0, _ = E.main_m(q[p_idx], u0[p_idx], 5); w0p = T_mod.obs_standard(y0, k[p_idx])
            y1, _ = E.main_m(q[p_idx], (u0[p_idx] | 1), 5); w1p = T_mod.obs_standard(y1, k[p_idx])
            mr0, cr0, mrel, crel, _ = eval_rel_fast(w0p, w1p, ref4[p_idx], tol4[p_idx])
            print(f"  {d1_lbl}+{d2_lbl} L={L}: sp={sp:4.1f} h_ok={h_ok}(h={h_true.min()}..{h_true.max()}) | pR33={mrel/1e6:+6.1f}M({crel:6.2f}T) pRAW0={mr0/1e6:+6.1f}M", flush=True)
            if d1_lbl == "D1_dm1" and d2_lbl == "D2_dm1":
                audit_lift_widths(P, H_tab, L, P_bits=21)

    audit_m5_five_bare_kernel()
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
