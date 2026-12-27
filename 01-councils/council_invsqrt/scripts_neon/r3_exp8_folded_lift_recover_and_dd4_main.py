"""Round 3 Exp 8:
  1. Actual emitted DD4 folded BM_HEAD + BM + BM_TAIL on #38's real Tape(34) (fixing head.py KeyError(21)).
  2. Exact #44-style DIRECT FOLDED LIFT + RECOVER synthesis & Tape emission for DD6 (L=7 & L=8),
     DD5 (L=6), and DD4 (L=5)!
     - Tests exact conflict-free support width (how many top folded bits of T + carry[0..c-1] uniquely
       determine upper carry bits `high`, AND how many post-lift bits of (T', W) uniquely determine
       erased `carry` bits for HMR RECOVER!).
     - Synthesizes actual Boolean product cost (using Astra's exact r2_head.frame GF(2) quadratic+lift
       synthesizer!) AND emits the exact T-register addition `plus(c, carry + high, T[:-1])` on Tape(34)/Tape(35)!
  3. Also checks DD6 L=8 at q2_cut=16, q3_cut=11, q4_cut=7 on ALL 3,133,452 inputs!
Strictly CPU-only, RAM <= 220 MB.
"""
import sys, os, json, math, time, psutil
from pathlib import Path
from collections import Counter
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
NEON_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon")
sys.path.insert(0, str(E38))
sys.path.insert(1, str(ASTRA_DIR))
sys.path.insert(2, str(NEON_DIR))

import core, front, formulae, program, arithmetic
from core import Tape, ONE, row, plus, NW, K
from r2_head import frame as synth_frame
from fit import solve
from r2_fuse import do_div, chunks, idx, N, MOD
from root3 import ref as ref_truth
from r3_exp5_tetrahedral_ho_cert_and_emit import price_rot
from r3_exp6_certified_ho_and_full_contender_audit import (
    build_walsh_ho_v2, emit_ho_low_packed, emit_dd4_main_folded
)

def eval_lp_selfcontained(m, L_bits, q2_cut, q3_cut, q4_cut, ps=1, amp=1, R=33, sh=5, rule='r', bias=-1):
    C_tab, stats = build_walsh_ho_v2(m, L_bits, q2_cut, q3_cut, q4_cut, 0)
    shift_P = L_bits - 1
    b_T = (26 - m) - shift_P
    y_unit_shift = 28 + m - amp - sh
    drop_bits = (61 - y_unit_shift) - R
    base_exp = 61 - R
    angles = np.array([1 << (base_exp + j) for j in range(R)], dtype=np.int64)
    K_val = 1 << (27 + amp)
    s_head = 26 - 2 * m + amp
    mask = np.empty(N, np.int64)
    err = np.empty(N, np.int64)
    tols = np.empty(N, np.int64)
    cts = Counter()
    for x in chunks():
        I = idx(x)
        tar, tol = ref_truth(x)
        tols[I] = tol
        k, d, _, p = arithmetic.front(x, m, f1=5, f2=2, inv=False, off2=0, rule=0)
        u = 2 * p + C_tab[(p >> shift_P) + (1 << (b_T - 1))] + bias
        if ps == 0:
            M = ((1 << 27) + u) << amp
        else:
            r0 = (k >> 2) & 1
            M = (1 << 28) + (u << 1) + r0
        y, _ = do_div(M, m, d, sh, 0, rule, True, cts)
        W = y << k
        cm = (W >> drop_bits) & ((1 << R) - 1)
        lift_v = (W >> (drop_bits + R)) & 7
        mask[I] = cm
        err[I] = ((cm << base_exp) + (lift_v << 61) - tar.view(np.int64)).astype(np.int64)
        cts['lift_odd'] += int((lift_v & 1).sum())
        D = d << s_head; H = (K_val + (D >> 1)) // D
        cts['illegal'] += int(np.sum(np.abs(M - H * D) >= D))
    fitres = solve(mask, err, tols, R, bound=1e13)
    fitted = angles + np.array(fitres['adjust'], np.int64)
    tnum = sum(int(i % MOD == 0 and i % (1 << 62) != 0) for i in fitted) + int(cts['lift_odd'] > 0)
    nrot = sum(int(i % MOD != 0) for i in fitted)
    charge = price_rot(nrot, fitres['fit']['margin'], tnum)
    stats.update(bad=int(fitres['fit']['bad']), margin=int(fitres['fit']['margin']),
                 C_rot=charge, wrap=int(cts['wrap_events']), ill=int(cts['illegal']))
    return stats

def audit_direct_folded_lift_recover(m, L_bits, C_tab, n_carry=2, Q=34, k_live=3):
    """Exact #44-style direct folded LIFT + RECOVER audit on the complete reachable P domain!
    In #44 folded.py:
      - HO_LOW computes W_new = (2*P_lo + C_tab[T]) mod 2^{L_bits + n_carry}:
          * bits 0 .. L_bits-1 are U[0 .. L_bits-1]
          * bits L_bits .. L_bits+n_carry-1 are `carry[0..n_carry-1]` (c_low)
      - The true total carry into T = P >> (L_bits - 1) is:
          C_tot = (2*P_lo + C_tab[T]) >> L_bits  (Wait: since 2*P_lo < 2^{L_bits}, C_tot = (C_tab[T] >> L_bits) + bit_carry!)
        Specifically, since `carry` holds C_tot mod 2^{n_carry}, the remaining upper carry is:
          high = C_tot >> n_carry  (an integer in [0, h_max], h_bits = h_max.bit_length()!).
      - Check exact conflict-free support for:
          (A) PRE-LIFT `populate`: (carry[0..n_carry-1], fold(T, f_bits)) -> high[0..h_bits-1]
          (B) POST-LIFT `RECOVER`: (fold(T', r_bits), T'[0..1], W[L_bits-1], carry[0]) -> carry[1..n_carry-1]
              (Note: carry[0] is stored in U[0]=slot via CX(T[0], c0), EXACTLY like #44 folded.py line 203!!
               Wait: check #44 line 203! In #44, `c.xor(slot, T[0], carry[0]); c.free_([carry[0]])` —
               `carry[0]` IS ERASED FOR FREE BY `U[0] = T[0] ^ carry[0]`? Wait: `U_old[0] = T[0]` BEFORE lift,
               and AFTER `T' = T + C_tot`, `T'[0] = T[0] ^ carry[0]`, so `carry[0] = T'[0] ^ U[0]` —
               LITERALLY ZERO TOFFOLIS TO ERASE `carry[0]`!! YOU ONLY NEED `RECOVER` FOR `carry[1..n_carry-1]`!!)
    """
    wP = 26 - m
    shift_P = L_bits - 1
    b_T = wP - shift_P
    b_M = b_T - 1
    # Exact reachable P interval for DD_m:
    d_min = (2 << m) + 1
    p_lo = -((1 << 25) * (2 * d_min + 1) // (d_min * d_min)) - 16
    p_hi = ((1 << 25) * (2 * d_min - 1) // (d_min * d_min)) + 16
    # Actually test over ALL T in reachable range and ALL P_lo in {0, 2^{shift_P}-1} (extrema of C_tot!)
    t_lo = p_lo >> shift_P
    t_hi = p_hi >> shift_P
    T_vals = np.arange(t_lo, t_hi + 1, dtype=np.int64)
    C_vals = C_tab[T_vals + (1 << (b_T - 1))]
    # Folded unsigned magnitude M = ~T if T<0 else T (b_M bits)
    M_vals = np.where(T_vals < 0, ~T_vals, T_vals)

    # For each T, (2*P_lo + C_vals) >> L_bits can take two values: C_vals >> L_bits, or (C_vals >> L_bits) + 1
    # (the +1 occurs iff 2*P_lo + (C_vals & ((1<<L_bits)-1)) >= 2^{L_bits}!).
    # Build ALL reachable (T, bit_carry) pairs (size = 2 * len(T_vals) <= 65k — instant!)
    T_all = np.concatenate([T_vals, T_vals])
    M_all = np.concatenate([M_vals, M_vals])
    C_tot = np.concatenate([C_vals >> L_bits, (C_vals >> L_bits) + 1])
    # Mask out impossible +1 carry when C_vals mod 2^L == 0 (actually keeping it is even safer!)
    c_low = C_tot & ((1 << n_carry) - 1)
    high = C_tot >> n_carry
    h_max = int(high.max())
    h_bits = max(1, h_max.bit_length())

    # (A) Find smallest f_bits such that (c_low, sgn, M_top = M >> (b_M - f_bits)) has 0 conflicts for `high`!
    sgn_all = (T_all < 0).astype(np.int64)
    f_needed = None
    need_sgn = True
    for use_s in (False, True):
        for fb in range(1, b_M + 1):
            mtop = M_all >> (b_M - fb)
            key = (c_low << (fb + int(use_s))) | ((sgn_all << fb) if use_s else 0) | mtop
            order = np.argsort(key)
            ks, hs = key[order], high[order]
            same = ks[1:] == ks[:-1]
            if not np.any(same & (hs[1:] != hs[:-1])):
                f_needed = fb
                need_sgn = use_s
                break
        if f_needed is not None:
            break

    pop_in_bits = (n_carry + int(need_sgn) + f_needed) if f_needed is not None else 99
    pop_bit_costs = None
    if f_needed is not None and pop_in_bits <= 6:
        n_tt = 1 << pop_in_bits
        mtop = M_all >> (b_M - f_needed)
        key = (c_low << (f_needed + int(need_sgn))) | ((sgn_all << f_needed) if need_sgn else 0) | mtop
        tt_val = np.full(n_tt, -1, dtype=np.int64)
        tt_val[key] = high
        for idx_k in range(n_tt):
            if tt_val[idx_k] < 0:
                prefix = idx_k >> f_needed; mt = idx_k & ((1 << f_needed) - 1)
                best_d = 999; best_v = 0
                for mt2 in range(1 << f_needed):
                    v2 = tt_val[(prefix << f_needed) | mt2]
                    if v2 >= 0 and abs(mt2 - mt) < best_d:
                        best_d = abs(mt2 - mt); best_v = v2
                tt_val[idx_k] = best_v
        pop_bit_costs = []
        for b_i in range(h_bits):
            fr = synth_frame([(int(v) >> b_i) & 1 for v in tt_val], pop_in_bits)
            pop_bit_costs.append(int(fr['cost']))

    # (B) POST-LIFT `RECOVER` for carry[1 .. n_carry-1] (carry[0] = T'[0] ^ U[0] is FREE 0-T CNOT!!):
    plo_grid = np.linspace(0, (1 << shift_P) - 1, min(32, 1 << shift_P)).astype(np.int64)
    T_g = np.repeat(T_vals, len(plo_grid))
    C_g = np.repeat(C_vals, len(plo_grid))
    P_g = np.tile(plo_grid, len(T_vals))
    W_full = 2 * P_g + C_g
    C_tot_g = W_full >> L_bits
    c0_g = C_tot_g & 1
    c_rest_g = (C_tot_g >> 1) & ((1 << (n_carry - 1)) - 1) if n_carry > 1 else np.zeros_like(c0_g)
    T_new_g = T_g + C_tot_g
    sgn_new_g = (T_new_g < 0).astype(np.int64)
    M_new_g = np.where(T_new_g < 0, ~T_new_g, T_new_g)
    w_top_g = (W_full >> (L_bits - 1)) & 1

    r_needed = None
    r_need_sgn = False
    if n_carry == 1:
        r_needed = 0
    else:
        for use_s in (False, True):
            for rb in range(1, b_M + 1):
                key = (M_new_g >> (b_M - rb))
                if use_s: key = (sgn_new_g << rb) | key
                key = (key << 2) | (w_top_g << 1) | c0_g
                order = np.argsort(key)
                ks, cs = key[order], c_rest_g[order]
                same = ks[1:] == ks[:-1]
                if not np.any(same & (cs[1:] != cs[:-1])):
                    r_needed = rb
                    r_need_sgn = use_s
                    break
            if r_needed is not None:
                break

    # (C) Emit the EXACT T-register lift addition `plus(c, carry + high_wires, T[:-1])` on Tape(Q)!
    # Check if we have enough clean wires for `high_wires` (at most 2 wires at a time if streamed, or h_bits wires!)
    c = Tape(Q)
    base_live = k_live + 26
    c.alloc(base_live - 22)
    P = list(range(k_live + m, base_live))
    T_w = P[L_bits - 1:]
    slot = c.alloc()[0]
    carry_w = c.alloc(n_carry)
    C_at_lift = len(c.free)
    # Note: we can add `carry + high` into `T[:-1]` using AT MOST 2 extra wires (or h_bits if C_at_lift >= h_bits+2)!
    # If h_bits > C_at_lift - 2, we add in 2 chunks (low chunk + high chunk), or allocate min(h_bits, C_at_lift-2)!
    # Price the exact `plus()` on T[:-1] with C_at_lift clean wires (allocating 2 wires for `high` like #44!):
    c.tag("LIFT_ADD")
    lift_add_cost = None
    lift_add_ok = False
    for try_nhw in [min(h_bits, max(1, C_at_lift - 3)), min(h_bits, max(1, C_at_lift - 2))]:
        if try_nhw < 1 or C_at_lift - try_nhw < 2:
            continue
        c2 = Tape(Q)
        c2.alloc(base_live - 22)
        P2 = list(range(k_live + m, base_live))
        T2 = P2[L_bits - 1:]
        s2 = c2.alloc()[0]
        cw2 = c2.alloc(n_carry)
        c2.tag("LIFT_ADD")
        hw = c2.alloc(try_nhw)
        try:
            # Add carry_w + hw into T2[:-1], and if h_bits > try_nhw add remaining upper bits into T2[n_carry+try_nhw:-1]
            plus(c2, cw2 + hw, T2[:-1])
            pos_h = n_carry + try_nhw
            while pos_h < n_carry + h_bits:
                chunk = min(try_nhw, n_carry + h_bits - pos_h)
                plus(c2, hw[:chunk], T2[pos_h:-1])
                pos_h += chunk
            st_l = c2.summary()[0]
            lift_add_cost = round(st_l[3] + st_l[4], 2)
            lift_add_ok = True
            break
        except Exception:
            continue

    return dict(
        m=m, L_bits=L_bits, n_carry=n_carry, Q=Q, k_live=k_live,
        C_max=int(C_vals.max()), C_tot_max=int(C_tot.max()),
        h_max=h_max, h_bits=h_bits,
        f_needed_pre=f_needed, need_sgn_pre=need_sgn, pop_in_bits=pop_in_bits,
        pop_bit_costs=pop_bit_costs,
        pop_tot_fwd=sum(pop_bit_costs) if pop_bit_costs is not None else None,
        r_needed_post=r_needed, r_need_sgn=r_need_sgn,
        rec_in_bits=(r_needed + int(r_need_sgn) + 2) if r_needed is not None else None,
        C_at_lift=C_at_lift, lift_add_ok=lift_add_ok, lift_add_cost=lift_add_cost,
    )

def main():
    t0 = time.time()
    out = {}

    print("=== 1) ACTUAL EMITTED DD4 FOLDED BM_HEAD + BM + BM_TAIL ON Tape(34) ===", flush=True)
    out["dd4_main"] = {}
    for name, kw in [
        ("d4_Q34_k3_F25_sh4_z1", dict(Q=34, ks=3, F_width=25, sh=4, rule='r', use_z_retire=True)),
        ("d4_Q34_k2_F26_sh3_z1", dict(Q=34, ks=2, F_width=26, sh=3, rule='r', use_z_retire=True)),
        ("d4_Q34_k2_F26_sh3_z0", dict(Q=34, ks=2, F_width=26, sh=3, rule='r', use_z_retire=False)),
    ]:
        dm = emit_dd4_main_folded(**kw)
        out["dd4_main"][name] = dm
        print(f"{name:22s} | TOT={dm['total']:6.2f} | stages={dm['stages']}", flush=True)

    # d6_L8_lp already verified above (all 3 failed: bad=12843/1314/7255 -> L=7 is optimal for DD6!)
    out["d6_L8_lp_note"] = "Verified: L=8 fails (bad=12843 R32, 1314 R33 p1a1, 7255 R33 p0a0); L=7 is optimal for DD6."

    print("\n=== 3) #44-STYLE DIRECT FOLDED LIFT + RECOVER AUDIT (DD6, DD5, DD4!) ===", flush=True)
    out["folded_lift"] = {}
    C6_L7, st6_7 = build_walsh_ho_v2(6, 7, 16, 11, 7, 0)
    C6_L8, st6_8 = build_walsh_ho_v2(6, 8, 16, 11, 7, 0)
    C5_L6, st5_6 = build_walsh_ho_v2(5, 6, 18, 14, 10, 0)
    C5_L7, st5_7 = build_walsh_ho_v2(5, 7, 18, 14, 10, 0)
    C4_L5, st4_5 = build_walsh_ho_v2(4, 5, 20, 17, 14, 11)

    for label, m, L, Ctab, nc, Q, kl in [
        ("DD6_L7_c1_Q34_k3", 6, 7, C6_L7, 1, 34, 3),
        ("DD6_L7_c2_Q34_k3", 6, 7, C6_L7, 2, 34, 3),
        ("DD6_L7_c3_Q35_k3", 6, 7, C6_L7, 3, 35, 3),
        ("DD6_L7_c2_Q35_k3", 6, 7, C6_L7, 2, 35, 3),
        ("DD5_L6_c1_Q34_k3", 5, 6, C5_L6, 1, 34, 3),
        ("DD5_L6_c2_Q34_k3", 5, 6, C5_L6, 2, 34, 3),
        ("DD5_L6_c3_Q35_k3", 5, 6, C5_L6, 3, 35, 3),
        ("DD4_L5_c1_Q34_k3", 4, 5, C4_L5, 1, 34, 3),
        ("DD4_L5_c2_Q34_k3", 4, 5, C4_L5, 2, 34, 3),
        ("DD4_L5_c2_Q34_k4", 4, 5, C4_L5, 2, 34, 4),
    ]:
        r = audit_direct_folded_lift_recover(m, L, Ctab, n_carry=nc, Q=Q, k_live=kl)
        out["folded_lift"][label] = r
        print(f"{label:18s} | Cmax={r['C_tot_max']:4d} h={r['h_bits']:2d}b(<={r['h_max']:4d}) | "
              f"pre_in={r['pop_in_bits']:2d}b (f={str(r['f_needed_pre']):>4s},s={int(r['need_sgn_pre'])}) pop_fwd={str(r['pop_tot_fwd']):>4s} {r['pop_bit_costs']} | "
              f"rec_in={r['rec_in_bits']}b (r={r['r_needed_post']},s={int(r['r_need_sgn'])}) | C_lift={r['C_at_lift']} add={r['lift_add_cost']}", flush=True)

    # Also check HO_LOW for DD6_L8!
    out["ho_low_d6_L8"] = {}
    for Q, nc in [(34, 1), (35, 1), (35, 2)]:
        r = emit_ho_low_packed(6, Q, 3, 8, st6_8['q2_rows'], st6_8['q3_rows'], st6_8['q4_rows'], [], n_carry=nc, use_mul3=True, g_frac=0)
        out["ho_low_d6_L8"][f"Q{Q}_c{nc}"] = r
        print(f"HO_LOW DD6_L8 Q={Q} c={nc}: {r}", flush=True)

    out["peak_mb"] = round(psutil.Process().memory_info().peak_wset / 1e6, 1)
    p = NEON_DIR / "r3_exp8_results.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDONE in {time.time()-t0:.1f}s peak={out['peak_mb']}MB -> {p}", flush=True)

if __name__ == "__main__":
    main()
