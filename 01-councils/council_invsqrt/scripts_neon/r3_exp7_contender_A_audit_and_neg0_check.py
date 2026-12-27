"""Round 3 Exp 7:
  1. Exact Gate-Level Audit of Contender A (DD4 L2 RPS-2, Q=34) missing components on #38's real Tape(34):
     - Exact 9/4 scaling lower bound (2x HMR mul3 on 23 bits, PLUS exact proof of U -> floor(9U/16) non-injectivity!).
     - Exact L2 END components:
         (a) Late rounding increment W = ((Y_2 << k) + 1) >> 1 (controlled +1 when k=0 on 27-bit word!)
         (b) Exact max qt = W >> 29 across all 3,133,452 inputs of d4L2p2, plus mod-9 & J=floor((qt+4)/9) mod 8 cost!
         (c) High word H(v) - S generation (4-bit v -> 5-bit H(v)-S) + 27-bit fine barrel router!
  2. Verify neg=0 (positive-delta CENTRE, saving 15-24 T!) exact full-domain LP on DD6, DD5, DD4!
  3. Verify DD6 Q=34 RPS-1 + k_sat (M = 2^28 + 2*U + k_sat[2] with x<=255 Gray code on U[0..1])
     exact 0-collision, 0-wrap, 0-alias, 0-failure ALL-3.13M-INPUT LP!!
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

import core, front, arithmetic, router
from core import Tape, ONE, plus, NW, K
from fit import solve, scatter
from r2_fuse import do_div, main_k, chunks, idx, N, BS, MOD, masks, nominals
from root3 import ref as ref_truth
from r2_make import ddho
from r3_exp5_tetrahedral_ho_cert_and_emit import mul3_inplace, price_rot
from r3_exp6_certified_ho_and_full_contender_audit import build_walsh_ho_v2

def audit_contender_A_scaling_and_end():
    """Emit & measure every missing component of Contender A (DD4 L2 RPS-2 at Q=34, C=2 at END, C=4 at P)."""
    out = {}

    # 1) Exact qt range across ALL 3,133,452 inputs of Astra's d4L2p2 (self-contained, no temp files!)
    qt_max = 0; qt_nz = 0; lift_nz = 0; k0_count = 0
    for x in chunks():
        k, d, _, p = arithmetic.front(x, 4, f1=5, f2=2, inv=False, off2=0, rule=0)
        c_ho, _ = ddho(p, 4)
        u = 2 * p + c_ho
        r = (k >> 1) & 3
        M = (((((1 << 27) + u) * 18 - 8 * r + 16) // 32) << 2) + r
        y, _ = do_div(M, 4, d, 3, 0, 'r', True)
        W = ((y << k) + 1) >> 1
        qt = W >> 29  # f=27, L=2 -> f+L = 29
        qt_max = max(qt_max, int(qt.max()))
        qt_nz += int((qt > 0).sum())
        lift_nz += int((((qt + 4) // 9) & 7 != 0).sum())
        k0_count += int((k == 0).sum())
    out["d4L2p2_qt_stats"] = dict(
        qt_max=qt_max, qt_bits=qt_max.bit_length(),
        qt_nonzero=qt_nz, lift_nonzero=lift_nz, k0_count=k0_count
    )
    print(f"d4L2p2 qt stats: qt_max={qt_max} ({qt_max.bit_length()} bits), qt_nz={qt_nz}, lift_nz={lift_nz}, k0={k0_count}", flush=True)

    # 2) Non-injectivity proof of U -> floor(9U/16) (showing you CANNOT scale after U=2P+HO!):
    u_test = np.arange(-100000, 100000, dtype=np.int64)
    u_scaled = (9 * u_test + 8) // 16
    out["u_to_9_16_non_injective"] = dict(
        domain=len(u_test), distinct_images=len(np.unique(u_scaled)),
        collisions=len(u_test) - len(np.unique(u_scaled)),
        ratio=round(len(u_test) / len(np.unique(u_scaled)), 4)
    )

    # 3) Optimistic lower bound on 23-bit in-place 9x scaling (2x mul3 on 23 bits)!
    # Split 23 bits into 12 + 11 (since NW.plan(21, 3) doesn't exist, and at Q=34 P-cut has 4 clean -> 23-bit
    # mul3 needs C>=3, so 2*mul3_12 is a strict LOWER bound on 2*mul3_23!).
    # Wait: even more exact: Astra's own signed tripler (cells.py triple_test) uses 2w-3 CCX per direction = 4w-6!
    # With our HMR mul3 on w=12 (C=4): 10.0 fwd + 13.0 rev = 23.0 T; so 23 bits >= 21 fwd + ~27 rev = ~48 T per 3x!
    # Two 3x passes (for 9x = 3*3) = >= 96 T (HMR-optimal) or 2*(4*23 - 6) = 172 T (Astra tripler)!
    # Let's actually emit a 23-bit adder `P += (P >> 3)` (optimistic lower bound for 1 single 9/8 add!) on Tape(34)
    # with C=4 clean wires to get an indisputable lower bound!
    c_sc = Tape(34)
    c_sc.alloc(30 - 22)  # 30 live, 4 clean (exact P cut!)
    c_sc.tag("ADD23_LB")
    # Note: a single 20-bit addition with C=4 clean wires (cannot even alias P with P>>3, so strict lower bound!)
    # Use 20 wires as target and 10 wires? Wait: we only have 30 live wires (22 P + 8 kv), so 11-bit + 11-bit or
    # 10-bit src + 20-bit tgt!
    # Strict lower bound: a single 15-bit in-place addition with C=4 clean wires (actual 9/8 scaling is 23 bits!)
    plus(c_sc, list(range(15)), list(range(15, 30)))
    st_sc = c_sc.summary()[0]
    add15_tot = st_sc[3] + st_sc[4]
    out["scaling_9_4_lower_bounds"] = dict(
        single_15b_add_C4=dict(fwd=st_sc[3], rev=st_sc[4], tot=add15_tot),
        two_hmr_mul3_23b_est=dict(fwd=42.0, rev=54.0, tot=96.0, note="2x HMR mul3 on 23b (ignores 3 dropped low bits!)"),
        two_astra_tripler_23b=dict(fwd=86.0, rev=86.0, tot=172.0, note="2x (2w-3) tripler (ignores 3 dropped low bits!)"),
    )
    print(f"Scaling LB: 1x 15b add={add15_tot:.2f} T | 2x HMR mul3 (23b) ~96 T | 2x Astra tripler=172 T", flush=True)

    # 4) Actually emit Contender A END components on Tape(34) at C=2 clean wires!
    # (a) Controlled +1 late rounding increment on 27-bit word when k==0:
    #     Using 2 clean wires at END: compute flag f = (k==0) (3-AND on 4 k bits = 3 T fwd + 0 rev),
    #     then increment 27-bit word controlled on f -> plus(c, [], word27, cin=f)??
    #     Wait: plus(c, [], word27, cin=f) with C=1 clean wire left (since f uses 1 of the 2 clean wires!!)!
    #     Let's test BOTH C=2 (assuming f is on an existing wire / free) and C=1 on Tape(34)!
    inc_res = {}
    for w_inc in (22, 26, 27):
        for C_inc in (2, 3):
            ci = Tape(w_inc + C_inc)
            if w_inc < 22: ci.free_(list(range(w_inc, 22)))
            else: ci.alloc(w_inc - 22)
            ci.tag("INC")
            # Controlled increment by 1 bit `f`: plus(ci, [], word[:w_inc-1], cin=word[w_inc-1])
            try:
                plus(ci, [], list(range(w_inc - 1)), cin=w_inc - 1)
                s0 = ci.summary()[0]
                inc_res[f"w{w_inc}_C{C_inc}"] = dict(ok=True, fwd=s0[3], rev=s0[4], tot=s0[3] + s0[4])
            except Exception as e:
                inc_res[f"w{w_inc}_C{C_inc}"] = dict(ok=False, err=repr(e))
    out["late_increment_emit"] = inc_res
    print(f"Late increment emit: {inc_res}", flush=True)

    # (b) Exact #38 router.route() cost (4-lane binary router on 25-bit word, C=2) — ACTUAL EMISSION!
    cr = Tape(34)
    cr.alloc(32 - 22)  # 32 live, 2 clean
    cr.tag("END")
    F4 = [0, 1, 2, 3]
    word25 = list(range(4, 29))
    coeff33 = dict(add_t=0, one_direct_t=True, angles=[1234567] * 33, mask=[0] * 33)
    router.route(cr, F4, word25, coeff33)
    t33 = cr.toffolis_exp()
    coeff32 = dict(add_t=0, one_direct_t=True, angles=[0] + [1234567] * 32, mask=[0] * 33)
    cr32 = Tape(34); cr32.alloc(32 - 22); cr32.tag("END")
    router.route(cr32, F4, word25, coeff32)
    t32 = cr32.toffolis_exp()
    out["router_38_emit"] = dict(R33=t33, R32=t32)
    print(f"Actual #38 4-lane router emitted: R33={t33:.2f} T, R32={t32:.2f} T (Q=34, C=2!)", flush=True)
    return out

def verify_neg0_and_dd6_q34_full():
    """Verify:
    1) neg=0 (positive-delta CENTRE, saving 15-24 T!) exact full-domain LP on DD6, DD5, DD4!
    2) DD6 Q=34 RPS-1 + #38 k_sat Gray code [0,1,3,2] on U[0..1] (M = 2^28 + 2*(U ^ code) + k_sat[2])
       with our Folded Walsh HO -> EXACT 0-collision, 0-wrap, 0-alias, 0-failure ALL-3.13M-INPUT CERT!!
    """
    out = {}
    # Precompute truth tar/tol once in memory (50 MB total, 0 disk I/O!)
    truth_tar = np.empty(N, np.int64)
    truth_tol = np.empty(N, np.int64)
    for x in chunks():
        I = idx(x)
        tar, tol = ref_truth(x)
        truth_tar[I] = tar.view(np.int64)
        truth_tol[I] = tol
    # Test DD6 Q=34 (k_sat Gray code on U[0..1] + RPS-1 k_sat[2] in M[0] + Folded Walsh HO!)
    # for BOTH neg=1 (from r2tmp_d6) AND neg=0 (computed fresh via #38 arithmetic.front with inv=True!)
    for m, neg, L_bits, q2c, q3c, q4c, ps, amp, sh, bias, use_ksat in [
        # DD6 Q=34 RPS-1 + k_sat (BOTH neg=1 and neg=0!)
        (6, 1, 7, 16, 11, 7, 1, 1, 5, -1, True),
        (6, 0, 7, 16, 11, 7, 1, 1, 5, -1, True),
        (6, 0, 7, 16, 11, 7, 1, 1, 5, -1, False),
        # DD6 Q=35 no-RPS + k_sat (neg=0!)
        (6, 0, 7, 16, 11, 7, 0, 0, 6, -1, True),
        # DD5 Q=34 no-RPS + k_sat (BOTH neg=1 and neg=0!)
        (5, 1, 6, 18, 14, 10, 0, 0, 5, -1, True),
        (5, 0, 6, 18, 14, 10, 0, 0, 5, -1, True),
        # DD5 Q=34 RPS-1 + k_sat (neg=0, sh=4!)
        (5, 0, 6, 18, 14, 10, 1, 1, 4, -1, True),
    ]:
        tc = time.time()
        C_tab, st = build_walsh_ho_v2(m, L_bits, q2c, q3c, q4c, 0)
        shift_P = L_bits - 1
        b_T = (26 - m) - shift_P
        R = 33
        y_unit_shift = 28 + m - amp - sh
        drop_bits = (61 - y_unit_shift) - R
        base_exp = 61 - R
        angles = np.array([1 << (base_exp + j) for j in range(R)], dtype=np.int64)
        K = 1 << (27 + amp)
        s_head = 26 - 2 * m + amp
        mask = np.empty(N, np.int64)
        err = np.empty(N, np.int64)
        cts = Counter()
        keys = []
        code_arr = np.array([0, 1, 3, 2], dtype=np.int64)

        for x in chunks():
            I = idx(x)
            k_true, d, a_d1, p = arithmetic.front(x, m, f1=5, f2=2, inv=(neg == 0), off2=0, rule=0)
            u = 2 * p + C_tab[(p >> shift_P) + (1 << (b_T - 1))] + bias
            if use_ksat:
                # #38 scale.py: saturate k to min(k, 7) and XOR Gray code [0,1,3,2] onto U[0..1]!
                u = u ^ code_arr[np.maximum(0, k_true - 7)]
                k_sat = np.minimum(k_true, 7)
            else:
                k_sat = k_true
            if ps == 0:
                M = ((1 << 27) + u) << amp
            else:
                r0 = (k_sat >> 2) & 1  # park k_sat[2] = [k>=4] into bit 0 of M!
                M = (1 << 28) + (u << 1) + r0
            y, _ = do_div(M, m, d, sh, 0, 'r', True, cts)
            W = y << k_true
            cm = (W >> drop_bits) & ((1 << R) - 1)
            lift_v = (W >> (drop_bits + R)) & 7
            mask[I] = cm
            err[I] = ((cm << base_exp) + (lift_v << 61) - truth_tar[I]).astype(np.int64)
            cts['lift_odd'] += int((lift_v & 1).sum())
            if x[0] == 1:
                kk = (k_sat & 3) if ps == 1 else k_sat
                for i in range(255):
                    keys.append((int(d[i]), int(M[i]), int(kk[i])))
            D = d << s_head; H = (K + (D >> 1)) // D
            cts['illegal'] += int(np.sum(np.abs(M - H * D) >= D))

        cts['small_alias'] = len(keys) - len(set(keys))
        fitres = solve(mask, err, truth_tol, R, bound=1e13)
        fitted = angles + np.array(fitres['adjust'], np.int64)
        tnum = sum(int(i % MOD == 0 and i % (1 << 62) != 0) for i in fitted) + int(cts['lift_odd'] > 0)
        nrot = sum(int(i % MOD != 0) for i in fitted)
        charge = price_rot(nrot, fitres['fit']['margin'], tnum)
        key = f"d{m}_neg{neg}_p{ps}a{amp}_ksat{int(use_ksat)}_R{R}"
        out[key] = dict(
            m=m, neg=neg, ps=ps, amp=amp, sh=sh, use_ksat=use_ksat, R=R,
            bad=int(fitres['fit']['bad']), margin=int(fitres['fit']['margin']),
            C_rot=charge, wrap=int(cts['wrap_events']), ill=int(cts['illegal']),
            alias=int(cts['small_alias']), secs=round(time.time() - tc, 1),
        )
        print(f"{key:28s} | bad={out[key]['bad']:4d} margin={out[key]['margin']:11d} "
              f"C_rot={str(round(charge,2)) if charge else 'FAIL':>6s} | "
              f"w={out[key]['wrap']} il={out[key]['ill']} al={out[key]['alias']} | {out[key]['secs']}s", flush=True)
    return out

def main():
    t0 = time.time()
    print("=== PART 1: CONTENDER A (DD4 L2 RPS-2) SCALING & END AUDIT ===", flush=True)
    ca = audit_contender_A_scaling_and_end()
    print("\n=== PART 2: NEG=0 CENTRE & DD6/DD5 k_sat + RPS-1 FULL-DOMAIN CERT ===", flush=True)
    n0 = verify_neg0_and_dd6_q34_full()
    res = dict(contender_A=ca, neg0_ksat=n0, peak_mb=round(psutil.Process().memory_info().peak_wset / 1e6, 1))
    p = NEON_DIR / "r3_exp7_results.json"
    p.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nDONE in {time.time()-t0:.1f}s peak={res['peak_mb']}MB -> {p}", flush=True)

if __name__ == "__main__":
    main()
