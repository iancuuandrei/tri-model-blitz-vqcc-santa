# SPDX-License-Identifier: Apache-2.0
"""Decisive 20-second audit checking ALL 4 high-leverage sub-58,000 levers simultaneously:
  1. Fixed L = 6 RECOVER(c1) exact arithmetic formula & minimal AND count (1x rev ONLY!).
  2. Ultra-cheap L = 6 `FIVE` curves (NO s15! `c12+c13+c14` only, 10-AND tail + exact cubic)
     across D2_m15 (483 T), D2_m16 (485 T), D2_m17 (487 T), D2_m18 (489 T)!
  3. Pre-DIV2 FOLD_K (`D ^ code` for all 6 perms of (0,a,b) + `D - 1 ^ code` -> saves -9.50 T in DIV2 if viable!).
  4. Why L = 7 failed (-2802M) — 2-line diagnostic!
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
PAIRCOST = ARCH / "paircost"
Q36LIN = ARCH / "q36_lin_sub58"
for _p in (SKIP / "vendor", SKIP, PAIRCOST, Q36LIN, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase1_screen as ps
import phase1_deep as pd
import pairroute


def maj(a, b, c):
    return ((a + b + c) >= 2).astype(np.int64)


def check_l6_recover_fixed(hp):
    print("=== 1. FIXED L = 6 T_new-ONLY RECOVER(c1) EXACT ARITHMETIC FORMULA ===", flush=True)
    L = 6; half = 4096
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 63; h = hp[To + half]; H = P + h
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[reach] + h[reach]; C = S >> L; Lo = S & 63
    To = To[reach]; Tn = To + C
    mn = np.where(Tn < 0, ~Tn, Tn)
    sn = (Tn < 0).astype(np.int64)
    c0 = C & 1; c1 = (C >> 1) & 1
    l5 = (Lo >> 5) & 1; l4 = (Lo >> 4) & 1
    b3 = l4 + 2 * l5 + 4 * c0
    a7 = mn >> 5
    U4 = a7 >> 3; V3 = a7 & 7
    u3 = (U4 >> 3) & 1; u2 = (U4 >> 2) & 1; u1 = (U4 >> 1) & 1; u0 = U4 & 1
    v2 = (V3 >> 2) & 1; v1 = (V3 >> 1) & 1; v0 = V3 & 1

    # EXACT: 3*(16*U + 2*V + 1)^2 / 2048 = (24*U^2 + 3*U*(2*V+1) + 3*(2*V+1)^2/32) / 64!
    # Check exact & progressively truncated `U*V` and `U^2` terms!
    tests = [
        ("Full (24*U4^2 + 6*U4*V3 + 3*U4 + b64) >> 6",
         24 * U4 * U4 + 6 * U4 * V3 + 3 * U4),
        ("Drop u0*V3, u1*v0 (9 prods in U*V)",
         24 * U4 * U4 + 6 * (8*u3*(4*v2+2*v1+v0) + 4*u2*(4*v2+2*v1+v0) + 2*u1*(4*v2+2*v1)) + 3 * U4),
        ("Drop u0*V3, u1*v0, u2*v0, u1*v1 (6 prods in U*V)",
         24 * U4 * U4 + 6 * (8*u3*(4*v2+2*v1+v0) + 4*u2*(4*v2+2*v1) + 2*u1*(4*v2)) + 3 * U4),
        ("Drop u0*V3, u1*V3, u2*v0, u3*v0 (4 prods: u3*(v2,v1), u2*(v2,v1))",
         24 * U4 * U4 + 6 * (8*u3*(4*v2+2*v1) + 4*u2*(4*v2+2*v1)) + 3 * U4),
        ("Drop u0 from U4^2 too (U4_hi=U4&~1 in U^2? No, keep 24*U4^2 - 24*u0)",
         24 * (U4 * U4 - u0) + 6 * (8*u3*(4*v2+2*v1+v0) + 4*u2*(4*v2+2*v1) + 2*u1*(4*v2)) + 3 * U4),
        ("a6-ONLY (V2 = V3>>1, ZERO v0!!): 24*U4^2 + 12*U4*V2 + 6*U4",
         24 * U4 * U4 + 12 * U4 * (V3 >> 1) + 6 * U4),
    ]
    for lbl, base in tests:
        best = (10**9, 0)
        for b64 in range(300, 460, 4):
            q3 = (base + b64) >> 6
            pred = ((q3 - b3) >> 3) & 1
            e = int(np.sum(pred != c1))
            if e < best[0]: best = (e, b64)
        print(f"  {lbl:66s}: errs={best[0]:5d} (b64={best[1]})", flush=True)


def make_ultra_cheap_l6_curves():
    """Compare ultra-cheap L = 6 `3 * Q_512` curves (10-AND tail, NO s15, etc.)!"""
    B = 13; half = 4096
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64)
    tabs = np.where(t < 0, ~t, t)
    def z(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    Q512 = np.full_like(t, 512)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= 11:
                Q512 -= (z(i) ^ z(j)) << (11 - i - j)

    p12 = [z(i) ^ z(12 - i) for i in range(1, 6)]
    p13 = [z(i) ^ z(13 - i) for i in range(1, 7)]
    p14 = [z(i) ^ z(14 - i) for i in range(1, 7)]
    p15 = [z(i) ^ z(15 - i) for i in range(2, 8)]

    s12a = p12[0] ^ p12[1] ^ p12[2]; c12a = maj(p12[0], p12[1], p12[2])
    s12b = p12[3] ^ p12[4] ^ s12a;   c12b = maj(p12[3], p12[4], s12a)
    s13a = p13[0] ^ p13[1] ^ p13[2]; c13a = maj(p13[0], p13[1], p13[2])
    s13b = p13[3] ^ p13[4] ^ p13[5]; c13b = maj(p13[3], p13[4], p13[5])
    s14a = p14[0] ^ p14[1] ^ p14[2]; c14a = maj(p14[0], p14[1], p14[2])
    s14b = p14[3] ^ p14[4] ^ p14[5]; c14b = maj(p14[3], p14[4], p14[5])
    c15a = maj(p15[0], p15[1], p15[2]); c15b = maj(p15[3], p15[4], p15[5])

    m_123 = maj(s12b, c13a, c13b); s_123 = s12b ^ c13a ^ c13b
    base3 = 3 * (Q512 - c12a - c12b - m_123)

    # ULTRA-CHEAP 10-AND TAIL (NO s15, NO quarter-P adder!):
    # N4 = s13a + s13b + c14a + c14b = 2*(u1 + u1b) + u0b (2 ANDs!)
    # 2*s_123 + N4 = 4*v2 + 2*v1 + u0b (1 AND: v2 = MAJ(s_123, u1, u1b)!)
    # Exact value: -0.75*(4*v2 + 2*v1 + u0b) = -3*v2 - 1.5*v1 - 0.75*u0b!
    u0 = s13a ^ s13b ^ c14a; u1 = maj(s13a, s13b, c14a)
    u0b = u0 ^ c14b; u1b = u0 & c14b
    v1 = s_123 ^ u1 ^ u1b; v2 = maj(s_123, u1, u1b)

    # Exact 5-bit cubic in half-P units (0..17, 17 at bin 31):
    top5 = tabs >> 7
    m5_ex = np.minimum(17, np.rint(20.0 * (((np.arange(32) + 0.5) / 32.0)**3)).astype(np.int64))
    m5_s = np.where(s == 0, m5_ex[top5], -m5_ex[top5])  # in half-P units: [-17..+17]
    # Exact integer-P cubic (0..8):
    M_P = np.where(s == 0, m5_ex[top5] >> 1, -(m5_ex[top5] >> 1))

    # Also test exact 5-bit quarter-P cubic:
    c5_q4 = np.rint(40.0 * (((np.arange(32) + 0.5) / 32.0)**3)).astype(np.int64)
    c5_q4_s = np.where(s == 0, np.minimum(c5_q4, 35)[top5], -c5_q4[top5])

    # Notice: in half-P units (*2): `m5_s - 6*v2 - 3*v1 - 2*u0b` >> 1 = `-3*v2 + ((m5_s - 3*v1 - 2*u0b + bias) >> 1)`!
    # Check T=0: base3[0]=3, s_123=1, s13a=1, s14a=1 -> u0=1,u1=0,u0b=1,u1b=0 -> v1=1,v2=0 -> -3*1 - 2*1 = -5 -> (-5 - 1)>>1 = -3 -> h[0]=0!
    # Check T=4072: base3=1536, m5_s=+17 -> need h[4072] <= 1528 -> let's check exact values!
    curves = {
        "jt6_exact35":     base3 + ((c5_q4_s - 6*s_123 - 3*(s13a+s13b+c14a+c14b) - (s14a+s14b) - 2*(c15a+c15b) - 1) >> 2),
        "tail10_halfP_m5": base3 - 3*v2 + ((m5_s - 3*v1 - 2*u0b - 1) >> 1),
        "tail10_intP_sep": base3 - 3*v2 + M_P - (v1 + (v1 | u0b)) - 1,  # ZERO adder between tail and cubic!
        "tail5_ONLY_m5":   base3 + ((m5_s - 3*s_123 - 2*(s13a+s13b) - 3) >> 1),  # ONLY 5 MAJs (NO c14, NO c15!!)!
    }
    # Ensure min >= 0 for tail10_intP_sep (check T=0):
    p_mid = (t.astype(float) + 0.5) / float(1 << 19)
    exact_p = (2.0**26) * (0.375 * p_mid**2 + 0.3125 * p_mid**3)
    reach = (t >= -4096) & (t <= 4072)
    print("\n=== 2. ULTRA-CHEAP L = 6 `3 * Q_512` CURVES (5-AND / 10-AND TAIL!) ===", flush=True)
    for nm, hp in curves.items():
        d = (hp - exact_p)[reach]
        print(f"  {nm:18s}: span={d.max()-d.min():4.2f} std={d.std():.3f} min={hp.min():+2d} h[0]={hp[4096]} h[4072]={hp[4072+4096]}", flush=True)
    return curves


def main():
    t0 = time.time()
    curves = make_ultra_cheap_l6_curves()
    check_l6_recover_fixed(curves["jt6_exact35"])

    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    D, _ = pd.div1_lin_tuned(q, delta, 18, 5, "dm1", "1ms")

    # 3. Check 3.13M LP (R33) across D2_m15, D2_m16, D2_m17, D2_m18!
    print("\n=== 3. 3.13M LP (R33) FOR ULTRA-CHEAP L = 6 CURVES x D2_m15..m18 ===", flush=True)
    for mu2, fcost in [(15, 483.0), (16, 485.0), (17, 487.0), (18, 489.0)]:
        P_raw, _ = pd.div2_lin_tuned(q, D, 19, 18, 1, "mux", "1ms", mu2)
        P = P_raw ^ code_k; T = P >> 6
        for nm, hp in curves.items():
            if mu2 in (15, 16) and nm not in ("jt6_exact35", "tail10_halfP_m5"):
                continue
            H = P + hp[T + 4096]
            if int(H.max()) > 262143 or int(np.sum((H ^ P) < 0)) > 0:
                print(f"  {nm:18s} [D2_m{mu2} {fcost:5.1f}T]: OVF Hmax={H.max()} sign={int(np.sum((H^P)<0))}", flush=True)
                continue
            U = (H << 1) | (T & 1)
            y0, _ = ps.skip_main(q, U); w0 = pairroute.observable(y0, k)
            y1, _ = ps.skip_main(q, U ^ 1); w1 = pairroute.observable(y1, k)
            e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            med = int(np.median(e0))
            wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
            mr33, chr33, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
            print(f"  {nm:18s} [D2_m{mu2} {fcost:5.1f}T]: R33={mr33/1e6:+6.1f}M ({chr33:5.1f}T) | F+Ph={fcost+chr33:6.1f}T", flush=True)

    # 4. Check PRE-DIV2 FOLD_K (saves -9.50 T in DIV2!) with ALL 6 codes on D (and D-1)!
    print("\n=== 4. PRE-DIV2 FOLD_K CHECK (ALL 6 CODES, D vs D-1 -> SAVES -9.50 T IN DIV2!) ===", flush=True)
    k_idx = np.maximum(0, k - 7)
    hp_ex = curves["jt6_exact35"]
    for shift in (0, -1):
        D_sh = D + shift
        print(f"  D+{shift}: D[x=4]={D_sh[3]} ({D_sh[3]&3}), D[x=1..15]&3={(D_sh[:15]&3).tolist()}")
        for code_t in [(0,1,2), (0,2,1), (0,1,3), (0,3,1), (0,2,3), (0,3,2)]:
            Dm = D_sh ^ np.array(code_t, dtype=np.int64)[k_idx]
            if len(set(zip(Dm[:255].tolist(), q[:255].tolist()))) < 255:
                continue
            Pm, w2 = pd.div2_lin_tuned(q, Dm, 19, 18, 1, "mux", "1ms", 17)
            if w2: continue
            Tm = Pm >> 6
            Hm = Pm + hp_ex[Tm + 4096]
            ovf = int(np.sum((Hm > 262143) | (Hm < -262144) | ((Hm ^ Pm) < 0)))
            if ovf > 0:
                print(f"    D+{shift} code={code_t}: OVF={ovf} Hmax={Hm.max()} bad_x={x[Hm>262143][:5].tolist()}")
                continue
            U = (Hm << 1) | (Tm & 1)
            y0, _ = ps.skip_main(q, U); w0 = pairroute.observable(y0, k)
            y1, _ = ps.skip_main(q, U ^ 1); w1 = pairroute.observable(y1, k)
            e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            med = int(np.median(e0))
            wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
            mr33, chr33, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
            print(f"    D+{shift} code={code_t}: PASS NO-OVF! Hmax={Hm.max()} | R33={mr33/1e6:+6.1f}M ({chr33:5.1f}T)", flush=True)

    # 5. Quick 2-line diagnostic of WHY L = 7 got -2802M:
    print("\n=== 5. WHY L = 7 FAILED (-2802M) DIAGNOSTIC ===", flush=True)
    P_raw17, _ = pd.div2_lin_tuned(q, D, 19, 18, 1, "mux", "1ms", 17)
    P = P_raw17 ^ code_k
    T7 = P >> 7
    p_mid7 = (np.arange(-2048, 2048) + 0.5) / float(1 << 18)
    h7 = np.minimum(1528, np.rint((2.0**26) * (0.375 * p_mid7**2 + 0.3125 * p_mid7**3)).astype(np.int64))
    H7 = P + h7[T7 + 2048]
    U7 = (H7 << 1) | (T7 & 1)
    y0, _ = ps.skip_main(q, U7); w0 = pairroute.observable(y0, k)
    y1, _ = ps.skip_main(q, U7 ^ 1); w1 = pairroute.observable(y1, k)
    e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
    med = int(np.median(e0))
    wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
    # Check worst raw error vs median:
    eb = np.where(np.abs(e1 - med) < np.abs(e0 - med), e1, e0)
    sl = tol - np.abs(eb - med)
    worst = np.argsort(sl)[:8]
    for wi in worst:
        print(f"    L7 worst x={x[wi]} k={k[wi]} q={q[wi]} P={P[wi]} T7={T7[wi]} H7={H7[wi]} raw_sl={sl[wi]/1e6:+.1f}M")
    mr7, ch7, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
    print(f"    L7_exact_capped1528 R33 = {mr7/1e6:+.1f}M ({ch7:.1f}T)!", flush=True)
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
