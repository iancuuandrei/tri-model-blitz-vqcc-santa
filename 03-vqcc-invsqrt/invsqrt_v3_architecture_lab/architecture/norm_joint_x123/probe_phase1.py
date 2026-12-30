# SPDX-License-Identifier: Apache-2.0
"""Phase 1 Diagnostic:
1. Exact k=10 (x << 20) analysis: accuracy of x=1,2,3 with CODE=(0,1,2,3), collisions,
   octant phases, router k=10 behavior, NORM fwd/rev butterfly sizes for K=10!
2. Exact k=9 (x << 18) analysis: what happens through ROOT..END and LP re-fit freedom!
3. Exact baseline stage-by-stage breakdown of NORM + FOLD_K + END on Q=36 m=7.
"""
import os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parent.parent
SKIP = ARCH / "council58" / "skip"
BACKEND = ARCH / "q36_back_end"
FRONT_MID = ARCH / "q36_front_mid"
ROUTER_OPT = ARCH / "router_opt"
U19 = ARCH / "q35_q36_u19"
for _p in (str(ROUTER_OPT), str(FRONT_MID), str(BACKEND), str(SKIP), str(SKIP / "vendor"), str(U19)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from numeric import M, reference
from folded import correction
from norm_root import _butterfly_net
import build_q36_back_end as bq
import bm_opt, endpoint_opt, router_opt
from exact_lp_3m import solve_lp_3m_exact

def main():
    t0 = time.time()
    cfg = bq.load_config(BACKEND / "champion_config.json")
    taps = {k: tuple(v) for k, v in cfg["taps"].items()}
    coeff = endpoint_opt.fit_bareiss(
        cfg["witness"], cfg["boundary"], cfg["mask_int"], taps=taps, fmask=cfg["fmask"]
    )
    delta = np.array(coeff["delta"], dtype=np.int64)
    bias = int(coeff["bias"])
    margin = int(coeff["margin"])
    corr = correction()

    print("=== 1. Butterfly net sizes for K=9 vs K=10 ===")
    for L in (10, 11):
        for K in (9, 10):
            net = _butterfly_net(L, K)
            print(f"  _butterfly_net(L={L}, K={K}): {len(net)} swaps")
    # Also check reverse shift for K=10: can odd lane with L=11 handle k=10?
    # Note: for k=10, X[19..0] are ALL ZERO, only X[20]=x[0] and X[21]=x[1]!
    # So in reverse shift, moving pos 10 -> pos 0 for k=10 in BOTH even (L=11) and odd (L=11)!
    # Check what forward/reverse butterfly(11, 10) has!
    net11_9 = _butterfly_net(11, 9)
    net11_10 = _butterfly_net(11, 10)
    print(f"  NET11(K=9) pairs == NET11(K=10) pairs? {[(a,b) for _,a,b,_ in net11_9] == [(a,b) for _,a,b,_ in net11_10]}")
    for (j9,a9,b9,t9), (j10,a10,b10,t10) in zip(net11_9, net11_10):
        if t9 != t10:
            print(f"    diff pair ({a9},{b9}): K=9 terms={t9} vs K=10 terms={t10}")

    print("\n=== 2. Exact accuracy of x=1,2,3 via x<<20 (k_route=10) with CODE=(0,1,2,3) ===")
    # For x=1,2,3: n = x << 20 = 4*x << 18 (normalized in [2^20, 2^22)!)
    x3 = np.array([1, 2, 3], dtype=np.int64)
    n3 = x3 << 20
    _, _, q3, dr3 = M.norm_root(n3)
    s3, _ = M.div1(q3, dr3)
    D3_raw = M.div2_dividend(s3, np.zeros(3, dtype=np.int64))
    t_ref3, tol3 = reference(x3)

    # Check ALL 4 possible 2-bit CODE values c in {0, 1, 2, 3} for k=10!
    for code10 in (0, 1, 2, 3):
        D3 = D3_raw ^ code10
        z3, _ = M.div2(q3, D3)
        _, P3 = M.quotient(z3)
        u3 = 2 * P3 + corr[(P3 >> 7) + 2048]
        # What does bm_opt.adjusted do for k=10? Remember MAIN only receives F[:3] = (1, 1, 1) = 7!
        # Wait: bm_opt.adjusted(q, u, k, taps) uses k_c = min(k, 7)!! Let's check!
        y3, r3 = bm_opt.adjusted(q3, u3, np.array([10, 10, 10], dtype=np.int64), taps=taps)
        # Ideal observable for k=10: w = (y << 10) + low_wrap (wait: what does ideal y<<10 give?)
        # Test exact (y << 10) mod 2^33 AND router_opt.observable_lin(y, 10) AND skip observable(y, 10)!
        print(f"\n  --- CODE(k=10) = {code10} ---")
        for name, w_fn in [
            ("ideal (y<<10)&33b", lambda y: (y << 10) & ((1 << 33) - 1)),
            ("observable_lin(y,10)", lambda y: router_opt.observable_lin(y, np.full_like(y, 10), fmask=cfg["fmask"]) & ((1 << 33) - 1)),
        ]:
            w3 = w_fn(y3)
            A3 = ((w3[:, None] >> np.arange(33, dtype=np.int64)) & 1)
            phi3 = (w3.astype(np.uint64) << np.uint64(28)) + np.uint64(bias & ((1 << 64) - 1)) + (A3 @ delta).astype(np.uint64)
            print(f"    [{name}]:")
            for j in range(3):
                diff_u = np.uint64(int(t_ref3[j])) - phi3[j]
                oct_b = int(((diff_u + np.uint64(1 << 60)) >> np.uint64(61)) & np.uint64(7))
                err = int((phi3[j] + (np.uint64(oct_b) << np.uint64(61)) - np.uint64(int(t_ref3[j]))).view(np.int64))
                sl = int(tol3[j]) - abs(err)
                top3 = int(y3[j] >> 23)
                print(f"      x={j+1}: q={q3[j]}, D={D3[j]}, P={P3[j]}, y=0x{y3[j]:07x} (y[25:23]={top3:03b}), "
                      f"oct={oct_b}, err={err:+14d}, tol={int(tol3[j]):13d}, slack={sl:+14d} "
                      f"({'PASS > margin' if sl >= margin else ('PASS > 0' if sl > 0 else 'FAIL')})")

    print("\n=== 3. Check collisions in FOLD_K (pre: 255 rows) and END.unscale (post: 255 rows) for k=10 (x<<20, CODE=3)! ===")
    x255 = np.arange(1, 256, dtype=np.int64)
    # Build (k_orig, q, dr, D_in, P, u, y, r) for x=1..255 with x=1,2,3 -> n = x<<20, k=10, CODE=(0,1,2,3)!
    n255 = np.where(x255 <= 3, x255 << 20, x255)
    k_raw, _, q255, dr255 = M.norm_root(n255)
    k255 = np.where(x255 <= 3, 10, k_raw)
    s255, _ = M.div1(q255, dr255)
    D255_raw = M.div2_dividend(s255, np.zeros_like(x255))
    code_arr = np.array([0, 1, 2, 3], dtype=np.int64)[np.maximum(0, k255 - 7)]
    D255 = D255_raw ^ code_arr
    z255, _ = M.div2(q255, D255)
    _, P255 = M.quotient(z255)
    u255 = 2 * P255 + corr[(P255 >> 7) + 2048]
    y255, r255 = bm_opt.adjusted(q255, u255, k255, taps=taps)
    v255 = q255 - 128

    # Check uniqueness of (D_in, v) on x=1..255!
    pre_keys = [(int(D255[i]), int(v255[i])) for i in range(255)]
    print(f"  PRE (D_in, v) unique on x=1..255: {len(set(pre_keys))}/255")
    # Check uniqueness of (y & 25b, v & 7, r) on x=1..255!
    post_keys = [(int(y255[i] & ((1 << 25) - 1)), int(v255[i] & 7), int(r255[i])) for i in range(255)]
    print(f"  POST (y25, v3, r2) unique on x=1..255: {len(set(post_keys))}/255")
    # Check specifically x=1,2,3 vs x=4..255!
    for i in range(3):
        for j in range(3, 255):
            if pre_keys[i] == pre_keys[j]:
                print(f"    PRE COLLISION: x={i+1} vs x={j+1}!")
            if post_keys[i] == post_keys[j]:
                print(f"    POST COLLISION: x={i+1} vs x={j+1}!")

    print("\n=== 4. Check bit-by-bit what router_opt (existing r=1 vs M-chain r=1) does on k=10! ===")
    # Trace router_opt.route_opt on k=10 (F=[0, 1, 0, 1]) via K.Sim!
    from core import Tape, K
    c = Tape(36)
    word_w = list(range(25))
    F_w = [25, 26, 27, 28]
    c.reclaim(list(range(22, 34)))
    # Note: route_opt returns k9 = (h & a) after c.x(l); c.cx(l, h)!
    # Check what F becomes at the end of route_opt for k=0..10!!
    # At start: F = (a, b, l, h) = (k0, k1, k2, k3).
    # During r=3,2,1,0: (l, h) increments on eq(3), eq(2), eq(1), eq(0) -> ALWAYS increments ONCE for every k!
    # Wait: for k=10 (a=0, b=1, l=0, h=1):
    #   r=3: no inc -> (l,h)=(0,1)
    #   r=2: eq(2)=1 -> l ^= 1, h ^= l_old (=0) -> (l,h)=(1,1)!
    #   r=1: no inc -> (l,h)=(1,1)
    #   r=0: no inc -> (l,h)=(1,1)
    #   Then at end: c.x(l); c.cx(l, h): l=1 -> l=0 -> h stays 1!
    #   Wait: for k=0..9:
    #     k=0..3: (l,h) starts (0,0) -> becomes (1,0) -> c.x(l): (0,0) -> cx(l,h): (0,0)
    #     k=4..7: (l,h) starts (1,0) -> becomes (0,1) -> c.x(l): (1,1) -> cx(l,h): (1,0)
    #     k=8..9: (l,h) starts (0,1) -> becomes (1,1) -> c.x(l): (0,1) -> cx(l,h): (0,1)
    #     k=10  : (l,h) starts (0,1) -> becomes (1,1) -> c.x(l): (0,1) -> cx(l,h): (0,1)!!
    #   IT RESTORES (l, h) TO (0, 1) AUTOMATICALLY FOR k = 10 TOO!!
    #   AND k9 = h & a = 1 & 0 = 0 for k=10! (k9 = [k == 9], NOT k==10!)
    # Let's verify exact router_opt phase on k=10 with K.Sim!
    k10_test = np.full(3, 10, dtype=np.int64)
    # Build route_opt on clean angles (power of 2 only? No, use distinct random angles to read exact 32-bit mask!)
    # Actually probe each bit j=1..32 one by one or read random angles!
    # Easiest: set angles[j] = 1 << (27 + j)? Wait: use coeff with mask=False and angles[j] = 1 << j (so we read exact 33-bit mask from s.ang!!)!
    coeff_probe = dict(angles=[0] + [1 << j for j in range(1, 33)], mask=[False] * 33, add_t=False, mode=4)
    c_p = Tape(36)
    c_p.reclaim(list(range(22, 34)))
    k9_w = router_opt.route_opt(c_p, F_w, word_w, coeff_probe, keep_alias=False)
    c_p.and_erase(F_w[3], F_w[0], k9_w)
    s_p = K.Sim(3, 36, seed=1)
    s_p.set_word(word_w, y3 & ((1 << 25) - 1))
    s_p.set_word(F_w, k10_test)
    sq = s_p.q.copy()
    s_p.run(c_p.ops)
    print(f"  route_opt state restored on k=10? {np.array_equal(s_p.q, sq)}")
    got_mask = s_p.ang.astype(np.int64) & ((1 << 33) - 1)
    ideal_mask = ((y3 << 10) & ((1 << 33) - 1)) & ~1
    diff_mask = got_mask ^ ideal_mask
    for j in range(3):
        bad_bits = [b for b in range(1, 33) if (diff_mask[j] >> b) & 1]
        print(f"    x={j+1}: bad bits in route_opt(k=10) vs ideal(y<<10): {bad_bits}")

    print(f"\nDone in {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
