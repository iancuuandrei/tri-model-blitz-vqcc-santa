# SPDX-License-Identifier: Apache-2.0
"""Round 2 Task 2 Probe:
1. Inspect exact truth table of (h0, h1, h2) = W[30..32] and W[27..32] for k=0..9 across ALL 3,133,452 inputs!
2. Check exact algebraic simplifications of (h0, h1, h2, t, u, P0, N0, P1, N1) for k=6,7,8,9!
3. Test LP margins for L=3 (R=32) with linear mask [k <= 3] (= 1^l^h, 0 T!) across mixed fine selectors
   (inflight_raw = y0^a^b & y1, raw = y0 & y1, raw2, inflight, near, obs)!
4. Test LP margins for L=6 (R=31) using cascaded 3+3 (TWO copies of coordinator's 2-product identity!)
   on W[27..32] paired with 4 low bits f0..f3!
"""
import os, sys, json, time
from pathlib import Path
import numpy as np

NEON_DIR = Path(__file__).resolve().parent
RES_DIR = NEON_DIR.parent / "research"
ADAPT1_DIR = NEON_DIR.parent / "work" / "adapt1"
sys.path.insert(0, str(RES_DIR))
sys.path.insert(0, str(ADAPT1_DIR))

from angle_lp import get, base_errors, critical, full_fit, price, SCALE, N, I, U
import foldphase as FP


def main():
    t0 = time.time()
    data = get()
    W = data["W"].view(I)
    k = data["k"].astype(I)
    Y = data["Y"].astype(I)

    print("=== 1. EXACT STRUCTURE OF W[30..32] AND Y[21..24] FOR k=5..9 (ALL 3,133,452 INPUTS) ===")
    for kv in range(5, 10):
        m = (k == kv)
        cnt = int(m.sum())
        H = (W[m] >> 30) & 7
        H6 = (W[m] >> 27) & 63
        y24 = (Y[m] >> 24) & 1
        y23 = (Y[m] >> 23) & 1
        y22 = (Y[m] >> 22) & 1
        y21 = (Y[m] >> 21) & 1
        print(f"  k={kv}: count={cnt:7d}  H_vals={sorted(set(H.tolist()))}  "
              f"y24={sorted(set(y24.tolist()))} y23={sorted(set(y23.tolist()))} "
              f"y22={sorted(set(y22.tolist()))} y21={sorted(set(y21.tolist()))}")
        if cnt <= 20:
            xs = np.flatnonzero(m) + 1
            for xi, yi, wi in zip(xs, Y[m], W[m]):
                print(f"    x={int(xi):3d}: Y[21..24]={int((yi>>21)&1)}{int((yi>>22)&1)}{int((yi>>23)&1)}{int((yi>>24)&1)}  "
                      f"H={int((wi>>30)&7)} ({int((wi>>30)&1)},{int((wi>>31)&1)},{int((wi>>32)&1)})  "
                      f"H6={int((wi>>27)&63)}")

    # Check exact equality of H = (W>>30)&7 with direct Y-bit formulas!
    h0_true = (W >> 30) & 1
    h1_true = (W >> 31) & 1
    h2_true = (W >> 32) & 1
    y21 = (Y >> 21) & 1; y22 = (Y >> 22) & 1; y23 = (Y >> 23) & 1; y24 = (Y >> 24) & 1
    a = k & 1; b = (k >> 1) & 1; l = (k >> 2) & 1; h = (k >> 3) & 1
    # Check y24 at k==9!
    print(f"\n  Check k==9 & y24: any y24==1 at k==9? {bool(np.any(y24[k==9]))}")
    print(f"  Check k==8 & y24: all y24==0? {bool(np.all(y24[k==8]==0))}, vals={sorted(set(y24[k==8].tolist()))}")
    # Check if h2 == h & (y24 if a==0 else y23)
    h2_chk = h & np.where(a == 0, y24, y23)
    h1_chk = (l & b & a & y24) | (h & np.where(a == 0, y23, y22))
    h0_chk = (l & b & np.where(a == 0, y24, y23)) | (h & np.where(a == 0, y22, y21))
    print(f"  Exact match h0={bool(np.array_equal(h0_true, h0_chk))}, "
          f"h1={bool(np.array_equal(h1_true, h1_chk))}, "
          f"h2={bool(np.array_equal(h2_true, h2_chk))}")
    # Check how many bits of (h0, h1, h2, t, u) are ZERO on k==9 or k==8!
    t_true = h1_true & h2_true
    u_true = t_true & h0_true
    print(f"  Support of t=h1&h2: k values = {sorted(set(k[t_true==1].tolist()))}, count={int(t_true.sum())}")
    print(f"  Support of u=h0&h1&h2: k values = {sorted(set(k[u_true==1].tolist()))}, count={int(u_true.sum())}")
    print(f"  Support of h2: k values = {sorted(set(k[h2_true==1].tolist()))}, count={int(h2_true.sum())}")

    # 2. Check LP margins with LINEAR mask small = [k <= 3] (= 1 ^ l ^ h, 0 Toffolis!!)
    print("\n=== 2. L=3 (R=32) LP WITH LINEAR MASK small=(k<=3) vs (k<5) ===")
    e0, tol = base_errors(data)
    crit = critical(data, e0, tol, 120)

    def eval_l3(name, F0, F1, small_mask):
        H = (W >> 30) & 7
        p0, n0, p1, n1, z = FP.signed_pair(H)
        f0 = F0 & small_mask
        f1 = F1 & small_mask
        A0 = p0 ^ f0
        B0 = n0 ^ f0
        A1 = p1 ^ f1
        B1 = n1 ^ f1
        F = (W >> 2) & ((1 << 28) - 1)
        F = F | (A0 << 28) | (B0 << 29) | (A1 << 30) | (B1 << 31)
        # Nominal contribution: F*(2^28*4) = (W>>2)*2^30 + (A0 - B0)*2^30?
        # Wait: exact match to foldphase.py rows():
        # In foldphase.py: err = (B0 + 2*B1 - (W&3))*SCALE!
        # Let's check exact identity:
        #   W_old = (W&3) + 4*((W>>2)&((1<<28)-1)) + 2^30*H
        #   In foldphase: bit 28 (A0) has nominal +2^30? Wait:
        #   In foldphase.py, F has bits 0..27 = W[2..29], bit 28 = A0, bit 29 = B0, bit 30 = A1, bit 31 = B1.
        #   And nominal base_errors(data) ALREADY subtracted W*2^28 = (W&3)*2^28 + W[2..29]*2^30 + H*2^58!
        #   Wait: A0 - B0 = (p0^f0) - (n0^f0) = (p0 - n0) + (1 - 2*p0)*f0 - (1 - 2*n0)*f0 = p0 - n0! (Since p0=n0=0 when f0=1!)
        #   Wait: if we add A0*2^58 + B0*(-2^58 + 2^28) + A1*(3*2^58) + B1*(-3*2^58 + 2*2^28) + z*(8*2^58):
        #   = (p0 - n0 + 3*(p1 - n1) + 8*z)*2^58 + (B0 + 2*B1)*2^28 = H*2^58 + (B0 + 2*B1)*2^28!!
        #   (Because on H=0: A0=B0=f0, A1=B1=f1, so A0 - B0 = 0, A1 - B1 = 0, and B0 + 2*B1 = f0 + 2*f1!!)
        #   And on H!=0: small_mask=0, so B0 = n0, B1 = n1, which just gives a tiny +/- 3*2^28 fine shift!
        e = e0 + (B0 + 2 * B1 - (W & 3)) * SCALE
        z_fit = full_fit(F.astype(U), e, tol, 32, crit)
        chg = price(z_fit["min_margin"], 32, 2) if z_fit["min_margin"] > 0 else None
        gross = (236.101016522108 - chg) if chg is not None else None
        gstr = f"{gross:+.4f} T" if gross is not None else "INFEASIBLE"
        cstr = f"{chg:.4f}" if chg is not None else "   None"
        print(f"  {name:24s}: min_margin={z_fit['min_margin']:10d}  fail={z_fit['failures']}  "
              f"charge={cstr}  gross={gstr}")
        return {"name": name, "min_margin": z_fit["min_margin"], "failures": z_fit["failures"],
                "charge": chg, "gross": gross, "mods": z_fit["mods"]}

    kc = np.minimum(k, 7)
    res_l3 = {}
    # Test both k<5 and k<=3 (linear 1^l^h = 0 T!) with ultra-cheap selectors!
    s_k5 = (k < 5).astype(I)
    s_k3 = (k <= 3).astype(I)
    y0 = Y & 1; y1 = (Y >> 1) & 1
    f0_infl = (Y ^ kc ^ (kc >> 1)) & 1
    f0_near = (Y ^ k ^ (k >> 1)) & 1
    f1_near = (Y >> (1 ^ (k & 1))) & 1
    f0_obs = W & 1
    f1_obs = (W >> 1) & 1

    # Notice: for k<=3, kc == k, so f0_infl == f0_near == y0 ^ a ^ b (LINEAR = 0 T!!)!
    for name, F0, F1, sm in [
        ("inflight_raw_k3",  f0_near, y1,      s_k3),   # F0=y0^a^b (0 T!), F1=y1 (0 T!), mask=1^l^h (0 T!)
        ("raw_k3",           y0,      y1,      s_k3),   # F0=y0 (0 T!),     F1=y1 (0 T!), mask=1^l^h (0 T!)
        ("near_k3",          f0_near, f1_near, s_k3),   # F0=y0^a^b, F1=y1 if a=0 else y0, mask=1^l^h
        ("obs_k3",           f0_obs,  f1_obs,  s_k3),   # W[0], W[1], mask=1^l^h
        ("inflight_raw_k5",  f0_infl, y1,      s_k5),   # F0=y0^a^b, F1=y1, mask=k<5
        ("raw_k5",           y0,      y1,      s_k5),   # F0=y0, F1=y1, mask=k<5
        ("near_k5",          f0_near, f1_near, s_k5),
        ("inflight_k5",      f0_infl, f1_obs,  s_k5),
    ]:
        res_l3[name] = eval_l3(name, F0, F1, sm)

    # 3. Also test L=6 (R=31) Cascaded 3+3 (TWO copies of coordinator's 2-product identity!)
    # H_lo = W[27..29] (3 bits) -> signed_pair(H_lo) = (p0, n0, p1, n1, z_lo) where H_lo = D0 + 3*D1 + 8*z_lo
    # H_hi_eff = W[30..32] + z_lo (WAIT: can W[30..32] + z_lo reach 8? Check max(W[30..32] + z_lo)!)
    print("\n=== 3. L=6 (R=31) CASCADED 3+3 SIGNED-RADIX CHECK (ALL 3,133,452 INPUTS) ===")
    H_lo = (W >> 27) & 7
    H_hi = (W >> 30) & 7
    p0L, n0L, p1L, n1L, zL = FP.signed_pair(H_lo)
    H_hi_plus = H_hi + zL
    print(f"  max(H_hi + zL) = {int(H_hi_plus.max())}, vals = {sorted(set(H_hi_plus.tolist()))}")
    # Check if H_hi_plus <= 7! If so, apply signed_pair DIRECTLY to H_hi_plus!
    if int(H_hi_plus.max()) <= 7:
        p0H, n0H, p1H, n1H, zH = FP.signed_pair(H_hi_plus)
        # Verify exact identity: H6 = H_lo + 8*H_hi = (p0L - n0L) + 3*(p1L - n1L) + 8*(p0H - n0H) + 24*(p1H - n1H) + 64*zH!
        H6 = (W >> 27) & 63
        recon = (p0L - n0L) + 3*(p1L - n1L) + 8*(p0H - n0H) + 24*(p1H - n1H) + 64*zH
        assert np.array_equal(H6, recon), "Cascaded 3+3 identity FAILED!"
        print("  Cascaded 3+3 EXACT IDENTITY VERIFIED: H6 = D0L + 3*D1L + 8*D0H + 24*D1H + 64*zH (0 errors on 3.13M!)")
        # Check where H_lo == 0 and H_hi == 0!
        for kv in range(10):
            m = (k == kv)
            print(f"    k={kv}: H6_nonzero={int(np.any(H6[m]!=0))}, H_lo_nonzero={int(np.any(H_lo[m]!=0))}, H_hi_nonzero={int(np.any(H_hi[m]!=0))}")
        # Pair (p0L, n0L) with f0, (p1L, n1L) with f1 (when H_lo==0, i.e. k<=2!),
        # and (p0H, n0H) with f2, (p1H, n1H) with f3 (when H_hi_plus==0, i.e. k<=4 or k<=3!)!
        # WAIT: EVEN BETTER!
        # - For (p0H, n0H, p1H, n1H): H_hi_plus == 0 whenever k <= 2 (and check k <= 3, k <= 4!)
        # - Check max k where H_hi_plus == 0!
        for kmax in range(10):
            print(f"    k <= {kmax}: H_lo==0 always? {bool(np.all(H_lo[k<=kmax]==0))}, H_hi_plus==0 always? {bool(np.all(H_hi_plus[k<=kmax]==0))}")

        # Test LP for L=6 (R=31, 2 T gates? Wait: zH has weight 64*2^55 = 2^61 = T gate! zL was absorbed into H_hi_plus!)
        # WHOA!! CHECK THAT WEIGHT!!
        # H6 sits at bit 27 -> 2^(28+27) = 2^55!
        # So 64 * 2^55 = 2^61 = EXACTLY ONE T GATE (1/8 TURN)!!
        # Let's check exact LP on R=31 (bits 4..26 = 23 middle bits + 8 folded bits = 31 rotations + 1 T gate = 2 T total!)!
        def eval_l6(name, f0, f1, f2, f3):
            A0 = p0L ^ f0; B0 = n0L ^ f0
            A1 = p1L ^ f1; B1 = n1L ^ f1
            A2 = p0H ^ f2; B2 = n0H ^ f2
            A3 = p1H ^ f3; B3 = n1H ^ f3
            # Check exact coarse cancellation when f0..f3 fire:
            # Coarse phase = (A0-B0) + 3*(A1-B1) + 8*(A2-B2) + 24*(A3-B3) + 64*zH
            # Only equals H6 if (p0L^f0)-(n0L^f0) == p0L-n0L (true whenever p0L==n0L on f0==1!), etc.!
            coarse = (A0 - B0) + 3*(A1 - B1) + 8*(A2 - B2) + 24*(A3 - B3) + 64*zH
            bad_c = int(np.sum(coarse != H6))
            assert bad_c == 0, f"{name}: coarse mismatch on {bad_c} inputs!"
            # Middle 23 bits: W[4..26] (bits 0..22 of F), plus 8 folded bits (bits 23..30 of F) -> p = 31!
            F = (W >> 4) & ((1 << 23) - 1)
            F = F | (A0 << 23) | (B0 << 24) | (A1 << 25) | (B1 << 26) | (A2 << 27) | (B2 << 28) | (A3 << 29) | (B3 << 30)
            # Fine contribution of B0..B3 is (B0 + 2*B1 + 4*B2 + 8*B3) * 2^28 vs old (W & 15) * 2^28!
            e = e0 + (B0 + 2*B1 + 4*B2 + 8*B3 - (W & 15)) * SCALE
            z_fit = full_fit(F.astype(U), e, tol, 31, crit)
            chg = price(z_fit["min_margin"], 31, 2) if z_fit["min_margin"] > 0 else None
            gross = (236.101016522108 - chg) if chg is not None else None
            gstr = f"{gross:+.4f} T" if gross is not None else "INFEASIBLE"
            cstr = f"{chg:.4f}" if chg is not None else "   None"
            print(f"  L6 {name:24s}: min_margin={z_fit['min_margin']:10d}  fail={z_fit['failures']}  "
                  f"charge={cstr}  gross={gstr}")
            return {"name": name, "min_margin": z_fit["min_margin"], "failures": z_fit["failures"],
                    "charge": chg, "gross": gross, "mods": z_fit["mods"]}

        # Masks where H_lo==0 and H_hi_plus==0:
        m_lo = (H_lo == 0).astype(I)
        m_hi = (H_hi_plus == 0).astype(I)
        m_k2 = (k <= 2).astype(I)
        m_k3 = (k <= 3).astype(I)
        # Note: when k <= 2, H_lo == 0 ALWAYS (24+2 = 26 < 27)!
        # What about W[0..3]? When k <= 2, W[0..3] are active; at k == 3, H_lo can be 0 or 1 (bit 27 = y24)!
        # Wait: when H_lo == 1 (p0L=1, n0L=0, p1L=0, n1L=0, zL=0): p1L==n1L==0 STILL HOLDS for k==3!!
        # Let's test clean masks: (a) m_k2 for all 4; (b) m_k2 for L0, m_k3 for L1/H0/H1; (c) exact obs W[0..3] vs raw Y[0..3]!
        res_l6 = {}
        w0, w1, w2, w3 = (W & 1), (W >> 1) & 1, (W >> 2) & 1, (W >> 3) & 1
        y2, y3 = (Y >> 2) & 1, (Y >> 3) & 1
        res_l6["obs_k2_k3"] = eval_l6("obs_k2_k3", w0 & m_k2, w1 & m_k2, w2 & m_k3, w3 & m_k3)
        res_l6["obs_exact_h0"] = eval_l6("obs_exact_h0", w0 & m_lo, w1 & m_lo, w2 & m_hi, w3 & m_hi)
        # Try with F0=inflight, F1=w1, F2=w2, F3=w3 and with raw y0..y3!
        res_l6["infl_obs_k2_k3"] = eval_l6("infl_obs_k2_k3", f0_near & m_k2, w1 & m_k2, w2 & m_k3, w3 & m_k3)
        res_l6["raw_k2_k3"] = eval_l6("raw_k2_k3", y0 & m_k2, y1 & m_k2, y2 & m_k3, y3 & m_k3)
        res_l6["infl_raw_k2_k3"] = eval_l6("infl_raw_k2_k3", f0_near & m_k2, y1 & m_k2, y2 & m_k3, y3 & m_k3)
        # Also test swapping which pair carries W[0..3]: put W[0], W[1] on H (k<=3, LINEAR mask 1^l^h!!) and W[2], W[3] on L (k<=2)!
        res_l6["swap_obs_h_k3_l_k2"] = eval_l6("swap_obs_h_k3_l_k2", w2 & m_k2, w3 & m_k2, w0 & m_k3, w1 & m_k3)
        res_l6["swap_infl_raw_h_k3_l_k2"] = eval_l6("swap_infl_raw_h_k3_l_k2", y2 & m_k2, y3 & m_k2, f0_near & m_k3, y1 & m_k3)

    out = {"l3": res_l3, "l6": res_l6 if int(H_hi_plus.max()) <= 7 else {}, "seconds": time.time() - t0}
    out_p = NEON_DIR / "exp13a_fold_structure_probe.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_p} in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
