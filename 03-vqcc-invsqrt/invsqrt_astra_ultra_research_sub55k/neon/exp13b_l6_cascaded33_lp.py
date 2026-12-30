# SPDX-License-Identifier: Apache-2.0
"""Round 2 Task 2 Probe B:
1. Exact L=6 (R=31) Cascaded 3+3 LP (handling H_hi + zL == 8 via (H_hi+zL)&7 and zH=(H_hi+zL>=4)!)
   across all 3,133,452 inputs for mixed selectors (obs, inflight, near, raw)!
2. Inspect exact live wires (F, word[0..24], J) at r=0 in adapt1/router.py to find minimal
   2-spare-wire circuits for L=3 (2-product identity + mixed selectors) and L=6 (R=31)!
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
    e0, tol = base_errors(data)
    crit = critical(data, e0, tol, 120)

    # 1. Exact L=6 (R=31) Cascaded 3+3 signed-radix decomposition!
    H6 = (W >> 27) & 63
    H_lo = H6 & 7
    H_hi = (H6 >> 3) & 7
    p0L, n0L, p1L, n1L, zL = FP.signed_pair(H_lo)
    H_hi_plus = H_hi + zL
    p0H, n0H, p1H, n1H, _ = FP.signed_pair(H_hi_plus & 7)
    zH = (H_hi_plus >= 4).astype(I)
    recon = (p0L - n0L) + 3*(p1L - n1L) + 8*(p0H - n0H) + 24*(p1H - n1H) + 64*zH
    assert np.array_equal(H6, recon), "Cascaded 3+3 identity failed!"
    print("=== 1. L=6 (R=31) CASCADED 3+3 EXACT IDENTITY VERIFIED ON ALL 3,133,452 INPUTS ===")
    for kmax in range(10):
        print(f"  k <= {kmax}: H_lo==0? {bool(np.all(H_lo[k<=kmax]==0))}  H_hi_plus==0? {bool(np.all(H_hi_plus[k<=kmax]==0))}  "
              f"p1L==n1L==0? {bool(np.all((p1L[k<=kmax]==0)&(n1L[k<=kmax]==0)))}")

    # Check exact fine-bit masks:
    # For H_lo: H_lo == 0 for ALL k <= 1! At k == 2, H_lo in {0, 1} -> p1L==n1L==0 STILL holds at k==2!
    # Wait: check k <= 2! For k=2: 25+2 = 27 -> H_lo == 1 ALWAYS (p0L=1, n0L=0, p1L=0, n1L=0, zL=0)!
    # For H_hi_plus: H_hi_plus == 0 for ALL k <= 3!! (Since at k=3: 25+3=28 -> H_lo in {2,3} -> zL=0 -> H_hi_plus=0!)
    # Check k == 4: 25+4=29 -> H_lo in {4..7} -> zL=1 -> H_hi_plus=1! So H_hi_plus==0 for ALL k <= 3!!
    # AND k <= 3 is LINEAR = 1 ^ l ^ h (0 T!) at entry of router.route!!
    # Wait: what about p1H == n1H == 0? At k == 4, H_hi_plus == 1 -> p0H=1, n0H=0, p1H=0, n1H=0, zH=0 -> p1H==n1H==0 for ALL k <= 4!!
    print(f"  k <= 4: p1H==n1H==0? {bool(np.all((p1H[k<=4]==0)&(n1H[k<=4]==0)))}")

    w0, w1, w2, w3 = (W & 1), (W >> 1) & 1, (W >> 2) & 1, (W >> 3) & 1
    kc = np.minimum(k, 7)
    f0_infl = (Y ^ kc ^ (kc >> 1)) & 1
    f0_near = (Y ^ k ^ (k >> 1)) & 1
    f1_near = (Y >> (1 ^ (k & 1))) & 1
    f2_near = (Y >> (2 ^ (k & 1))) & 1
    f3_near = (Y >> (3 ^ (k & 1))) & 1
    y0, y1, y2, y3 = Y & 1, (Y >> 1) & 1, (Y >> 2) & 1, (Y >> 3) & 1

    m_k1 = (k <= 1).astype(I)
    m_k2 = (k <= 2).astype(I)
    m_k3 = (k <= 3).astype(I)
    m_k4 = (k <= 4).astype(I)

    def eval_l6(name, f0, f1, f2, f3, wts=(1, 2, 4, 8)):
        # Put fine bit i on pair i:
        # Pair 0 (L0): weight 1*2^55, fine weight wts[0]*2^28
        # Pair 1 (L1): weight 3*2^55, fine weight wts[1]*2^28
        # Pair 2 (H0): weight 8*2^55, fine weight wts[2]*2^28
        # Pair 3 (H1): weight 24*2^55, fine weight wts[3]*2^28
        A0 = p0L ^ f0; B0 = n0L ^ f0
        A1 = p1L ^ f1; B1 = n1L ^ f1
        A2 = p0H ^ f2; B2 = n0H ^ f2
        A3 = p1H ^ f3; B3 = n1H ^ f3
        coarse = (A0 - B0) + 3*(A1 - B1) + 8*(A2 - B2) + 24*(A3 - B3) + 64*zH
        bad_c = int(np.sum(coarse != H6))
        if bad_c > 0:
            print(f"  L6 {name:26s}: COARSE COLLISION on {bad_c} inputs!")
            return {"name": name, "coarse_bad": bad_c}
        F = (W >> 4) & ((1 << 23) - 1)
        F = F | (A0 << 23) | (B0 << 24) | (A1 << 25) | (B1 << 26) | (A2 << 27) | (B2 << 28) | (A3 << 29) | (B3 << 30)
        e = e0 + (wts[0]*B0 + wts[1]*B1 + wts[2]*B2 + wts[3]*B3 - (W & 15)) * SCALE
        z_fit = full_fit(F.astype(U), e, tol, 31, crit)
        chg = price(z_fit["min_margin"], 31, 2) if z_fit["min_margin"] > 0 else None
        gross = (236.101016522108 - chg) if chg is not None else None
        gstr = f"{gross:+.4f} T" if gross is not None else "INFEASIBLE"
        cstr = f"{chg:.4f}" if chg is not None else "   None"
        print(f"  L6 {name:26s}: min_margin={z_fit['min_margin']:10d}  fail={z_fit['failures']}  "
              f"charge={cstr}  gross={gstr}")
        return {"name": name, "min_margin": z_fit["min_margin"], "failures": z_fit["failures"],
                "charge": chg, "gross": gross, "mods": z_fit["mods"], "wts": list(wts)}

    res_l6 = {}
    # Crucial pairing insight:
    # Pair H1 (k<=4) and H0 (k<=3) have the WIDEST zero-domain -> put the MOST important fine bits (w3, w2 or w2, w3)
    # on H0, H1, and the LESS critical fine bits (w0, w1) on L0 (k<=1), L1 (k<=2)!
    # Wait: check BOTH orders:
    #   Order A: L0<-w0 (k<=1), L1<-w1 (k<=2), H0<-w2 (k<=3), H1<-w3 (k<=4)  [wts=(1,2,4,8)]
    #   Order B: L0<-w3 (k<=1), L1<-w2 (k<=2), H0<-w1 (k<=3), H1<-w0 (k<=4)  [wts=(8,4,2,1)]
    #   Order C: L0<-w0 (k<=1), L1<-w2 (k<=2), H0<-w1 (k<=3), H1<-w3 (k<=4)  [wts=(1,4,2,8)]
    # Notice: at k=2..4, x is smaller so tolerance is LARGER (tol ~ 1/sqrt(x) * 2^-24 is larger by 2^k!!)!
    # Wait: tolerance grows by 2^k, while error of missing bit j is 2^j! So at k=2 (tol ~ 4x larger),
    # missing w0 (weight 1) and w1 (weight 2) is WAY EASIER to absorb than missing w3 (weight 8)!!
    # So Order A (L0<-w0 at k<=1, L1<-w1 at k<=2, H0<-w2 at k<=3, H1<-w3 at k<=4) matches the exact tolerance scaling!!
    res_l6["A_obs_k1234"] = eval_l6("A_obs_k1234", w0 & m_k1, w1 & m_k2, w2 & m_k3, w3 & m_k4, (1, 2, 4, 8))
    res_l6["A_infl_k1234"] = eval_l6("A_infl_k1234", f0_infl & m_k1, w1 & m_k2, w2 & m_k3, w3 & m_k4, (1, 2, 4, 8))
    res_l6["A_near_k1234"] = eval_l6("A_near_k1234", f0_near & m_k1, f1_near & m_k2, w2 & m_k3, w3 & m_k4, (1, 2, 4, 8))
    res_l6["A_obs_k1133"] = eval_l6("A_obs_k1133", w0 & m_k1, w1 & m_k1, w2 & m_k3, w3 & m_k3, (1, 2, 4, 8))
    res_l6["A_infl_k1133"] = eval_l6("A_infl_k1133", f0_infl & m_k1, w1 & m_k1, w2 & m_k3, w3 & m_k3, (1, 2, 4, 8))
    res_l6["A_near_k1133"] = eval_l6("A_near_k1133", f0_near & m_k1, f1_near & m_k1, w2 & m_k3, w3 & m_k3, (1, 2, 4, 8))
    res_l6["B_obs_rev_k1234"] = eval_l6("B_obs_rev_k1234", w3 & m_k1, w2 & m_k2, w1 & m_k3, w0 & m_k4, (8, 4, 2, 1))
    # Also test exact zero-support of H_lo and H_hi_plus!
    m_hlo0 = (H_lo == 0).astype(I)
    m_hhi0 = (H_hi_plus == 0).astype(I)
    res_l6["A_obs_exact"] = eval_l6("A_obs_exact", w0 & m_hlo0, w1 & m_hlo0, w2 & m_hhi0, w3 & m_hhi0, (1, 2, 4, 8))
    # Also check: at k=2, H_lo == 1 ALWAYS -> p0L=1, n0L=0, p1L=0, n1L=0! What if L0 is on k<=1 and L1,H0,H1 are on k<=2,3,4,
    # AND we put W[0] (already streamed in bm.py for 0 T!!) OUTSIDE folding (Wait: no, that's 32 rotations, not 31!).
    # Also test: what if we fold W[27..32] into 8 bits with w0..w3 on (k<=1, k<=2, k<=3, k<=4) and compare with
    # Round 1's direct Base-81 L=6 (which got +14.13 T gross)!
    # Check direct Base-81 with 4 fine bits (k<=1, k<=2, k<=3, k<=4):
    # In Base-81: H6 = d0 + 3*d1 + 9*d2 + 27*d3 + 81? No, 0..63 in balanced ternary [-40..+40] needs wrap 81 (non-dyadic!)
    # Wait: Round 1's L=6 Base-81 was UNSIGNED 0..63 = d0+3*d1+9*d2+27*d3 (NO wrap needed! 1+3+9+27=40? No, signed -40..+40 + 32 = -8..+72, needs wrap 64 = 2^6 = T gate!!).
    # So our Cascaded 3+3 (1, 3, 8, 24 + 64*zH) uses EXACT dyadic wrap 64 (ONE T gate!!) AND only 2+2 = 4 products (vs 15+ products for Base-81)!!

    # 2. Check exact k-bit counts and router.py's r=0 state!
    print("\n=== 2. CHECKING L=3 (R=32) INFLIGHT_K3 (F0=y0^a^b, F1=W[1], mask=1^l^h) ===")
    H = (W >> 30) & 7
    p0, n0, p1, n1, z = FP.signed_pair(H)
    for name, F0, F1, sm in [
        ("inflight_k3", f0_near, w1, m_k3),
        ("near_k3_f1obs", f0_near, w1, m_k3),
        ("obs_f0_near_f1_k3", w0, f1_near, m_k3),
        ("inflight_k4_only_f1", f0_near & m_k3, w1 & m_k4, np.ones(N, dtype=I)),
    ]:
        f0 = F0 & sm; f1 = F1 & sm
        A0 = p0 ^ f0; B0 = n0 ^ f0; A1 = p1 ^ f1; B1 = n1 ^ f1
        F = ((W >> 2) & ((1 << 28) - 1)) | (A0 << 28) | (B0 << 29) | (A1 << 30) | (B1 << 31)
        e = e0 + (B0 + 2 * B1 - (W & 3)) * SCALE
        z_fit = full_fit(F.astype(U), e, tol, 32, crit)
        chg = price(z_fit["min_margin"], 32, 2) if z_fit["min_margin"] > 0 else None
        gross = (236.101016522108 - chg) if chg is not None else None
        print(f"  L3 {name:24s}: min_margin={z_fit['min_margin']:10d}  fail={z_fit['failures']}  gross={gross:+.4f} T")

    out = {"l6": res_l6, "seconds": time.time() - t0}
    out_p = NEON_DIR / "exp13b_l6_cascaded33_lp.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_p} in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
