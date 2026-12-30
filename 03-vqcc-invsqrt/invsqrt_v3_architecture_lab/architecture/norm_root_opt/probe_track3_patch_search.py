# SPDX-License-Identifier: Apache-2.0
"""Track 3 Breakthrough Probe: Eliminate SMALL_N from NORM (-6.00 T in NORM: 52+42.75 -> 49+39.75 = 88.75 T!)
and test cheapest possible repair of x = 1, 2, 3 (passed through NORM as x << 18 at k = 9):
  1. First verify exact K.Sim safety of x = 1, 2, 3 as x << 18 through ROOT -> CENTRE -> DIV1 -> FOLD_K -> DIV2 -> FIVE -> MAIN!
     (Make sure ZERO register overflows, sign wraps, or carry errors happen on x = 1, 2, 3!)
  2. Test patching x = 1, 2, 3 at FOLD_K (on (D, v), 25 bits, where k9 = [x<=15] has ONLY 15 inputs!):
     - Can 2 ANDs (4.00 T total -> -2.00 T NET!) patch ALL 3 (S1 ^ S2 ^ S3 == old1 ^ old2 ^ old3)?
     - Can 3 ANDs (6.00 T total -> +0.00 T net vs 6.00 T saved in NORM)?
  3. Test patching x = 1, 2, 3 at END (on y[0..24], right before router, where k9 = [x<=15] is ALREADY live/15 inputs!):
     - Can 2 ANDs (4.00 T total -> -2.00 T NET!) patch ALL 3 (y1 ^ y2 ^ y3 == y_old1 ^ y_old2 ^ y_old3)?
     - Can 2 ANDs at END EVEN SHARE WITH `p9` or `k9` (-3.00 T NET!)?
  4. Test patching at ROOT/CENTRE exit (delta[0..14], v[0..6], 22 bits) using c.rare = [x<=15] (ALREADY live in ROOT/CENTRE!!):
     - Wait: at ROOT/CENTRE exit, c.rare = P[9] = [x<=15] is ALREADY LIVE!
     - Does (delta, v) have a 2-AND patch (4.00 T total -> -2.00 T NET!!)?
  5. ALSO test ALL of the above with BOTH k_route=9 AND k_route=8 (moving any subset of {1,2,3} to k_route=8)!
"""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parents[1]
SKIP = ARCH / "council58" / "skip"
BACKEND = ARCH / "q36_back_end"
for p in (str(BACKEND), str(SKIP), str(SKIP / "vendor")):
    if p not in sys.path:
        sys.path.insert(0, p)

from core import K, Tape
import root as root_mod
import front as front_mod
from numeric import M, reference
from folded import correction
from router import observable
import build_q36_back_end as bq
import bm_opt, endpoint_opt

def main():
    t0 = time.time()
    cfg = bq.load_config(BACKEND / "champion_config.json")
    taps = cfg["taps"]
    coeff = endpoint_opt.fit_bareiss(
        cfg["witness"], cfg["boundary"], cfg["mask_int"], taps=taps, fmask=cfg["fmask"]
    )
    margin = int(coeff["margin"])
    delta = np.array(coeff["delta"], dtype=np.int64)
    bias = int(coeff["bias"])
    corr = correction()

    x3 = np.array([1, 2, 3], dtype=np.int64)
    t_ref, tol = reference(x3)

    # -------------------------------------------------------------------------
    # STEP 1: Gate-level K.Sim check of x = 1, 2, 3 as (x << 18) through ROOT -> CENTRE -> DIV1 -> DIV2 -> FIVE -> MAIN!
    # -------------------------------------------------------------------------
    print("=== STEP 1: Exact Gate-Level K.Sim check of x << 18 (x=1,2,3) through ROOT..DIV1..DIV2..MAIN ===", flush=True)
    # Build ROOT + CENTRE + DIV1 + DIV2 + FIVE + MAIN on Tape(36) starting from X = x << 18, F = k = 9!
    # First check ROOT + CENTRE + DIV1!
    c1 = Tape(36)
    X = list(range(22))
    c1.rare = 35
    c1.reclaim([35])
    c1.tag("ROOT"); root_mod.st_root(c1, X, 7)
    c1.tag("CENTRE"); root_mod.st_centre(c1, X, 7)
    D_wires = front_mod.div1(c1, X[:15], X[15:])
    ns3 = np.array([1 << 18, 2 << 18, 3 << 18], dtype=np.int64)
    s1 = K.Sim(3, 36, seed=42)
    s1.set_word(range(22), ns3)
    s1.run(c1.ops)
    v_g = s1.get_word(X[15:]).astype(np.int64)
    D_u = s1.get_word(D_wires).astype(np.int64)
    D_s = np.where(D_u >= (1 << 17), D_u - (1 << 18), D_u)
    print(f"  After ROOT+CENTRE+DIV1 (K.Sim): q={128+v_g}, D_raw={D_s}")
    # Also run reverse of ROOT+CENTRE+DIV1 to verify 100% clean uncompute on x << 18!!
    rev1 = c1.rev(c1.ops)
    for seed in (1, 2, 3, 4):
        st = K.Sim(3, 36, seed=seed)
        st.set_word(range(22), ns3)
        st.run(c1.ops)
        st.run(rev1)
        assert np.array_equal(st.get_word(range(22)), ns3), f"ROOT+CENTRE+DIV1 rev failed seed={seed}!"
        assert np.all(st.q[22:, :] == 0) and np.all(st.sign == 0), f"ROOT+CENTRE+DIV1 scratch/sign failed seed={seed}!"
    print("  *** ROOT + CENTRE + DIV1 FWD+REV on x << 18: 100% CLEAN (4 seeds, 0 bit/scratch/sign errs)!! ***")

    # Compare K.Sim D_raw with M.div1(q, dr)
    # Also check DIV2 + FIVE + MAIN on (D_raw ^ 2, v) via K.Sim!
    import folded as folded_mod
    c2 = Tape(36)
    D_in_w = list(range(18))
    v_w = list(range(18, 25))
    F3_w = list(range(25, 28))
    c2.reclaim(list(range(22, 28)))
    c2.scale_holds = c2.free[:3]  # dummy for div2 undo_first if reversed
    P_w = front_mod.div2(c2, D_in_w, v_w)
    U_w = folded_mod.h1(c2, P_w)
    reg_w, fin = bm_opt.mainstage(c2, U_w, v_w, F3_w, coeff, taps=taps, fmask=cfg["fmask"])
    s2 = K.Sim(3, 36, seed=42)
    D_k9 = (D_s ^ 2) & ((1 << 18) - 1)
    s2.set_word(D_in_w, D_k9)
    s2.set_word(v_w, v_g)
    s2.set_word(F3_w, np.array([7, 7, 7], dtype=np.int64))
    s2.run(c2.ops)
    # Check y and r at end of mainstage vs bm_opt.adjusted!
    from endpoint import recode
    c3 = Tape(36)
    c3.reclaim(list(range(22, 28)))
    c3.scale_holds = c3.free[:3]
    P_w3 = front_mod.div2(c3, D_in_w, v_w)
    U_w3 = folded_mod.h1(c3, P_w3)
    reg_w3, fin3 = bm_opt.mainstage(c3, U_w3, v_w, F3_w, coeff, taps=taps, fmask=cfg["fmask"])
    word_w, restore3 = recode(c3, v_w, reg_w3)
    s3 = K.Sim(3, 36, seed=42)
    s3.set_word(D_in_w, D_k9)
    s3.set_word(v_w, v_g)
    s3.set_word(F3_w, np.array([7, 7, 7], dtype=np.int64))
    s3.run(c3.ops)
    y_ksim = s3.get_word(word_w).astype(np.int64)
    r_ksim = s3.get_word(reg_w3[:2]).astype(np.int64)
    # Compare with numeric model!
    z_m, _ = M.div2(128 + v_g, D_s ^ 2)
    _, P_m = M.quotient(z_m)
    u_m = 2 * P_m + corr[(P_m >> 7) + 2048]
    y_m, r_m = bm_opt.adjusted(128 + v_g, u_m, np.array([9, 9, 9], dtype=np.int64), taps=taps)
    print(f"  After DIV2+FIVE+MAIN+recode: y_ksim={y_ksim}, y_model&25b={y_m & ((1<<25)-1)}, match25={np.array_equal(y_ksim, y_m & ((1<<25)-1))}")

    # -------------------------------------------------------------------------
    # STEP 2: TEST 2-AND PATCH AT END (BEFORE/AFTER ROUTER ON y[0..24]!!)
    # -------------------------------------------------------------------------
    print("\n=== STEP 2: Exhaustive 2-AND patch search at END (on y[0..24] before router!) ===", flush=True)
    # Wait: observable(y, k) at k=9 depends ONLY on y[0..24] (25 bits)!
    # Can we find valid y_target(1), y_target(2), y_target(3) (with k_route=9, or k_route in {8,9})
    # such that y1 ^ y2 ^ y3 == y_old1 ^ y_old2 ^ y_old3?!
    # Wait: even FASTER! For any target octant oct in 0..7 and x in {1,2,3}:
    # phi(y, k) ≈ (observable(y, k) << 28) + bias + A@delta!
    # Note observable(y, 9) ≈ (y << 9) (bits 9..33; wait y[24] goes to bit 33? NO! observable(y,9) is 33-bit or 34-bit? CHECK!)
    print("  Checking bit width of observable(y, 9) and observable(y, 8):")
    print(f"    y_m={y_m}, max bit of observable(y_m, 9)={(int(observable(y_m, np.array([9,9,9])).max())).bit_length()}")
    # Wait: in angles.py, A = (w >> arange(33)) & 1, AND phi = (w << 28) + bias + A@delta!
    # Wait: in router.py, phase(t, j) ONLY runs for j = 0..32 (33 bits)! What about bit 33 of w?!
    # Check if w >= 2^33 for k = 9!
    w9_test = observable(y_m, np.array([9, 9, 9]))
    print(f"    w9_test={w9_test}, w9 >> 33 = {w9_test >> 33}")
    # WHOA!! For k=9, y << 9 has bit 33 = y[24], which is NOT emitted by router.py (router only emits j=0..32)!
    # Let's check actual router.py phase on y!
    # In router.py: j = 0..32 ONLY! So the actual circuit phase is ((w & ((1<<33)-1)) << 28) + bias + A@delta!!
    # Wait: why did observable(y, 9) have bit 33 = y[24]? Because 2^33 << 28 = 2^61 = 1/8 turn!!
    # That's why NORM applied -1/8 turn on [4 <= x <= 7] (= y[24] at k=9)!!

    # Let's find ALL valid y in [0, 2^25) for x=1, 2, 3 at k=9 (using ONLY 33-bit masked w = observable(y,9) & ((1<<33)-1)!)
    # Because w = (y << 9) + low_bits(y), to hit target_oct = (t_ref - oct*2^61) mod 2^64:
    # We need ((y << 9) & ((1<<33)-1)) << 28 ≈ target_oct mod 2^61!
    # Notice y[24] does NOT affect w[0..32] EXCEPT possibly via observable(y, 9)?? Let's check!
    t_y0 = time.time()
    valid_y = {kr: {1: {}, 2: {}, 3: {}} for kr in (8, 9)}
    for kr in (8, 9):
        # For each x in 1,2,3 and each oct in 0..7, find approximate y0 = ((t_ref - oct*2^61 - bias) >> (28+kr)) & ((1<<25)-1),
        # and scan y0 +- 64 (and both values of top bits wrapping mod 2^(33-kr)!!)!
        # WAIT A SECOND!! For kr=9, 33 - 9 = 24 bits -> y[24] can be 0 OR 1 (2x MORE SOLUTIONS!!)!
        for j in range(3):
            for oct_b in range(8):
                # Goal for ((w & ((1<<33)-1)) << 28) + bias + A@delta == t_ref - oct_b * 2^61 (mod 2^64)
                # Note max |A@delta| < 1e14 << 2^61, so center w_approx = ((t_ref - oct_b*2^61 - bias) mod 2^64) >> 28
                goal = (int(t_ref[j]) - (oct_b << 61)) & ((1 << 64) - 1)
                w_c = ((goal - bias) & ((1 << 64) - 1)) >> 28
                if w_c >= (1 << 33):
                    continue  # out of [0, 2^33) range for w!
                # Wait: A@delta could shift w by up to +-2000; scan w_c // 2^kr +- 64!
                y_base = (w_c >> kr) & ((1 << (33 - kr)) - 1)
                cands = []
                hi_range = (0, 1) if kr == 9 else (0,)
                for hi in hi_range:
                    for dy in range(-40, 41):
                        yv = ((y_base + dy) & ((1 << (33 - kr)) - 1)) | (hi << (33 - kr))
                        cands.append(yv)
                cands = np.unique(np.array(cands, dtype=np.int64))
                k_arr = np.full_like(cands, kr)
                w = observable(cands, k_arr) & ((1 << 33) - 1)
                A = ((w[:, None] >> np.arange(33, dtype=np.int64)) & 1)
                phi = (w.astype(np.uint64) << np.uint64(28)) + np.uint64(bias & ((1 << 64) - 1)) + (A @ delta).astype(np.uint64)
                err = (phi + np.uint64(oct_b << 61) - np.uint64(int(t_ref[j]))).view(np.int64)
                slack = int(tol[j]) - np.abs(err)
                ok = slack >= margin
                for yv, sl in zip(cands[ok], slack[ok]):
                    if int(yv) not in valid_y[kr][j + 1]:
                        valid_y[kr][j + 1][int(yv)] = (oct_b, int(sl))
        print(f"  Valid y counts at k_route={kr}: x=1: {len(valid_y[kr][1])}, x=2: {len(valid_y[kr][2])}, x=3: {len(valid_y[kr][3])}")

    # Check 2-AND patch at END: y_t1 ^ y_t2 ^ y_t3 == y_old1 ^ y_old2 ^ y_old3!
    target_xor = int(y_m[0] ^ y_m[1] ^ y_m[2])
    print(f"  y_old = {y_m.tolist()}, target_xor = {target_xor} (0x{target_xor:07x})")
    for kr_trip in [(9, 9, 9), (8, 8, 8), (8, 9, 9), (9, 8, 9), (9, 9, 8), (8, 8, 9), (8, 9, 8), (9, 8, 8)]:
        # Note: if kr changes from 9 to 8 for a subset of {1,2,3}, F[0] also flips via t_A / t_B (0 extra T!),
        # which requires k_flip1 ^ k_flip2 ^ k_flip3 == 0 (i.e. even number of 8's: (9,9,9), (8,8,9), (8,9,8), (9,8,8)!)
        if sum(1 for z in kr_trip if z == 8) % 2 != 0:
            continue
        s1_d, s2_d, s3_d = valid_y[kr_trip[0]][1], valid_y[kr_trip[1]][2], valid_y[kr_trip[2]][3]
        hits = []
        for y1, (o1, sl1) in s1_d.items():
            for y2, (o2, sl2) in s2_d.items():
                y3 = y1 ^ y2 ^ target_xor
                if y3 in s3_d:
                    o3, sl3 = s3_d[y3]
                    # Check if octants are compatible with 0 extra T gates!!
                    # Remember with 2 wires t_A (on {1,3}) and t_B (on {2,3}):
                    # we can apply arbitrary phase pA on t_A and pB on t_B, giving phases (pA, pB, pA+pB)!
                    # Plus global phase on k9? No, k9 includes 4..15!
                    # With 1/8-turns: (o1 + o2 - o3) mod 8 == 0 means ZERO extra T gates beyond t_A, t_B!!
                    # Wait: even better, if o1, o2, o3 are ALL EVEN (or o1^o2^o3 even with S/Z!), check direct T cost!
                    # On t_A (1,3) and t_B (2,3), we can put T^a on t_A and T^b on t_B -> octants (a, b, (a+b)%8)!
                    # Wait: can we also check exact octant match: (o1 + o2 - o3) % 8 == 0?!
                    oct_ok = ((o1 + o2 - o3) % 8 == 0)
                    # Wait: what about the -1/8 turn already applied by NORM to x=1,2,3 (via q=[x<=7])?
                    # Remember in NORM without SMALL_N: [x<=7] gets +1/8 relative to x>=64, so ALL THREE x=1,2,3
                    # already receive +1/8 (oct_norm = 1)! So needed extra octant is (o_i - 1) mod 8!
                    # Check (o1-1) + (o2-1) == (o3-1) mod 8 => (o1 + o2 - o3 - 1) % 8 == 0!
                    oct_ok_with_q = ((o1 + o2 - o3 - 1) % 8 == 0)
                    hits.append((oct_ok_with_q, oct_ok, (y1, y2, y3), (o1, o2, o3), min(sl1, sl2, sl3)))
        if hits:
            hits.sort(key=lambda z: (not z[0], not z[1], -z[4]))
            print(f"  *** JACKPOT!! 2-AND END PATCH for kr={kr_trip}: {len(hits)} hits!! Top 5: ***")
            for h in hits[:5]:
                print("     ", h)
        else:
            print(f"  2-AND END patch kr={kr_trip}: 0 hits")

    # -------------------------------------------------------------------------
    # STEP 3: TEST 2-AND PATCH AT FOLD_K (ON (q, D_in), 25 BITS!!)
    # -------------------------------------------------------------------------
    print("\n=== STEP 3: Exhaustive 2-AND patch search at FOLD_K (on (D_raw, v), 25 bits!) ===", flush=True)
    # Wait: for each (q, D_in) where q in 128..255, D_in in [-131072, 131071]:
    # Let's quickly find ALL valid (q, D_in) for x=1,2,3 at kr=8 and kr=9!
    # At kr in {8,9}: phi(q, D_in) ≈ 2^kr / (8q+4) * (1 - D_in/(2*(8q+4)^2)... wait:
    # From exception.py line 36: qi ≈ (1<<70) // goal // 2 (or for kr=9: (1<<71)//goal//2)!
    # Scan ALL 128 values of q, coarse D_in step 64, then refine +-128 around every near-zero!
    valid_qD = {kr: {1: {}, 2: {}, 3: {}} for kr in (8, 9)}
    Ds_coarse = np.arange(-131072, 131072, 64, dtype=np.int64)
    for kr in (8, 9):
        for qv in range(128, 256):
            qs = np.full_like(Ds_coarse, qv)
            z, _ = M.div2(qs, Ds_coarse)
            _, ps = M.quotient(z)
            okp = (ps >= -262144) & (ps < 262144)
            if not np.any(okp): continue
            Ds_c = Ds_coarse[okp]; ps_c = ps[okp]; qs_c = qs[okp]
            us_c = 2 * ps_c + corr[(ps_c >> 7) + 2048]
            oku = (us_c >= -524288) & (us_c < 524288) & ((us_c ^ ps_c) >= 0)
            if not np.any(oku): continue
            Ds_c = Ds_c[oku]; qs_c = qs_c[oku]; us_c = us_c[oku]
            k_arr = np.full_like(Ds_c, kr)
            ys_c, _ = bm_opt.adjusted(qs_c, us_c, k_arr, taps=taps)
            ws_c = observable(ys_c, k_arr) & ((1 << 33) - 1)
            A = ((ws_c[:, None] >> np.arange(33, dtype=np.int64)) & 1)
            phi_c = (ws_c.astype(np.uint64) << np.uint64(28)) + np.uint64(bias & ((1 << 64) - 1)) + (A @ delta).astype(np.uint64)
            for j in range(3):
                diff_u = np.uint64(int(t_ref[j])) - phi_c
                oct_b = ((diff_u + np.uint64(1 << 60)) >> np.uint64(61)) & np.uint64(7)
                err = (phi_c + (oct_b << np.uint64(61)) - np.uint64(int(t_ref[j]))).view(np.int64)
                # Step 64 in D changes phi by at most ~2e13; keep any within 1e14!
                near = np.abs(err) < 10**14
                if np.any(near):
                    # Refine!
                    fine_set = set()
                    for d0 in Ds_c[near]:
                        for d1 in range(max(-131072, int(d0) - 64), min(131072, int(d0) + 65)):
                            fine_set.add(d1)
                    Df = np.array(sorted(fine_set), dtype=np.int64)
                    qf = np.full_like(Df, qv)
                    zf, _ = M.div2(qf, Df)
                    _, pf = M.quotient(zf)
                    okpf = (pf >= -262144) & (pf < 262144)
                    Df, qf, pf = Df[okpf], qf[okpf], pf[okpf]
                    uf = 2 * pf + corr[(pf >> 7) + 2048]
                    okuf = (uf >= -524288) & (uf < 524288) & ((uf ^ pf) >= 0)
                    Df, qf, uf = Df[okuf], qf[okuf], uf[okuf]
                    if len(Df) == 0: continue
                    kf = np.full_like(Df, kr)
                    yf, _ = bm_opt.adjusted(qf, uf, kf, taps=taps)
                    wf = observable(yf, kf) & ((1 << 33) - 1)
                    Af = ((wf[:, None] >> np.arange(33, dtype=np.int64)) & 1)
                    phif = (wf.astype(np.uint64) << np.uint64(28)) + np.uint64(bias & ((1 << 64) - 1)) + (Af @ delta).astype(np.uint64)
                    duf = np.uint64(int(t_ref[j])) - phif
                    obf = ((duf + np.uint64(1 << 60)) >> np.uint64(61)) & np.uint64(7)
                    ef = (phif + (obf << np.uint64(61)) - np.uint64(int(t_ref[j]))).view(np.int64)
                    sl = int(tol[j]) - np.abs(ef)
                    ok = sl >= margin
                    for dv, ov, slv in zip(Df[ok], obf[ok], sl[ok]):
                        # Pack state as 25-bit word: (D_in & 0x3ffff) | ((qv - 128) << 18)
                        key = (int(dv) & ((1 << 18) - 1)) | ((qv - 128) << 18)
                        valid_qD[kr][j + 1][key] = (int(ov), int(slv))
        print(f"  Valid (q, D_in) counts at k_route={kr}: x=1: {len(valid_qD[kr][1])}, x=2: {len(valid_qD[kr][2])}, x=3: {len(valid_qD[kr][3])}", flush=True)

    # Check 2-AND patch at FOLD_K:
    # Old states (after CODE = 2 XORed into D_raw for k=9):
    old_k9 = [(int(D_s[j] ^ 2) & ((1 << 18) - 1)) | (int(v_g[j]) << 18) for j in range(3)]
    tx_qD = old_k9[0] ^ old_k9[1] ^ old_k9[2]
    for kr_trip in [(9, 9, 9), (8, 8, 9), (8, 9, 8), (9, 8, 8)]:
        s1_d, s2_d, s3_d = valid_qD[kr_trip[0]][1], valid_qD[kr_trip[1]][2], valid_qD[kr_trip[2]][3]
        hits = []
        for k1, (o1, sl1) in s1_d.items():
            for k2, (o2, sl2) in s2_d.items():
                k3 = k1 ^ k2 ^ tx_qD
                if k3 in s3_d:
                    o3, sl3 = s3_d[k3]
                    oct_ok_q = ((o1 + o2 - o3 - 1) % 8 == 0)
                    hits.append((oct_ok_q, (k1, k2, k3), (o1, o2, o3), min(sl1, sl2, sl3)))
        print(f"  2-AND FOLD_K patch kr={kr_trip}: {len(hits)} hits", flush=True)
        for h in hits[:5]:
            print("     ", h)

    print(f"\nElapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
