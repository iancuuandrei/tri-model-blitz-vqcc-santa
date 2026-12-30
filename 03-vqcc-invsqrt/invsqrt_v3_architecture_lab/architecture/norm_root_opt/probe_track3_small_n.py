# SPDX-License-Identifier: Apache-2.0
"""Track 3 Probe: Comprehensive attack on SMALL_N (7.00 T + 0.25 T direct T)!
Tests ALL 3 first-principles alternatives:
  A. Full scan of ALL n in [2^20, 2^22) (ODD + EVEN!) at k_route in {7, 8, 9} with current angles,
     AND with relaxed slack (testing LP re-fit!) to find 0-2 T SMALL_N encodings!
  B. Exact trace of x = 1, 2, 3 pass-through as:
     (b1) x << 18 (ZERO SMALL_N in NORM -> -7.00 T!!)
     (b2) (x << 18) | (1 << 20) and (x << 18) | (1 << 21) (1-CCX bit-set!)
     (b3) x << 20 (k=10 -> exact 1/sqrt(n) = 1/sqrt(4x), 0 direct T!)
     through ROOT -> CENTRE -> DIV1 -> FOLD_K -> DIV2 -> FIVE -> MAIN -> END!
  C. Check direct-T / S / Z / 1-gate patches on x << 18!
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

from numeric import M, reference
from folded import correction
from router import observable
from idle import adjusted
import angles
import build_q36_back_end as bq
import bm_opt
import endpoint_opt

def main():
    t0 = time.time()
    # Load q36_back_end champion config (margin = 40,032,813!) AND skip config!
    cfg = bq.load_config(BACKEND / "champion_config.json")
    taps = cfg["taps"]
    coeff = endpoint_opt.fit_bareiss(
        cfg["witness"], cfg["boundary"], cfg["mask_int"], taps=taps, fmask=cfg["fmask"]
    )
    print(f"Champion angles: margin={coeff['margin']:,}, charge={coeff['charge']:.6f} T, bias={coeff['bias']}")
    delta = np.array(coeff["delta"], dtype=np.int64)
    bias = int(coeff["bias"])
    corr = correction()

    x3 = np.array([1, 2, 3], dtype=np.int64)
    t_ref, tol = reference(x3)
    for j in range(3):
        print(f"  x={j+1}: t_ref={int(t_ref[j])} (t_ref/2^64={int(t_ref[j])/2**64:.10f}), tol={int(tol[j]):,}")

    def trace_normalized(ns, k_route_val, label=""):
        """Trace arbitrary 22-bit integers ns (even < 2^20!) through EXACT gate-level ROOT/CENTRE/DIV1/DIV2/FIVE/MAIN/END!"""
        ns = np.asarray(ns, dtype=np.int64)
        # Note: M.norm_root normalizes its input! If ns < 2^20 we must run st_root+st_centre directly on ns!
        # Let's simulate st_root + st_centre via K.Sim so we are 100% EXACT even for ns < 2^20 (overflow/wrap)!
        from core import K, Tape
        import root as root_mod
        c = Tape(36)
        X = list(range(22))
        c.tag("ROOT")
        root_mod.st_root(c, X, 7)
        c.tag("CENTRE")
        root_mod.st_centre(c, X, 7)
        s = K.Sim(len(ns), 36, seed=1)
        s.set_word(range(22), ns)
        s.run(c.ops)
        v = s.get_word(range(15, 22)).astype(np.int64)
        d_raw = s.get_word(range(15)).astype(np.int64)
        dr = np.where(d_raw >= (1 << 14), d_raw - (1 << 15), d_raw)
        q = 128 + v
        # Now run M.div1, M.div2_dividend, M.div2, M.quotient, correction, adjusted (with champion taps!), observable!
        s_div1, _ = M.div1(q, dr)
        D = M.div2_dividend(s_div1, np.zeros_like(ns))
        code = [0, 1, 2][max(0, k_route_val - 7)]
        D_in = D ^ code
        z, _ = M.div2(q, D_in)
        _, P = M.quotient(z)
        ok_P = (P >= -262144) & (P < 262144)
        idx_c = np.clip((P >> 7) + 2048, 0, len(corr) - 1)
        u = 2 * P + corr[idx_c]
        k_arr = np.full_like(ns, k_route_val)
        y, r = bm_opt.adjusted(q, u, k_arr, taps=taps)
        w = observable(y, k_arr)
        A = ((w[:, None] >> np.arange(33, dtype=np.int64)) & 1)
        phi = (w.astype(np.uint64) << np.uint64(28)) + np.uint64(bias & ((1 << 64) - 1)) + (A @ delta).astype(np.uint64)
        if label:
            print(f"\n--- Trace {label} (k_route={k_route_val}) ---")
            for j in range(len(ns)):
                diff_u = np.uint64(int(t_ref[j])) - phi[j]
                oct_b = int(((diff_u + np.uint64(1 << 60)) >> np.uint64(61)) & np.uint64(7))
                err = int((phi[j] + (np.uint64(oct_b) << np.uint64(61)) - np.uint64(int(t_ref[j]))).view(np.int64))
                slack = int(tol[j]) - abs(err)
                # Also check mod 1/16 turn? (just for diagnostic)
                print(f"  x={j+1}: n={int(ns[j]):7d} (0x{int(ns[j]):06x}), q={int(q[j]):3d}, dr={int(dr[j]):7d}, "
                      f"D_raw={int(D[j]):7d}, P={int(P[j]):7d}, u={int(u[j]):7d}, w={int(w[j]):10d}, "
                      f"oct={oct_b}, err={err:+14d}, slack={slack:+14d} ({'PASS' if slack >= coeff['margin'] else 'FAIL'})")
        return q, dr, D, P, u, y, w, phi

    # 1. Baseline SMALL_N
    from norm_root import SMALL_N
    trace_normalized(SMALL_N, 8, "Baseline SMALL_N")

    # 2. Alternative B1: x << 18 (ZERO SMALL_N in NORM -> -7.00 T!!)
    trace_normalized([1 << 18, 2 << 18, 3 << 18], 9, "x << 18 at k_route=9")
    trace_normalized([1 << 18, 2 << 18, 3 << 18], 8, "x << 18 at k_route=8")

    # 3. Alternative B2: (x << 18) | (1 << 20) and (x << 18) | (1 << 21) (1 bit set!)
    for mask_hi in (1 << 20, 1 << 21, (1 << 20) | 1, (1 << 21) | 1):
        for kr in (8, 9):
            trace_normalized([(1 << 18) | mask_hi, (2 << 18) | mask_hi, (3 << 18) | mask_hi], kr, f"(x<<18)|0x{mask_hi:x}")

    # 4. Alternative B3: x << 20 (k=10) at k_route=9 and k_route=8!
    trace_normalized([1 << 20, 2 << 20, 3 << 20], 9, "x << 20 at k_route=9")
    trace_normalized([1 << 20, 2 << 20, 3 << 20], 8, "x << 20 at k_route=8")

    # 5. Alternative A: EXHAUSTIVE scan of ALL 3,145,728 integers n in [2^20, 2^22) (ODD + EVEN!)
    # at k_route in {7, 8, 9} (using fast vectorized M.norm_root since n in [2^20, 2^22)!)
    print("\n=== Exhaustive scan of ALL 3,145,728 ints in [2^20, 2^22) at k_route in {7, 8, 9} ===", flush=True)
    margin = int(coeff["margin"])
    all_n = np.arange(1 << 20, 1 << 22, dtype=np.int64)
    chunk = 262144
    # Precompute q, dr, D once (independent of k_route!)
    valid = {kr: {1: {}, 2: {}, 3: {}} for kr in (7, 8, 9)}
    valid_loose = {kr: {1: [], 2: [], 3: []} for kr in (7, 8, 9)}
    t1 = time.time()
    for start in range(0, len(all_n), chunk):
        batch = all_n[start:start + chunk]
        _, _, q, dr = M.norm_root(batch)
        s_d1, _ = M.div1(q, dr)
        D_base = M.div2_dividend(s_d1, np.zeros_like(batch))
        for kr in (7, 8, 9):
            code = [0, 1, 2][kr - 7]
            D_in = D_base ^ code
            z, _ = M.div2(q, D_in)
            _, P = M.quotient(z)
            u = 2 * P + corr[(P >> 7) + 2048]
            k_arr = np.full_like(batch, kr)
            y, _ = bm_opt.adjusted(q, u, k_arr, taps=taps)
            w = observable(y, k_arr)
            A = ((w[:, None] >> np.arange(33, dtype=np.int64)) & 1)
            phi = (w.astype(np.uint64) << np.uint64(28)) + np.uint64(bias & ((1 << 64) - 1)) + (A @ delta).astype(np.uint64)
            for j in range(3):
                diff_u = np.uint64(int(t_ref[j])) - phi
                oct_b = ((diff_u + np.uint64(1 << 60)) >> np.uint64(61)) & np.uint64(7)
                err = (phi + (oct_b << np.uint64(61)) - np.uint64(int(t_ref[j]))).view(np.int64)
                slack = int(tol[j]) - np.abs(err)
                ok = slack >= margin
                if np.any(ok):
                    for nv, ov, sl in zip(batch[ok], oct_b[ok], slack[ok]):
                        valid[kr][j + 1][int(nv)] = (int(ov), int(sl))
                ok_l = (slack >= 0) & (~ok)
                if np.any(ok_l):
                    for nv, ov, sl in zip(batch[ok_l], oct_b[ok_l], slack[ok_l]):
                        valid_loose[kr][j + 1].append((int(nv), int(ov), int(sl)))
    print(f"Full 3.15M x 3 k_route scan done in {time.time()-t1:.2f}s!", flush=True)
    for kr in (7, 8, 9):
        print(f"\n--- k_route = {kr} ---")
        for j in (1, 2, 3):
            vs = valid[kr][j]
            print(f"  x={j}: {len(vs)} strict (slack >= margin), {len(valid_loose[kr][j])} loose (0 <= slack < margin)")
            for nv, (ov, sl) in sorted(vs.items())[:12]:
                print(f"      n={nv:7d} (0x{nv:06x}, low4={nv&15:04b}, oct={ov}, slack={sl:,})")
        # Check low-Hamming / pair-saving / zero-t1 / zero-t2 triples!
        v1, v2, v3 = valid[kr][1], valid[kr][2], valid[kr][3]
        for ks in range(10):
            # Forward: X = x << (2*ks), so d1=n1^(1<<2ks), d2=n2^(2<<2ks), d3=n3^(3<<2ks)
            # t1 = 0 needed iff d1 == d3 (n1 ^ n3 == 2 << 2ks)
            # t2 = 0 needed iff d2 == d3 (n2 ^ n3 == 1 << 2ks)
            # OR t1 == t2 (d1 == d2 -> n1 ^ n2 == 3 << 2ks)
            p13 = [(n3 ^ (2 << (2*ks)), n3) for n3 in v3 if (n3 ^ (2 << (2*ks))) in v1]
            p23 = [(n3 ^ (1 << (2*ks)), n3) for n3 in v3 if (n3 ^ (1 << (2*ks))) in v2]
            p12 = [(n2 ^ (3 << (2*ks)), n2) for n2 in v2 if (n2 ^ (3 << (2*ks))) in v1]
            if p13 or p23 or p12:
                print(f"  [FWD-SAVE kr={kr}, ks={ks}] p13={p13[:4]}, p23={p23[:4]}, p12={p12[:4]}")
        # Also check if ANY n1, n2, n3 can be erased with 0-T using ANY bit b in 0..15 (for kr>=8) or 0..13 (for kr=7)!
        # AND check if n1 ^ n2 ^ n3 == 0? No, affine relation n1 ^ n2 ^ n3 == n0 means... wait:
        # For x = 1 (01), 2 (10), 3 (11): any affine function of (1, x0, x1) satisfies f(0) ^ f(1) ^ f(2) ^ f(3) = 0,
        # which has 3 free values (1, 2, 3) anyway! To eliminate BOTH t1 and t2, we need n1==n2==n3 (impossible, non-injective!).
        # To eliminate ONE of (t1, t2) forward, we need d1==d3 or d2==d3 or d1==d2!
        # WAIT: what if we DON'T use P[10] & x1 for t1, what if we ONLY need 1 AND if (n1,n2,n3) are at Hamming distance 1 from each other?
        # Wait: if n1 ^ n2 == 1 << b and n2 ^ n3 == ... still check all min Hamming pairwise XORs!
        if v1 and v2 and v3:
            best_h = []
            for n1 in v1:
                for n2 in v2:
                    for n3 in v3:
                        # Check if n1, n2, n3 are ALL non-zero in low 16 bits (separable from k>=8!)
                        if kr >= 8 and ((n1 & 0xFFFF) == 0 or (n2 & 0xFFFF) == 0 or (n3 & 0xFFFF) == 0):
                            continue
                        h12 = (n1 ^ n2).bit_count(); h13 = (n1 ^ n3).bit_count(); h23 = (n2 ^ n3).bit_count()
                        best_h.append((min(h12, h13, h23), h12 + h13 + h23, n1, n2, n3, v1[n1][0], v2[n2][0], v3[n3][0]))
            best_h.sort()
            print(f"  Best triples at kr={kr} (min_hw, sum_hw, n1, n2, n3, octs):")
            for row in best_h[:5]:
                print("     ", row)

if __name__ == "__main__":
    main()
