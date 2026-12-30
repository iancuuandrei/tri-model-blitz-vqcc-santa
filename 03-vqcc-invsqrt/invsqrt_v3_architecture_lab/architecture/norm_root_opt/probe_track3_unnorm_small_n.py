# SPDX-License-Identifier: Apache-2.0
"""Track 3 Probe: Check ALL unnormalized integers n in [0, 2^20) (1,048,576 ints!) at k_route in {7, 8, 9}
for valid SMALL_N replacements of x = 1, 2, 3, AND check if ANY triple (n1, n2, n3) across the FULL 22-bit
space [0, 2^22) eliminates t1 (fwd -1T), t2 (fwd -1T), t1_u/t2_u (rev -1T), or direct T (-0.25 T)!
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

    # Pre-build st_root + st_centre circuit once to simulate exact wrapped behavior on n in [0, 2^20)!
    c_rc = Tape(36)
    X = list(range(22))
    c_rc.tag("ROOT"); root_mod.st_root(c_rc, X, 7)
    c_rc.tag("CENTRE"); root_mod.st_centre(c_rc, X, 7)

    # Notice: st_root + st_centre ONLY reads X[4..21] (bits 0..3 pass straight through unchanged into dr[0..3]!!)!
    # So we ONLY need to simulate K.Sim on 2^16 = 65,536 values of n >> 4 for n in [0, 2^20) -> 0.5 SECONDS!!
    hi_vals = np.arange(0, 1 << 16, dtype=np.int64)
    s = K.Sim(len(hi_vals), 36, seed=1)
    s.set_word(range(22), hi_vals << 4)
    s.run(c_rc.ops)
    v_hi = s.get_word(range(15, 22)).astype(np.int64)
    dr_u = s.get_word(range(15)).astype(np.int64)
    dr_hi = np.where(dr_u >= (1 << 14), dr_u - (1 << 15), dr_u)
    q_hi = 128 + v_hi
    print(f"K.Sim st_root+st_centre on all 65,536 hi-words of [0, 2^20) done in {time.time()-t0:.2f}s!", flush=True)

    # Now expand low 4 bits (0..15) in chunks and scan all 1,048,576 ints in [0, 2^20) at k_route in {7, 8, 9}!
    valid_un = {kr: {1: {}, 2: {}, 3: {}} for kr in (7, 8, 9)}
    chunk_hi = 8192
    low16 = np.arange(16, dtype=np.int64)
    for st in range(0, len(hi_vals), chunk_hi):
        h_sl = hi_vals[st:st + chunk_hi]
        q_b = np.repeat(q_hi[st:st + chunk_hi], 16)
        dr_b = np.repeat(dr_hi[st:st + chunk_hi], 16) + np.tile(low16, len(h_sl))
        n_b = (np.repeat(h_sl, 16) << 4) | np.tile(low16, len(h_sl))
        # Keep only dr in legal 15-bit signed range [-16384, 16383] (low 4 bits are 0 in dr_hi, so adding 0..15 never overflows!)
        s_d1, _ = M.div1(q_b, dr_b)
        D_base = M.div2_dividend(s_d1, np.zeros_like(n_b))
        for kr in (7, 8, 9):
            code = [0, 1, 2][kr - 7]
            D_in = D_base ^ code
            z, _ = M.div2(q_b, D_in)
            _, P = M.quotient(z)
            okp = (P >= -262144) & (P < 262144)
            if not np.any(okp): continue
            P_ok = P[okp]; q_ok = q_b[okp]; n_ok = n_b[okp]
            u_ok = 2 * P_ok + corr[(P_ok >> 7) + 2048]
            oku = (u_ok >= -524288) & (u_ok < 524288) & ((u_ok ^ P_ok) >= 0)
            if not np.any(oku): continue
            u_ok = u_ok[oku]; q_ok = q_ok[oku]; n_ok = n_ok[oku]
            k_arr = np.full_like(n_ok, kr)
            y_ok, _ = bm_opt.adjusted(q_ok, u_ok, k_arr, taps=taps)
            w = observable(y_ok, k_arr) & ((1 << 33) - 1)
            A = ((w[:, None] >> np.arange(33, dtype=np.int64)) & 1)
            phi = (w.astype(np.uint64) << np.uint64(28)) + np.uint64(bias & ((1 << 64) - 1)) + (A @ delta).astype(np.uint64)
            for j in range(3):
                diff_u = np.uint64(int(t_ref[j])) - phi
                oct_b = ((diff_u + np.uint64(1 << 60)) >> np.uint64(61)) & np.uint64(7)
                err = (phi + (oct_b << np.uint64(61)) - np.uint64(int(t_ref[j]))).view(np.int64)
                slack = int(tol[j]) - np.abs(err)
                ok = slack >= margin
                if np.any(ok):
                    for nv, ov, sl in zip(n_ok[ok], oct_b[ok], slack[ok]):
                        valid_un[kr][j + 1][int(nv)] = (int(ov), int(sl))

    print(f"Full unnormalized [0, 2^20) scan done in {time.time()-t0:.2f}s!")
    # Merge with our previously found normalized [2^20, 2^22) solutions!
    norm_known = {
        7: {1: {1048576: (7, 1)}, 2: {v: (5, 1) for v in range(2430309, 2430314)}, 3: {v: (4, 1) for v in range(2738394, 2738399)}},
        8: {1: {1048576: (6, 1), 4194300: (7, 1), 4194301: (7, 1), 4194302: (7, 1), 4194303: (7, 1)},
            2: {1527887: (4, 1)}, 3: {1600561: (3, 1)}},
        9: {1: {1048576: (4, 1), 1864135: (5, 1), 4194302: (6, 1), 4194303: (6, 1)},
            2: {1254598: (2, 1), 2376755: (3, 1)}, 3: {2446327: (2, 1)}},
    }
    for kr in (7, 8, 9):
        print(f"\n--- k_route={kr} unnormalized hits in [0, 2^20) ---")
        for j in (1, 2, 3):
            print(f"  x={j}: {len(valid_un[kr][j])} hits: {list(valid_un[kr][j].items())[:8]}")
        # Combine normalized + unnormalized and check ALL pair-saving XORs (1<<(2ks), 2<<(2ks), 3<<(2ks))!
        v1 = {**norm_known[kr][1], **valid_un[kr][1]}
        v2 = {**norm_known[kr][2], **valid_un[kr][2]}
        v3 = {**norm_known[kr][3], **valid_un[kr][3]}
        for ks in range(10):
            p13 = [(n3 ^ (2 << (2*ks)), n3) for n3 in v3 if (n3 ^ (2 << (2*ks))) in v1]
            p23 = [(n3 ^ (1 << (2*ks)), n3) for n3 in v3 if (n3 ^ (1 << (2*ks))) in v2]
            p12 = [(n2 ^ (3 << (2*ks)), n2) for n2 in v2 if (n2 ^ (3 << (2*ks))) in v1]
            if p13 or p23 or p12:
                print(f"  *** PAIR-SAVING HIT kr={kr}, ks={ks}: p13={p13}, p23={p23}, p12={p12} ***")
        # Also check Hamming distance <= 3 between any pair!
        for n1 in v1:
            for n2 in v2:
                if (n1 ^ n2).bit_count() <= 3:
                    print(f"  Close (1,2) kr={kr}: n1=0x{n1:06x} n2=0x{n2:06x} xor=0x{n1^n2:06x} hw={(n1^n2).bit_count()}")
        for n1 in v1:
            for n3 in v3:
                if (n1 ^ n3).bit_count() <= 3:
                    print(f"  Close (1,3) kr={kr}: n1=0x{n1:06x} n3=0x{n3:06x} xor=0x{n1^n3:06x} hw={(n1^n3).bit_count()}")
        for n2 in v2:
            for n3 in v3:
                if (n2 ^ n3).bit_count() <= 3:
                    print(f"  Close (2,3) kr={kr}: n2=0x{n2:06x} n3=0x{n3:06x} xor=0x{n2^n3:06x} hw={(n2^n3).bit_count()}")

if __name__ == "__main__":
    main()
