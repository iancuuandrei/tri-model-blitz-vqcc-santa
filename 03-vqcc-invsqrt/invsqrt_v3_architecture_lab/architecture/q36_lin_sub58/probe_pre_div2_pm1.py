# SPDX-License-Identifier: Apache-2.0
"""15-sec 3.13M test of PRE-DIV2 FOLD_K with `D + (0, -1, +1)` (exact, mod 16, mod 8, mod 4)
-> FREES F[3] BEFORE DIV2 -> DIV2_mux17@C7 = 241.00 T (-9.50 T!!)!
"""
from __future__ import annotations

import os, sys, time
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36M8 = ARCH / "q36_m8"
for _p in (HERE, SKIP, SKIP / "vendor", Q36M8):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from screen_front import load_reference, norm_root_m7_full, div2_m7_from_D19, main_m, MAX_X, offset
from screen_sandwich_3m import div1_f5_dm1
from screen_l6_l7_3m import eval_both_parity


def apply_mod_pm1(D, k, k8_delta, k9_delta, nbits):
    """Apply `D[0..nbits-1] = (D[0..nbits-1] + delta) mod 2^nbits` (or exact if nbits==19)!"""
    out = D.copy()
    mask = (1 << nbits) - 1
    for kv, dv in ((8, k8_delta), (9, k9_delta)):
        m = (k == kv)
        if nbits == 19:
            out[m] = D[m] + dv
        else:
            lo = (D[m] + dv) & mask
            out[m] = (D[m] & ~mask) | lo
    return out


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x).astype(np.uint64) << 61
    k, q, dl = norm_root_m7_full(x)
    rand_idx = np.random.default_rng(12345).integers(256, MAX_X, 2500)

    D_1ms = div1_f5_dm1(q, dl, "1ms")
    D_s = div1_f5_dm1(q, dl, "s")

    # Build L=5 s15_full + m5_ex table (b16=+2)
    L = 5; B = 14; half = 1 << (B - 1); t_arr = np.arange(-half, half, dtype=np.int64)
    zb = lambda i: (t_arr < 0).astype(np.int64) if i == 1 else (~t_arr >> (B - i)) & 1
    q16 = np.zeros_like(t_arr)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= 15: q16 += 3 * (1 << (15 - i - j)) * (1 - (zb(i) ^ zb(j)))
    q16 -= q16[half]
    sgn = 1 - 2 * (t_arr < 0).astype(np.int64); mag = np.where(t_arr < 0, ~t_arr, t_arr)
    bin5 = ((mag >> (B - 2)) & 1) << 4 | ((mag >> (B - 3)) & 1) << 3 | ((mag >> (B - 4)) & 1) << 2 | ((mag >> (B - 5)) & 1) << 1 | ((mag >> (B - 6)) & 1)
    m5_ex = np.minimum(17, np.rint(20.0 * (((bin5 + 0.5) / 32.0)**3)).astype(np.int64))
    hP_l5_17 = (q16 + sgn * m5_ex * 8 + 2) >> 4

    for dname, D_raw in [("F5_1ms", D_1ms), ("F5_s  ", D_s)]:
        for k8d, k9d in [(-1, +1), (+1, -1)]:
            for nb in (2, 3, 4, 19):
                Dm = apply_mod_pm1(D_raw, k, k8d, k9d, nb)
                injD = len(set(zip(Dm[:255].tolist(), q[:255].tolist())))
                _, P, w2 = div2_m7_from_D19(q, Dm, F2=1, mux_upto=17)
                injP = len(set(zip(P[:255].tolist(), q[:255].tolist())))
                if w2 or injD < 255 or injP < 255:
                    print(f"  SKIP {dname} ({k8d:+d},{k9d:+d}) nb={nb:2d}: w2={w2} injD={injD} injP={injP}", flush=True)
                    continue
                top_cap = 262143 - int(P.max())
                hP = np.minimum(top_cap, hP_l5_17)
                u0 = 2 * (P + hP[(P >> L) + half])
                if int((u0 ^ 1).max()) >= 524288 or int(u0.min()) < -524288:
                    print(f"  OVF  {dname} ({k8d:+d},{k9d:+d}) nb={nb:2d}: Pmax={P.max()}", flush=True)
                    continue
                y0, _, wb0 = main_m(q, u0, 7, 3); y1, _, wb1 = main_m(q, u0 ^ 1, 7, 3)
                if wb0 or wb1: continue
                m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 33)
                t_extra = {2: 2.0, 3: 4.0, 4: 6.0, 19: 36.0}[nb]
                tag = "BOOM!!" if m33 > 70_000_000 else ("WIN!  " if m33 > 0 else "FAIL  ")
                print(
                    f"  {tag} {dname} ({k8d:+d},{k9d:+d}) nb={nb:2d} (cost +{t_extra:4.1f}T, net {-9.5+t_extra:+5.1f}T!): "
                    f"Pmax={P.max()}(cap={top_cap}) | L5 R33={m33/1e6:+6.1f}M ({c33:6.2f}T, wx={wx33:7d})",
                    flush=True,
                )
    print(f"Done in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
