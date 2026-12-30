# SPDX-License-Identifier: Apache-2.0
"""Comprehensive structural analysis of m=6, F1=5, F2=1 Q35 MAIN."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "engine" / "vendor"))

import short_end
from short_body import front, formula, inputs, batches, N, E

def main():
    cfg = json.loads((ROOT / "body_select0.json").read_text())
    db = front(0)
    t, q, c3 = formula(0)
    f = ((q + np.minimum(c3, 60) + 1) & ~1) + (t & 1)

    # Scan all N inputs in batches
    umin = np.full(64, 1 << 60, dtype=np.int64)
    umax = np.full(64, -(1 << 60), dtype=np.int64)
    h_sets = [set() for _ in range(64)]
    # Check w21 = y[20] determinability from (v, w20) and (v, w20, w19)
    w21_by_vw20 = {}
    w21_by_vw20_19 = {}
    w22_by_vw21 = {}
    w23_by_vw21 = {}
    w24_by_vw21 = {}
    w25_by_vw21 = {}
    # Check (v, X) where X = u >> 14 (7-bit signed) and X_hi = u >> 15 (6-bit signed)
    vx_pairs = set()
    vxhi_to_h = {}
    # Also check R14_hi = ((2^27 + u) - (2h+1)*d*2^14) >> 14
    r14hi_by_v = [set() for _ in range(64)]
    r14hi_minmax = np.zeros((64, 2), dtype=np.int64)
    r14hi_minmax[:, 0] = 1 << 60
    r14hi_minmax[:, 1] = -(1 << 60)

    # Also check (v, r22, r21) -> h and (v, w21) -> (w22, w23, w24, w25)
    for sl in batches():
        d0 = db[sl]
        p = d0['p'].astype(np.int64)
        qv = d0['q'].astype(np.int64)
        v = qv - 64
        d = 2 * qv + 1
        u = 2 * p + f[(p >> 6) + 8192]
        # Actual u after CNOT parity repair (only changes bit 0 of u!)
        # Note: u >> 1 is identical before and after CNOT repair!
        h = ((1 << 27) + u) // (d << 15)
        r14 = (1 << 27) + u - ((2 * h + 1) * d << 14)
        r14hi = r14 >> 14
        # Compute y20 (w21) and y19 (w20) and y18 (w19)
        # Note: in BM, row 13 uses sign s13 = (r14 < 0) = ~w21
        s13 = (r14 < 0).astype(np.int64)
        w21 = 1 - s13
        r13 = r14 - (1 - 2 * s13) * (d << 13)
        s12 = (r13 < 0).astype(np.int64)
        w20 = 1 - s12
        r12 = r13 - (1 - 2 * s12) * (d << 12)
        s11 = (r12 < 0).astype(np.int64)
        w19 = 1 - s11

        X = u >> 14
        Xhi = u >> 15
        for vv in range(64):
            mask = (v == vv)
            if not np.any(mask):
                continue
            umin[vv] = min(umin[vv], int(u[mask].min()))
            umax[vv] = max(umax[vv], int(u[mask].max()))
            h_sets[vv].update(np.unique(h[mask]).tolist())
            r14hi_minmax[vv, 0] = min(r14hi_minmax[vv, 0], int(r14hi[mask].min()))
            r14hi_minmax[vv, 1] = max(r14hi_minmax[vv, 1], int(r14hi[mask].max()))

        # Vectorized unique keys
        k_vw21 = (v << 1) | w21
        for key, hv in np.unique(np.column_stack([k_vw21, h]), axis=0):
            key = int(key); hv = int(hv)
            w22_by_vw21.setdefault(key, set()).add(hv & 1)
            w23_by_vw21.setdefault(key, set()).add((hv >> 1) & 1)
            w24_by_vw21.setdefault(key, set()).add((hv >> 2) & 1)
            w25_by_vw21.setdefault(key, set()).add((hv >> 3) & 1)

        k_vw20 = (v << 1) | w20
        for key, bv in np.unique(np.column_stack([k_vw20, w21]), axis=0):
            w21_by_vw20.setdefault(int(key), set()).add(int(bv))

        k_vw2019 = (v << 2) | (w20 << 1) | w19
        for key, bv in np.unique(np.column_stack([k_vw2019, w21]), axis=0):
            w21_by_vw20_19.setdefault(int(key), set()).add(int(bv))

        k_vxhi = (v << 6) | (Xhi & 63)
        for key, hv in np.unique(np.column_stack([k_vxhi, h]), axis=0):
            vxhi_to_h.setdefault(int(key), set()).add(int(hv))

        k_vx = (v << 7) | (X & 127)
        vx_pairs.update(np.unique(k_vx).tolist())

    print("=== 1. Per-v U range and h values ===")
    n_const_h = sum(len(s) == 1 for s in h_sets)
    n_two_h = sum(len(s) == 2 for s in h_sets)
    n_more_h = sum(len(s) > 2 for s in h_sets)
    print(f"v with 1 h-value: {n_const_h}, 2 h-values: {n_two_h}, >2 h-values: {n_more_h}")
    for vv in range(64):
        d = 129 + 2 * vv
        hs = sorted(h_sets[vv])
        if len(hs) > 1 or vv < 8 or vv > 58:
            print(f"  v={vv:2d} (d={d:3d}): U=[{umin[vv]:8d}, {umax[vv]:8d}] "
                  f"X=[{umin[vv]>>14:4d}, {umax[vv]>>14:4d}] h={hs} "
                  f"R14_hi=[{r14hi_minmax[vv,0]:4d}, {r14hi_minmax[vv,1]:4d}]")

    print("\n=== 2. Determinability of w22..w25 from (v, w21) ===")
    for name, mp in [("w22", w22_by_vw21), ("w23", w23_by_vw21), ("w24", w24_by_vw21), ("w25", w25_by_vw21)]:
        conf = sum(len(s) > 1 for s in mp.values())
        print(f"  {name} from (v, w21): {len(mp)}/128 reachable keys, {conf} conflicts")

    print("\n=== 3. Determinability of w21 from (v, w20) and (v, w20, w19) ===")
    conf20 = sum(len(s) > 1 for s in w21_by_vw20.values())
    conf2019 = sum(len(s) > 1 for s in w21_by_vw20_19.values())
    print(f"  w21 from (v, w20):      {len(w21_by_vw20)}/128 reachable keys, {conf20} conflicts")
    print(f"  w21 from (v, w20, w19): {len(w21_by_vw20_19)}/256 reachable keys, {conf2019} conflicts")

    # Check if w22..w25 depend on v[0]!
    print("\n=== 4. Minimum variable support for w22..w25 from (v[0..5], w21) ===")
    for name, mp in [("w22", w22_by_vw21), ("w23", w23_by_vw21), ("w24", w24_by_vw21), ("w25", w25_by_vw21)]:
        # check dropping v0, v1, ..., or w21
        for drop_name, mask_keep in [
            ("all (v0..5,w21)", 0b1111111),
            ("drop w21 (v0..5)", 0b1111110),
            ("drop v0 (v1..5,w21)", 0b1111101),
            ("drop v0,v1 (v2..5,w21)", 0b1111001),
            ("drop v0,w21 (v1..5)", 0b1111100),
            ("drop v0,v1,w21 (v2..5)", 0b1111000),
        ]:
            proj = {}
            for k, vals in mp.items():
                pk = k & mask_keep
                proj.setdefault(pk, set()).update(vals)
            c_cnt = sum(len(s) > 1 for s in proj.values())
            if c_cnt == 0:
                print(f"  {name}: {drop_name} -> 0 conflicts ({len(proj)} care states)")

    print(f"\n=== 5. Reachable (v, Xhi) = {len(vxhi_to_h)}/4096, (v, X) = {len(vx_pairs)}/8192 ===")
    conf_vxhi = sum(len(s) > 1 for s in vxhi_to_h.values())
    print(f"  h from (v, Xhi): {conf_vxhi} conflicts")

    # Check how many v actually have h changing as a function of X!
    print("\n=== 6. Exact h threshold analysis per v ===")
    for vv in range(64):
        hs = sorted(h_sets[vv])
        if len(hs) > 1:
            d = 129 + 2 * vv
            # find boundary Xhi where h jumps
            xs_lo = [k & 63 for k, s in vxhi_to_h.items() if (k >> 6) == vv and min(s) == hs[0]]
            xs_hi = [k & 63 for k, s in vxhi_to_h.items() if (k >> 6) == vv and max(s) == hs[1]]
            xs_lo = [x - 64 if x >= 32 else x for x in xs_lo]
            xs_hi = [x - 64 if x >= 32 else x for x in xs_hi]
            # Exact threshold: 4096 + Xhi >= hs[1]*d => Xhi >= hs[1]*d - 4096
            thr = hs[1] * d - 4096
            print(f"  v={vv:2d} (d={d:3d}): h in {hs}, Xhi_lo=[{min(xs_lo):3d}..{max(xs_lo):3d}], "
                  f"Xhi_hi=[{min(xs_hi):3d}..{max(xs_hi):3d}], exact thr={thr:3d}")

if __name__ == "__main__":
    main()
