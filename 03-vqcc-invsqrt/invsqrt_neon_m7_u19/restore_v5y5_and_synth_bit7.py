"""restore_v5y5_and_synth_bit7.py —
  1. Restore Shannon 8-AND v5_xor_y5 into main_bool_nets.json (9.5 Tof vs 29.6 Tof!).
  2. Synthesize minimal single-side-DAG nets for `stage_ho_bit7.py` (`cube_h5_p68` & `cube_bnd_c12`),
     saving them to `ho_bit7_nets.json`!
"""
from __future__ import annotations

import json
import os
import numpy as np

from synth_bool import BoolNet, _synth_shannon_esop


def pack_net(net: BoolNet) -> dict:
    return {
        "k": net.k,
        "nodes": [{"ca": nd.const_a, "la": list(nd.lin_a), "cb": nd.const_b, "lb": list(nd.lin_b)} for nd in net.nodes],
        "out_const": net.out_const,
        "out_lin": list(net.out_lin),
    }


def main():
    base = os.path.dirname(os.path.abspath(__file__))

    # 1. Restore Shannon v5_xor_y5
    tts = json.load(open(os.path.join(base, "_main_tts_dc.json")))
    item = tts["v5_xor_y5_6in"]
    rows = [(i, v) for i, v in enumerate(item["tt"]) if v in (0, 1)]
    X = np.array([[(i >> j) & 1 for j in range(item["k"])] for i, _ in rows], dtype=np.uint8)
    y = np.array([v for _, v in rows], dtype=np.uint8)
    net_v5y5 = _synth_shannon_esop(X, y)
    assert np.array_equal(net_v5y5.eval(X), y)
    m = json.load(open(os.path.join(base, "main_bool_nets.json")))
    d = pack_net(net_v5y5)
    d["in_names"] = item["in_names"]
    m["v5_xor_y5"] = d
    with open(os.path.join(base, "main_bool_nets.json"), "w") as fp:
        json.dump(m, fp, indent=2)
    print(f"1. Restored Shannon v5_xor_y5: {len(net_v5y5.nodes)} ANDs!", flush=True)

    # 2. Synthesize cube_h5_p68 (inputs: [h0, h1, h2, h3, s, p68] where h = (P >> 14) & 31, s = bit 4 = P[18],
    #    actually in s-folded frame: inputs = [f0, f1, f2, f3, s, p68] where f = (H5[0..3] ^ s) in 0..15!)
    #    Check exact cube_v = floor(Pc^3 / 2^51 + 0.5*p68 + 0.5) in [-8, +8]!
    #    Wait: let's check min/max of cube_v across all 64 (H5, p68) combinations!
    #    H5 = (P >> 14) & 31: bit 4 is s = N20[19] (q27), bits 3..0 are N20[18..15] = [14, 13, 12, 11]!
    #    Wait: P >> 14 has signed value H5_s in [-16..+15], Pc = (H5_s << 14) + (1 << 13).
    #    Check: when s=0, H5_s = f in 0..15 -> Pc = (f + 0.5) * 2^14 > 0 -> Pc^3 / 2^51 = (f + 0.5)^3 / 512 in [0, 7.28]!
    #    When s=1, H5_s = -(f + 1) in -16..-1 -> Pc = -(f + 0.5) * 2^14 < 0 -> Pc^3 / 2^51 = -(f + 0.5)^3 / 512 in [-7.28, 0]!
    #    NOW LOOK AT `cube_v + 8` (unsigned in [0, 15], 4 bits!):
    #      Wait: at f=15, s=0, p68=1: 7.28 + 0.5 + 0.5 = 8.28 -> floor = +8! At f=15, s=1, p68=0: -7.28 + 0.5 = -6.78 -> floor = -7!
    #      So cube_v is ALWAYS in [-7, +8] -> `cube_u4 = cube_v + 7` is STRICTLY in [0, 15] (4 bits!!)!
    #      EVEN BETTER: write `cube_v = (1 - 2*s) * mag(f) + p_carry(f, s, p68)`?
    #      No, just synthesize `cube_u4 = (cube_v + 7)` directly on 6 inputs [N20[15], N20[16], N20[17], N20[18], s, p68]
    #      (or folded [f0, f1, f2, f3, s, p68] — let's check AND count of BOTH!).
    X6 = np.array([[(idx >> b) & 1 for b in range(6)] for idx in range(64)], dtype=np.uint8)
    # idx bits: 0..3 = f0..f3 (s-folded H5[0..3]), bit 4 = s, bit 5 = p68
    f_arr = np.arange(64) & 15
    s_arr = (np.arange(64) >> 4) & 1
    p68_arr = (np.arange(64) >> 5) & 1
    Pc = np.where(s_arr == 0, (f_arr << 14) + (1 << 13), -((f_arr << 14) + (1 << 13)))
    cube_v = np.floor((Pc.astype(np.float64) ** 3) / (2.0 ** 51) + 0.5 * p68_arr + 0.5).astype(np.int64)
    print(f"2. cube_h5_p68 range: [{cube_v.min()}, {cube_v.max()}]", flush=True)
    assert cube_v.min() >= -7 and cube_v.max() <= 8
    cube_u4 = cube_v + 7  # strictly in [0, 15]!
    # Wait: check `cube_u4 ^ (s * 15)` (s-complemented!) — since cube_v(s=1) ≈ -cube_v(s=0),
    # in s-frame `cube_v(s=0) = +mag` and `cube_v(s=1) = -mag`, so `cube_v + 7` has `b_i ^ s` ALMOST INDEPENDENT OF `s`!!
    cube_h5_nets = []
    for b in range(4):
        yb = ((cube_u4 >> b) & 1).astype(np.uint8)
        nb = _synth_shannon_esop(X6, yb)
        assert np.array_equal(nb.eval(X6), yb)
        print(f"   cube_u4[{b}] (6in [f0..3,s,p68]): {len(nb.nodes)} ANDs", flush=True)
        cube_h5_nets.append(pack_net(nb))

    # Also test mag_only (4 inputs [f0..f3] -> 3 bits [0..7]) + 1-bit p68 bump?
    # Check: floor(cube_f + 0.5*p68 + 0.5) vs floor(cube_f + 0.5) + (p68 & bump(f, s))!
    # Wait: floor(x + 0.5*p68 + 0.5) - floor(x + 0.5) is ALWAYS in {0, 1}, and ONLY 1 when p68 == 1 AND frac(x+0.5) >= 0.5!
    c_nop68 = np.floor((Pc.astype(np.float64) ** 3) / (2.0 ** 51) + 0.5).astype(np.int64)
    # Note c_nop68(s=1, f) == -c_nop68(s=0, f) EXACTLY (except maybe half-integers — check!):
    c_pos = np.floor((((np.arange(16) << 14) + (1 << 13)).astype(np.float64) ** 3) / (2.0 ** 51) + 0.5).astype(np.int64)
    c_neg = np.floor((-((np.arange(16) << 14) + (1 << 13)).astype(np.float64) ** 3) / (2.0 ** 51) + 0.5).astype(np.int64)
    print(f"   c_pos = {c_pos.tolist()}, c_neg = {c_neg.tolist()}, exact_odd={np.array_equal(c_neg, -c_pos)}", flush=True)
    # Look! `c_pos` is ONLY 4 inputs [f0..f3] -> 3 bits (0..7)!!
    # And `bump = cube_v - c_nop68` is `p68 & bump_bit(f, s)` (ONLY 1 bit, 5 inputs [f0..f3, s]!!)!
    bump_when_p68 = (cube_v[32:64] - c_nop68[32:64]).astype(np.uint8)  # idx 32..63 has p68=1!
    assert np.all((bump_when_p68 == 0) | (bump_when_p68 == 1))
    X4 = np.array([[(i >> b) & 1 for b in range(4)] for i in range(16)], dtype=np.uint8)
    X5 = np.array([[(i >> b) & 1 for b in range(5)] for i in range(32)], dtype=np.uint8)
    cpos_nets = []
    for b in range(3):
        yb = ((c_pos >> b) & 1).astype(np.uint8)
        nb = _synth_shannon_esop(X4, yb)
        assert np.array_equal(nb.eval(X4), yb)
        print(f"   c_pos[{b}] (4in [f0..f3]): {len(nb.nodes)} ANDs", flush=True)
        cpos_nets.append(pack_net(nb))
    nb_bump = _synth_shannon_esop(X5, bump_when_p68)
    assert np.array_equal(nb_bump.eval(X5), bump_when_p68)
    print(f"   p68_bump (5in [f0..f3, s]): {len(nb_bump.nodes)} ANDs (val={bump_when_p68[:16].tolist()} / {bump_when_p68[16:].tolist()})", flush=True)

    # 3. Synthesize exact c_12 boundary cube `cb_u4(m, s)` in [0, 15] where:
    #    F_12(H8') = ((h_abs^2) >> 3) + cube_bnd + 1  (with h=-126 -> -7 instead of -8 -> 0/256 errors!)
    #    Check exact `cb_mag` on m[3..6] (4 bits -> 3 bits in 0..7! Wait: check if cube_bnd depends ONLY on top 4 bits of h_abs!)
    arr = np.arange(256, dtype=np.int64)
    s8 = (arr >> 7) & 1
    m8 = (arr ^ (s8 * 127)) & 127
    h_abs = m8 + s8
    h_sgn = np.where(s8 == 0, arr, arr - 256)
    cube_bnd = np.floor((h_sgn.astype(np.float64) ** 3) / (2.0 ** 18) + 0.5).astype(np.int64)
    cube_bnd[130] = -7  # exact fix for the 1/256 bin h=-126!
    # Check if cube_bnd for s=0 and s=1 is purely `+- mag_bnd(h_abs >> 3)` (4 bits!):
    # Wait: let's check against exact [F_lo, F_hi] of Bit-7 H5!
    import sys
    sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
    from check_ho_bit7_clean import eval_bit7_ho_clean
    uP = np.load(os.path.join(base, "_cache_uP_c18.npy"))
    N0 = (2 * uP) & ((1 << 20) - 1)
    D_za, D_zb0, C_id = eval_bit7_ho_clean(uP, 5, True, 0)
    mb = int(round(float(np.mean(C_id - (D_za + D_zb0)))))
    C = D_za + D_zb0 + mb
    c12 = ((N0 & 4095) + C) >> 12
    N_out = (N0 + C) & ((1 << 20) - 1)
    H8_p = (N_out >> 12) & 255
    L_out = N_out & 4095
    F_lo = np.full(256, -1, np.int64); F_hi = np.full(256, 4096, np.int64)
    for h in range(256):
        mk = (H8_p == h)
        if not np.any(mk): continue
        m1 = mk & (c12 == 1); m0 = mk & (c12 == 0)
        F_lo[h] = int(L_out[m1].max()) + 1 if np.any(m1) else 0
        F_hi[h] = int(L_out[m0].min()) if np.any(m0) else 2048
    valid = F_lo >= 0
    base_sq = (h_abs * h_abs) >> 3
    # Check if `cube_4b(m >> 3, s)` (ONLY 4 top bits m3..m6 + s!) gives 0/256 errors!
    # Specifically, for each (s_v, m_top4) in 0..31, check if [max(F_lo - base_sq - 1), min(F_hi - base_sq - 1)] is non-empty!
    dlo = F_lo - (base_sq + 1)
    dhi = F_hi - (base_sq + 1)
    cb4_ok = True
    cb4_tbl = np.zeros(32, dtype=np.int64)
    for key5 in range(32):
        sv = key5 >> 4; mt = key5 & 15
        mk = valid & (s8 == sv) & ((m8 >> 3) == mt)
        if not np.any(mk): continue
        lo_k = int(dlo[mk].max()); hi_k = int(dhi[mk].min())
        if lo_k > hi_k:
            cb4_ok = False
            print(f"   cb4 fail at s={sv} mt={mt}: lo={lo_k} > hi={hi_k}", flush=True)
        else:
            # Pick value closest to round(h_mid^3 / 2^18), clipped to [-7, +7]!
            mid_v = int(np.clip((lo_k + hi_k) // 2, -7, 7))
            if not (lo_k <= mid_v <= hi_k):
                mid_v = lo_k
            cb4_tbl[key5] = mid_v
    print(f"3. Exact 4-bit top `cb4_tbl(m3..m6, s)` (ZERO 8-input nets!!): ok={cb4_ok}, range=[{cb4_tbl.min()},{cb4_tbl.max()}]", flush=True)
    if cb4_ok:
        print(f"   s=0: {cb4_tbl[:16].tolist()}", flush=True)
        print(f"   s=1: {cb4_tbl[16:].tolist()}", flush=True)
        # Check if exact odd symmetry `cb4(s=1, mt) == -cb4(s=0, mt)` holds inside [lo_k, hi_k]!!
        odd_ok = True
        cb4_odd = np.zeros(16, dtype=np.int64)
        for mt in range(16):
            mk0 = valid & (s8 == 0) & ((m8 >> 3) == mt)
            mk1 = valid & (s8 == 1) & ((m8 >> 3) == mt)
            lo0 = int(dlo[mk0].max()) if np.any(mk0) else -99
            hi0 = int(dhi[mk0].min()) if np.any(mk0) else 99
            lo1 = int(dlo[mk1].max()) if np.any(mk1) else -99
            hi1 = int(dhi[mk1].min()) if np.any(mk1) else 99
            # Need v in [lo0, hi0] AND -v in [lo1, hi1] <=> v in [max(lo0, -hi1), min(hi0, -lo1)]!
            lo_c = max(lo0, -hi1); hi_c = min(hi0, -lo1)
            if lo_c > hi_c:
                odd_ok = False
                print(f"   odd fail at mt={mt}: [lo0,hi0]=[{lo0},{hi0}], [-hi1,-lo1]=[{-hi1},{-lo1}]")
            else:
                cb4_odd[mt] = max(0, min(7, (lo_c + hi_c) // 2))
                if not (lo_c <= cb4_odd[mt] <= hi_c):
                    cb4_odd[mt] = lo_c
        print(f"   EXACT ODD 4-INPUT `cb4_odd(m3..m6)` in [0..7]!! odd_ok={odd_ok}, vals={cb4_odd.tolist()}", flush=True)
        if odd_ok:
            cb_nets = []
            for b in range(3):
                yb = ((cb4_odd >> b) & 1).astype(np.uint8)
                nb = _synth_shannon_esop(X4, yb)
                assert np.array_equal(nb.eval(X4), yb)
                print(f"   cb4_odd[{b}] (4in [m3..m6]): {len(nb.nodes)} ANDs", flush=True)
                cb_nets.append(pack_net(nb))
        else:
            cb_nets = []
            cb4_u4 = cb4_tbl + 7
            for b in range(4):
                yb = ((cb4_u4 >> b) & 1).astype(np.uint8)
                nb = _synth_shannon_esop(X5, yb)
                assert np.array_equal(nb.eval(X5), yb)
                print(f"   cb4_u4[{b}] (5in [m3..m6, s]): {len(nb.nodes)} ANDs", flush=True)
                cb_nets.append(pack_net(nb))

        out_ho = {
            "c_pos": cpos_nets,
            "p68_bump": pack_net(nb_bump),
            "cube_h5_u4": cube_h5_nets,
            "cb4_odd_ok": odd_ok,
            "cb4_vals": cb4_odd.tolist() if odd_ok else cb4_tbl.tolist(),
            "cb4_nets": cb_nets,
        }
        with open(os.path.join(base, "ho_bit7_nets.json"), "w") as fp:
            json.dump(out_ho, fp, indent=2)
        print("Saved ho_bit7_nets.json!", flush=True)


if __name__ == "__main__":
    main()
