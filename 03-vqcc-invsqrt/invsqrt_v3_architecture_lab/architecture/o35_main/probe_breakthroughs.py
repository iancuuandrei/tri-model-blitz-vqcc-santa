# SPDX-License-Identifier: Apache-2.0
"""Rapid quantitative probe of all high-leverage non-LUT MAIN saving candidates:
  1. Reclaiming r[22] (~w21) and r[21] (~w20) in BM_TAIL + BM(0..12) reverse (C=3->4 saves 8.0T gross, C=3->5 saves 15.5T!)
  2. Direct computation of w25, w24, w23 from (v, U_hi) at HEAD entry!
  3. Non-wrapping / minimal-cost centers: Design B (h_2bit), Design C (h_lin family), constant K sweep!
  4. Exact audit of body_select0.json taps on r[22], r[21], k, etc.
  5. Exact audit of BM_TAIL rows and whether any wire/carry/tap optimization exists.
"""
import sys
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(HERE))

from fast_synth import load_cache, care_bitvecs, search_mc, min_quad_rank
from prefix import anf


def main():
    v, u13s = load_cache()
    Xs = u13s >> 1
    Xhi = Xs >> 1
    d = 129 + 2 * v
    h = (4096 + Xhi) // d
    R14 = 8192 + Xs - (2 * h + 1) * d
    s13 = (R14 < 0).astype(np.int64)
    # R13 >> 13 = 2*R14 + (u13s & 1) + (2*s13 - 1)*d  (wait: check exact!)
    # Let's compute exact R13 >> 13:
    # 2^27 + u = 2^13 * (2^14 + u13s) + u[0..12]
    # R14 = 2^27 + u - (2h+1)*d*2^14 => R14 >> 13 = 2^14 + u13s - 2*(2h+1)*d
    # R13 = R14 + (2*s13 - 1)*d*2^13 => R13 >> 13 = 2^14 + u13s - (4h + 3 - 2*s13)*d
    R13_13 = 16384 + u13s - (4 * h + 3 - 2 * s13) * d
    s12 = (R13_13 < 0).astype(np.int64)
    vbits = [(v >> i) & 1 for i in range(6)]
    w25 = (h >> 3) & 1
    w24 = (h >> 2) & 1
    w23 = (h >> 1) & 1
    w22 = h & 1
    w21 = 1 - s13
    w20 = 1 - s12

    print("=== 1. Wire Reclaim Probe: r[22] (~w21 = s13) from (v, R13_top) ===", flush=True)
    print(f"  R13>>13 range: [{R13_13.min()}, {R13_13.max()}] (9b signed [-256, 255] = r[13..21])")
    # Check subsets of R13_13 bits (bits 0..8 correspond to wires r[13..21]!)
    for low_bit in range(8, -1, -1):
        rbits = [((R13_13 >> b) & 1) for b in range(low_bit, 9)]
        cv = care_bitvecs(vbits + rbits, s13)
        if cv is None:
            # Count how many (v, rbits) keys conflict
            key = np.zeros(len(v), dtype=np.int64)
            for i, col in enumerate(vbits + rbits):
                key |= (col & 1) << i
            uk, idx, inv = np.unique(key, return_index=True, return_inverse=True)
            confs = int(len(np.unique(key[s13[idx][inv] != s13])))
            print(f"  (v[0..5], R13[{13+low_bit}..21]) ({6+9-low_bit:2d} bits): CONFLICTS ({confs} keys)")
        else:
            M = cv[0]
            print(f"  (v[0..5], R13[{13+low_bit}..21]) ({6+9-low_bit:2d} bits): ZERO CONFLICTS! M={M}")
            # Also try dropping low v bits!
            for v_lo in range(1, 5):
                cv2 = care_bitvecs(vbits[v_lo:] + rbits, s13)
                if cv2 is not None:
                    print(f"    also 0 conflicts with v[{v_lo}..5] (M={cv2[0]})")

    # Wait: check SEPARATION of R13_13 when s13=0 vs s13=1 for every v!
    # Wait: on ALL 64 v's, how many v's have BOTH s13=0 and s13=1?
    split_s13 = [vv for vv in range(64) if len(set(s13[v == vv].tolist())) == 2]
    print(f"  s13 split v's: {len(split_s13)}/64")
    # For each v in split_s13, compare max(R13_13 | s13=0) vs min(R13_13 | s13=1)!
    # Notice: when s13=0, R13_13 = 16384+u13s-(4h+3)d; when s13=1, R13_13 = 16384+u13s-(4h+1)d!
    # Wait: when h ALSO splits at v, there are 2 intervals! Check if s13 is a SINGLE threshold on R13_13 per v!
    non_mono = 0
    for vv in split_s13:
        m0 = R13_13[(v == vv) & (s13 == 0)]
        m1 = R13_13[(v == vv) & (s13 == 1)]
        if not (m0.max() < m1.min() or m1.max() < m0.min()):
            non_mono += 1
            print(f"    v={vv}: s13=0 in [{m0.min()},{m0.max()}], s13=1 in [{m1.min()},{m1.max()}]")
    print(f"  v's where s13=0 and s13=1 intervals interleave (from h-split): {non_mono}")

    # Check exact MC of s13 from minimal 0-conflict (v, R13[low..21])!
    for low_bit in (7, 6, 5):
        rbits = [((R13_13 >> b) & 1) for b in range(low_bit, 9)]
        cv = care_bitvecs(vbits + rbits, s13)
        if cv is not None:
            print(f"  Searching MC of s13(v[0..5], R13[{13+low_bit}..21]) (M={cv[0]})...", flush=True)
            res = search_mc(f"s13_{low_bit}", vbits + rbits, s13, max_hidden=2, trials1=1000, trials2=200)
            print(f"    result: {res['cost'] if res else '>2h'} (h={res['hidden'] if res else '-'}, rk={res['rk'] if res else '-'})", flush=True)
            break

    print("\n=== 2. Check direct w25, w24, w23, w22 from (v, U_hi) at HEAD entry! ===", flush=True)
    # U[14..20] = Xs[0..6] (7 bits: Xs is signed [-64, +63]!)
    # U[15..20] = Xhi[0..5] (6 bits: Xhi is signed [-32, +31]!)
    ubits_15 = [((Xhi >> b) & 1) for b in range(6)]  # U[15..20]
    ubits_16 = [((Xhi >> b) & 1) for b in range(1, 6)]  # U[16..20]
    ubits_17 = [((Xhi >> b) & 1) for b in range(2, 6)]  # U[17..20]
    ubits_18 = [((Xhi >> b) & 1) for b in range(3, 6)]  # U[18..20]
    for name, y in [("w25", w25), ("w24", w24), ("w23", w23), ("w22", w22)]:
        print(f"  Target {name}:")
        for u_name, ucols in [("U[18..20]", ubits_18), ("U[17..20]", ubits_17), ("U[16..20]", ubits_16), ("U[15..20]", ubits_15)]:
            cv = care_bitvecs(vbits + ucols, y)
            if cv is not None:
                # Try dropping low v bits too!
                best_vlo = 0
                for vlo in range(1, 6):
                    if care_bitvecs(vbits[vlo:] + ucols, y) is not None:
                        best_vlo = vlo
                    else:
                        break
                ins = vbits[best_vlo:] + ucols
                res = search_mc(f"{name}_{u_name}", ins, y, max_hidden=2, trials1=1000, trials2=250)
                print(f"    (v[{best_vlo}..5], {u_name}) ({len(ins)}b, M={care_bitvecs(ins,y)[0]}): "
                      f"mc={res['cost'] if res else '>2h'} (h={res['hidden'] if res else '-'}, rk={res['rk'] if res else '-'})", flush=True)
                break

    print("\n=== 3. Check ALL linear centers h_lin = c0 - (v >> 2) for NON-WRAPPING R16! ===", flush=True)
    for c0 in range(28, 33):
        hl = c0 - (v >> 2)
        R16_l = 8192 + Xs - 2 * hl * d  # units of 2^14
        # Can 2 rows t=15 (+-2d) and t=14 (+-d) reach (2h+1)*d?
        # Need (2h+1) - 2*hl in {-3, -1, +1, +3} <=> h - hl in {-2, -1, 0, +1}!
        dh = h - hl
        ok_2row = bool(np.all((dh >= -2) & (dh <= 1)))
        # Does R16_l fit in 24 bits signed [-512, +511] (units of 2^14)?!
        r16_min, r16_max = int(R16_l.min()), int(R16_l.max())
        nowrap_24 = (r16_min >= -512 and r16_max <= 511)
        # Also check R16_l >> 1 (units of 2^15) in [-256, +255]
        s15_l = (R16_l < 0).astype(np.int64)
        R15_l = R16_l - (1 - 2 * s15_l) * 2 * d
        r15_min, r15_max = int(R15_l.min()), int(R15_l.max())
        # Check f15 = s15_l vs z = (R16_l >> 9) & 1!
        z16 = (R16_l >> 9) & 1
        wrap_cnt = int(np.sum(z16 != s15_l))
        print(f"  c0={c0}: dh in [{dh.min()},{dh.max()}] 2row={ok_2row} | R16 in [{r16_min},{r16_max}] nowrap24={nowrap_24} (z!=s15: {wrap_cnt}) | R15 in [{r15_min},{r15_max}]")
        if ok_2row:
            s14_l = (R15_l < 0).astype(np.int64)
            z15 = (R15_l >> 9) & 1
            print(f"    z15 != s14: {int(np.sum(z15 != s14_l))}, s15==z16? {wrap_cnt==0}")
            # Check exact costs of the Boolean functions for this c0!
            for fname, ins, y in [
                ("f15(v2..5,z16)", vbits[2:] + [z16], s15_l),
                ("unfr_s15(v1..5,s14)", vbits[1:] + [s14_l], s15_l),
                ("s14(v0..5,s13)", vbits + [s13], s14_l),
                ("rot14(v1..5,R15[8])", vbits[1:] + [(R15_l >> 8) & 1], s14_l ^ s15_l),
                ("rot15(v1..5,R16[8])", vbits[1:] + [(R16_l >> 8) & 1], s15_l),
            ]:
                r = search_mc(fname, ins, y, max_hidden=2, trials1=1000, trials2=200)
                print(f"      {fname:22s}: {r['cost'] if r else '>2h'} (h={r['hidden'] if r else '-'}, rk={r['rk'] if r else '-'})", flush=True)

    print("\n=== 4. Check Design B (h_2bit = 28 - 4*v4 - 8*v5) R17_B ranges & exact Boolean costs ===", flush=True)
    for b_name, hb in [
        ("28-4v4-8v5", 28 - 4 * vbits[4] - 8 * vbits[5]),
        ("29-4v4-8v5", 29 - 4 * vbits[4] - 8 * vbits[5]),
        ("30-4v4-8v5", 30 - 4 * vbits[4] - 8 * vbits[5]),
    ]:
        dh = h - hb
        ok_3row = bool(np.all((dh >= -4) & (dh <= 3)))
        R17_b = 8192 + Xs - 2 * hb * d
        s16_b = (R17_b < 0).astype(np.int64)
        R16_b = R17_b - (1 - 2 * s16_b) * 4 * d
        s15_b = (R16_b < 0).astype(np.int64)
        R15_b = R16_b - (1 - 2 * s15_b) * 2 * d
        s14_b = (R15_b < 0).astype(np.int64)
        print(f"  {b_name}: dh in [{dh.min()},{dh.max()}] 3row={ok_3row} | R17 in [{R17_b.min()},{R17_b.max()}] | R16 in [{R16_b.min()},{R16_b.max()}] | R15 in [{R15_b.min()},{R15_b.max()}]")
        if ok_3row:
            for fname, ins, y in [
                ("f16(v2..5,z17)", vbits[2:] + [(R17_b >> 9) & 1], s16_b),
                ("f15(v2..5,z16)", vbits[2:] + [(R16_b >> 9) & 1], s16_b ^ s15_b),
                ("unfr15(v1..5,s14)", vbits[1:] + [s14_b], s15_b),
                ("s14(v0..5,s13)", vbits + [s13], s14_b),
                ("rot14(v1..5,R15[8])", vbits[1:] + [(R15_b >> 8) & 1], s14_b ^ s15_b),
                ("rot15(v1..5,R16[8])", vbits[1:] + [(R16_b >> 8) & 1], s15_b ^ s16_b),
                ("rot16(v1..5,R17[8])", vbits[1:] + [(R17_b >> 8) & 1], s16_b),
            ]:
                r = search_mc(fname, ins, y, max_hidden=2, trials1=1000, trials2=200)
                print(f"      {fname:22s}: {r['cost'] if r else '>2h'} (h={r['hidden'] if r else '-'}, rk={r['rk'] if r else '-'})", flush=True)

    print("\n=== 5. Check body_select0.json taps ===", flush=True)
    cfg = json.loads((ROOT / "body_select0.json").read_text())
    by_tag = {}
    for tag, idx in cfg["cnot"]:
        by_tag.setdefault(tag, []).append(idx)
    for k_t, vs in sorted(by_tag.items()):
        print(f"  {k_t:10s}: {sorted(vs)}")

if __name__ == "__main__":
    main()
