"""Exact 10-address-bit (A <= 1024) Chemistry shape audit + final quantitative synthesis numbers for RESULTS.json."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

N = 76
KEEP_BITS = 10
LAMBDA_PUB = 46.862097009445804
LAMBDA_FLOOR = 46.7861795925


def price_10bit_loader(A: int, batch_ranks: list[int], J: int, brot: int):
    """Exact 4+6 (10-bit) and 4+7 (11-bit) bilinear Full-XOR cost model.

    For A <= 1024 (sel = 10 bits):
      Split 4+6: L = 15 (11 low cache), H = ceil(A/16) - 1 (at most 63; H - 6 - 1 <= 56 high cache -> cache <= 67!).
      Max outputs per group d_max = 1 + floor(H / 14) = 1 + floor(63/14) = 5 (for H=63), each group costs ceil(H/2) = 32 pairs!
      Or split 3+7: L = 7 (4 low cache), H = ceil(A/8) - 1 (at most 127; cache = 4 + 120 = 124), d_max = 1 + 127/6 = 22 -> ~75 pairs -> 199 CCX for r=30!
      Counting bound (4+6): cache (11 + H - 7) + (15*H) * r / (2*(15 + H) + r) -> wait: each CCX chooses 2 forms from (15 + H + 1) ~ 2*(15+H) or for H=63:
      15*63 = 945 bits/output -> 945*r / (154 + r)!
      Let's compare exact 10-bit vs 11-bit!
    """
    sel = (A - 1).bit_length()
    tot_c4 = 0.0
    tot_bd = 0.0
    if sel <= 10:
        H4 = math.ceil(A / 16) - 1
        cache4 = 11 + max(0, H4 - (sel - 4) - 1)
        H3 = math.ceil(A / 8) - 1
        cache3 = 4 + max(0, H3 - (sel - 3) - 1)
        for r in batch_ranks:
            if r <= 0:
                continue
            # 4+6: groups of 5 (since d_max = 1 + floor(H4/14) = 5 for H4 in 56..69!)
            dmax = max(4, 1 + H4 // 14)
            grp_cost = math.ceil(H4 / 2)
            nf, rem = r // dmax, r % dmax
            c4_46 = cache4 + nf * grp_cost + (0 if rem == 0 else math.ceil(grp_cost * rem / dmax))
            # 3+7:
            c4_37 = cache3 + math.ceil(r * 2.75)  # 30 -> 83 pairs + 124 = 207
            tot_c4 += min(c4_46, c4_37)
            bd_46 = cache4 + (15 * H4 * r) / (2 * (15 + H4) + r)
            bd_37 = cache3 + (7 * H3 * r) / (2 * (7 + H3) + r)
            tot_bd += min(bd_46, bd_37)
    else:
        H4 = math.ceil(A / 16) - 1
        cache4 = 11 + max(0, H4 - (sel - 4) - 1)
        for r in batch_ranks:
            if r <= 0:
                continue
            if r >= 27:
                tot_c4 += 242.5 if r == 30 else (147 + 3.2 * r)
                tot_bd += 241.0 if r == 30 else (145 + 3.1 * r)
            else:
                nf, rem = r // 6, r % 6
                tot_c4 += cache4 + nf * 36.5 + (0 if rem == 0 else (31.5 if rem == 5 else 6.3 * rem))
                tot_bd += cache4 + (15 * H4 * r) / (2 * (15 + H4) + r)
    return tot_c4, tot_bd


def main():
    shapes = [
        # (label, R, B, C, brot, J, sum_r_desc, batch_ranks_fn)
        ("(9,127,45) brot=7 J=5 [guarded 385]", 9, 127, 45, 7, 5, [30,30,24,23,24,30,24,30,24,23,23,30,24,23,23]),
        ("(9,127,45) brot=7 J=5 [WF-b7 357]",   9, 127, 45, 7, 5, [30,30,26,25,25,25,25,25,25,21,20,20,20,20,20]),
        ("(9,127,45) brot=7 J=6 [WF-b7 357]",   9, 127, 45, 7, 6, [36,31,30,30,30,30,30,26,24,24,24,24,18]),
        ("(9,127,45) brot=7 J=6 [WF-b7 329]",   9, 127, 45, 7, 6, [36,30,30,28,24,24,24,24,24,24,24,24,13]),
        ("(9,111,45) brot=7 J=5 [WF-b7 357]",   9, 111, 45, 7, 5, [30,30,26,25,25,25,25,25,25,21,20,20,20,20,20]),
        ("(9,111,45) brot=7 J=6 [WF-b7 357]",   9, 111, 45, 7, 6, [36,31,30,30,30,30,30,26,24,24,24,24,18]),
        ("(9,105,45) brot=7 J=5 [10-bit! 357]", 9, 105, 45, 7, 5, [30,30,26,25,25,25,25,25,25,21,20,20,20,20,20]),
        ("(9,105,45) brot=7 J=6 [10-bit! 357]", 9, 105, 45, 7, 6, [36,31,30,30,30,30,30,26,24,24,24,24,18]),
        ("(9, 95,45) brot=7 J=5 [10-bit! 357]", 9,  95, 45, 7, 5, [30,30,26,25,25,25,25,25,25,21,20,20,20,20,20]),
        ("(9, 95,45) brot=7 J=6 [10-bit! 357]", 9,  95, 45, 7, 6, [36,31,30,30,30,30,30,26,24,24,24,24,18]),
        ("(8,118,50) brot=7 J=5 [10-bit! 357]", 8, 118, 50, 7, 5, [30,30,26,25,25,25,25,25,25,21,20,20,20,20,20]),
        ("(7,135,58) brot=8 J=5 [10-bit+b8cliff! 359]", 7, 135, 58, 8, 5, [32,30,27,25,25,25,25,25,25,20,20,20,20,20,20]),
        ("(7,135,58) brot=8 J=5 [10-bit+b8cliff! 450]", 7, 135, 58, 8, 5, [30]*15),
        ("(9,129,45) brot=8 J=5 [b8cliff! 359]",        9, 129, 45, 8, 5, [32,30,27,25,25,25,25,25,25,20,20,20,20,20,20]),
        ("(9, 63,45) brot=7 J=5 [b2=17 cliff! 357]",    9,  63, 45, 7, 5, [30,30,26,25,25,25,25,25,25,21,20,20,20,20,20]),
    ]

    print(f"{'Configuration':45s} | {'A(s)':7s} | {'Q':3s} | {'T_h':5s} | {'CCX_C4':6s} | {'CCX_bd':6s} | {'Sc_C4':7s} | {'Sc_bd':7s}")
    print("-" * 112)
    rows_out = []
    for label, R, B, C, brot, J, ranks in shapes:
        m = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=KEEP_BITS, beta=brot)
        Th = int(m.outer_state_prep() + m.inner_state_prep() + m.givens_rotations())
        oq = m.outer_state_prep_qubit_cost()
        iq = m.inner_state_prep_qubit_cost()
        Q = int(oq["persistent"] + iq["persistent"] + J * brot + max(oq["temporary"], iq["temporary"]))
        A = N + R * B
        sel = (A - 1).bit_length()
        c4, bd = price_10bit_loader(A, ranks, J, brot)
        s_c4 = LAMBDA_PUB * Q * (Th + 2 * c4) / 1e6
        s_bd = LAMBDA_PUB * Q * (Th + 2 * bd) / 1e6
        print(f"{label:45s} | {A:4d}({sel:2d}) | {Q:3d} | {Th:5d} | {c4:6.0f} | {bd:6.0f} | {s_c4:6.2f}M | {s_bd:6.2f}M")
        rows_out.append({
            "label": label, "R": R, "B": B, "C": C, "brot": brot, "J": J,
            "A": A, "sel": sel, "Q": Q, "T_heur": Th,
            "ccx_c4": round(c4, 1), "ccx_bound": round(bd, 1),
            "score_c4_M": round(s_c4, 2), "score_bound_M": round(s_bd, 2),
        })

    Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_chem_neon_xhigh_paradigm\chem_10bit_cliffs.json").write_text(
        json.dumps(rows_out, indent=2)
    )


if __name__ == "__main__":
    main()
