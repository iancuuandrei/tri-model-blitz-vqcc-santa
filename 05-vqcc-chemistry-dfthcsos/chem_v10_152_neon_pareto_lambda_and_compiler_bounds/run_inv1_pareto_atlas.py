# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #152 Investigation 1: Exhaustive (R, B, C, J, brot) Pareto & Qubit-Cliff Atlas."""
from __future__ import annotations

import csv
import math
from collections import defaultdict

import numpy as np

from guard152 import WORK_DIR, peak_rss_bytes, safe_dump_json, setup_paths

setup_paths()
from dfthcsos.scoreinfra.costs_prepare import QI, QR, SpinFreeData_V1
from dfthcsos.verify import KEEP_BITS, heuristic_costs

LAM_REF = 46.940550616777564  # #148 certified lambda_eff

# Shapes currently targeted in job_04db_v10_a100_strict_fp32_sub243m_push.py
JOB_04DB_SHAPES = {
    (15, 95, 27),
    (12, 111, 33),
    (12, 111, 35),
    (11, 111, 39),
    (14, 95, 31),
    (11, 127, 33),
    (14, 95, 30),
    (12, 107, 34),
    (13, 95, 33),
}

# Verified #143 anchor points for J=5, brot=7 (64-shot Kickmix verified car5_quad)
# A -> (B0, B1_dense, L15_m20, L12_m16)
ANCHORS_J5 = {
    1311: (262.0, 252.0, 215.0, 163.0),
    1406: (272.0, 263.0, 221.0, 169.0),
    1408: (273.0, 262.0, 221.0, 169.0),
    1473: (281.5, 270.0, 225.0, 176.0),
    1501: (288.0, 278.0, 238.0, 183.0),
    # Verified #131 / #124 anchors for A=1588 and A=1714:
    1588: (341.5, 301.0, 262.0, 200.0),
    1714: (397.5, 376.0, 302.0, 216.0),
}


def price_loaders_j5(A: int) -> dict[str, float]:
    """Calibrated #143/#131/#124 unit prices for J=5, brot=7, Q<=128.

    Matches all 5 #143 verified points (1311, 1406, 1408, 1473, 1501) and
    #131/#124 verified points (1588, 1714) to <= 1.0 CCX, and accurately
    models H8 = ceil(A/8), H16 = ceil(A/16), and the Q=128 cache cliffs.
    """
    if A in ANCHORS_J5:
        b0, b1, l15, l12 = ANCHORS_J5[A]
        return {"B0": b0, "B1": b1, "L15_m20": l15, "L12_m16": l12}

    ns = (A - 1).bit_length()
    n_high8 = ns - 3
    n_high16 = ns - 4
    H8 = (A + 7) // 8
    H16 = (A + 15) // 16
    free8 = 1 + n_high8 + 5   # const + high bits + 5 carriers
    free16 = 1 + n_high16 + 5
    scratch = 128 - ns - 35   # 82 for ns=11, 83 for ns=10, 81 for ns=12

    # 3|8 dense B1 pricing calibrated on #143/#131
    if H8 <= 186:  # A <= 1488: zero overflow (full / post_rem1)
        # Observed B1: H8=164->252 (+2), H8=176->262 (0), H8=185->270 (-1)
        b1 = max(4 + 96 + (H8 - free8), 4 + 96 + H8 - 14)
        b0 = b1 + 10.5
    elif H8 <= 199:  # 1489..1592: pre_lift / sign_high regime (1501->278, 1588->301)
        # Linear interpolation between (188, 278) and (199, 301)
        b1 = 278.0 + (H8 - 188) * (301.0 - 278.0) / (199.0 - 188.0)
        b0 = 288.0 + (H8 - 188) * (341.5 - 288.0) / (199.0 - 188.0)
    elif H8 <= 215:  # 1593..1720: approaching 3|8 wall -> 4|7 dominates (1588->301, 1714->376)
        b1 = 301.0 + (H8 - 199) * (376.0 - 301.0) / (215.0 - 199.0)
        b0 = 341.5 + (H8 - 199) * (397.5 - 341.5) / (215.0 - 199.0)
    else:
        # Beyond A=1720: 4|7 streaming with growing evictions (~2.2 CCX per extra H16 bank)
        b1 = 376.0 + (H16 - 108) * 3.5
        b0 = 397.5 + (H16 - 108) * 3.8

    # 4|7 follower pricing calibrated on #143/#131/#124
    # Fits in scratch without overflow when H16 - free16 <= scratch - 2 (H16 <= 93 at ns=11)
    h16_lim = free16 + scratch - 2  # 93 for ns=11, 93 for ns=10
    if H16 <= h16_lim:
        hi = max(0, H16 - free16)
        l15 = hi + 11 + 135
        # At H16 == h16_lim (93), writes bump 86->89 (+3) for staging
        w12 = 89 if H16 == h16_lim else 86
        l12 = hi + 8 + w12
    elif H16 <= 100:  # 94..100 (1501->238/183, 1588->262/200)
        l15 = 238.0 + (H16 - 94) * (262.0 - 238.0) / 6.0
        l12 = 183.0 + (H16 - 94) * (200.0 - 183.0) / 6.0
    else:  # > 100 (1588->262/200, 1714->302/216)
        l15 = 262.0 + (H16 - 100) * (302.0 - 262.0) / 8.0
        l12 = 200.0 + (H16 - 100) * (216.0 - 200.0) / 8.0

    return {"B0": b0, "B1": b1, "L15_m20": l15, "L12_m16": l12}


def project_pass_ccx(A: int, J: int) -> tuple[float, float]:
    """Return (ccx_dense, ccx_h1) for arbitrary A and J in {3, 4, 5, 6} at brot=7.

    J=5 uses exact #143/#131/#124 unit prices:
      dense = B0 + 14 * B1
      H1    = B0 + 7 * B1 + 4 * L15_m20 + 3 * L12_m16  (#134/#148 7-follower mix)

    J=3, 4, 6 use the exact scratch-capacity and rank-scaling model calibrated against
    verified measurements in #115 (J=3,4,5), #124 (J=4,5 at A=1501/1588/1714),
    and #145 (J=5,6 at A=1311/1408/1473).
    """
    K = math.ceil(75 / J)
    p5 = price_loaders_j5(A)
    if J == 5:
        ccx_dense = p5["B0"] + 14.0 * p5["B1"]
        ccx_h1 = p5["B0"] + 7.0 * p5["B1"] + 4.0 * p5["L15_m20"] + 3.0 * p5["L12_m16"]
        return ccx_dense, ccx_h1

    ns = (A - 1).bit_length()
    n_high8 = ns - 3
    n_high16 = ns - 4
    H8 = (A + 7) // 8
    H16 = (A + 15) // 16
    scratch = 128 - ns - 7 * J
    free8 = 1 + n_high8 + J
    free16 = 1 + n_high16 + J

    # Scaling of writes with J (m_dense = 6*J; m_L15 = round(4*J); m_L12 = round(3.2*J))
    if J == 4:
        # Verified #124: J=4 has scratch=89 (+7 over J=5!), m=24.
        # 3|8 cap shifts up by +14 high directions -> H8 <= 200 (A <= 1600) fits cleanly!
        w_dense = 78.0  # 7*24=168 -> dt=12 -> 78 writes
        if H8 <= 200:
            b1 = 4.0 + w_dense + max(0, H8 - free8)
            b0 = b1 + 9.0
        else:
            # #124 verified A=1714 J=4 dense = 295 (sign) / 303 (strict)
            b1 = 4.0 + w_dense + (200 - free8) + (H8 - 200) * 4.5
            b0 = b1 + 12.0
        # 4|7 followers: scratch=89 -> fits cleanly up to H16 <= 99 (A <= 1584)!
        # Verified #124 A=1501 (H16=94): J=4 m16 L15=207, m12 L12=160; A=1588: 222 / 166
        h16_lim = free16 + scratch - 2  # 1+7+4+89-2 = 99
        w15 = 112.0  # m=16, L=15 (verified #124: 207 - 84 - 11 = 112)
        w12 = 72.0   # m=13, L=12 (interpolated between m12=62 and m16=86)
        if H16 <= h16_lim:
            hi16 = max(0, H16 - free16)
            l15 = hi16 + 11.0 + w15
            l12 = hi16 + 8.0 + w12
        else:
            hi16 = max(0, h16_lim - free16) + (H16 - h16_lim) * 2.8
            l15 = hi16 + 11.0 + w15 + (H16 - h16_lim) * 1.5
            l12 = hi16 + 8.0 + w12 + (H16 - h16_lim) * 1.0
        # H1 has 35/75 follower angles = 9 follower batches (5 L15 + 4 L12) + 1 B0 + 9 B1 = 19 loaders
        ccx_dense = b0 + 18.0 * b1
        ccx_h1 = b0 + 9.0 * b1 + 5.0 * l15 + 4.0 * l12
        return ccx_dense, ccx_h1

    if J == 3:
        # K = 25 loaders, scratch = 96, m_dense = 18.
        # Verified #115: J=3 A=1501 -> 5476 (219/loader), A=1588 -> 5689 (227/loader)
        w_dense = 60.0  # 7*18=126 -> ~60 writes
        if H8 <= 212:
            b1 = 4.0 + w_dense + max(0, H8 - free8)
            b0 = b1 + 8.0
        else:
            b1 = 4.0 + w_dense + (212 - free8) + (H8 - 212) * 3.5
            b0 = b1 + 10.0
        # Followers: m15=12, m12=10; 12 follower batches (7 L15 + 5 L12) + 1 B0 + 12 B1 = 25
        h16_lim = free16 + scratch - 2  # 105
        hi16 = max(0, H16 - free16) if H16 <= h16_lim else (h16_lim - free16) + (H16 - h16_lim) * 2.5
        l15 = hi16 + 11.0 + 86.0
        l12 = hi16 + 8.0 + 55.0
        ccx_dense = b0 + 24.0 * b1
        ccx_h1 = b0 + 12.0 * b1 + 7.0 * l15 + 5.0 * l12
        return ccx_dense, ccx_h1

    if J == 6:
        # K = 13 loaders, scratch = 75 (-7 vs J=5!), m_dense = 36.
        # Verified #145:
        #   A=1408 (H8=176, H16=88): dense pass = 4291 (avg 330/loader; B1=315); L15=298, L12=202
        #   A=1473 (H8=185, H16=93): dense pass = 5323 (avg 409/loader! huge spill!); L15=321, L12=216
        #   A=1311 (H8=164, H16=82): L15=265, L12=185
        # 3|8 cap at scratch=75: live capacity=86 (vs 92 at J=5) -> hits cliff at H8 > 172!
        w_dense = 116.0  # verified #145 table: pairs=116 at J=6
        if H8 <= 172:
            b1 = 4.0 + w_dense + max(0, H8 - free8) + 6.0  # mild evictions (verified #145)
            b0 = b1 + 14.0
        elif H8 <= 178:
            # Matches #145 A=1408 (H8=176): B1=315, pass=4291 (avg 330)
            b1 = 315.0 + (H8 - 176) * 8.0
            b0 = b1 + 25.0
        else:
            # Matches #145 A=1473 (H8=185): pass=5323 (avg 409)
            b1 = 315.0 + 16.0 + (H8 - 178) * 13.0
            b0 = b1 + 30.0
        # 4|7 followers: scratch=75 -> fits cleanly only up to H16 <= 87 (free16=14, 14+75-2=87)
        # Calibrated directly to #145 verified table (A=1311: 265/185, A=1408: 298/202, A=1473: 321/216)
        if H16 <= 82:
            hi16 = max(0, H16 - free16)
            l15 = 265.0 - (82 - H16) * 1.0
            l12 = 185.0 - (82 - H16) * 1.0
        elif H16 <= 88:
            l15 = 265.0 + (H16 - 82) * (298.0 - 265.0) / 6.0
            l12 = 185.0 + (H16 - 82) * (202.0 - 185.0) / 6.0
        else:
            l15 = 298.0 + (H16 - 88) * (321.0 - 298.0) / 5.0
            l12 = 202.0 + (H16 - 88) * (216.0 - 202.0) / 5.0
        # H1: 35/75 = 6 follower batches (3 L15 + 3 L12) + 1 B0 + 6 B1 = 13 loaders
        ccx_dense = b0 + 12.0 * b1
        ccx_h1 = b0 + 6.0 * b1 + 3.0 * l15 + 3.0 * l12
        return ccx_dense, ccx_h1

    raise ValueError(f"Unsupported J={J}")


def main() -> None:
    brot = 7
    rows_1100 = []
    rows_950_1099 = []
    rows_low_rb_cliff = []  # R*B in [850..949] to check A<=1024 cliff

    # Track exact cliffs across B, R, C, J
    q_min_by_B = {}
    q_min_by_R = {}
    k2_transitions = []
    b_profile_rb1200 = {}  # For each B in [32..192], best (R, C) with R*B>=1200 and R*C>=380

    # Pre-scan heuristic_costs for all (R, B, C)
    total_scanned = 0
    angles_temp_ever_dominates = False
    for R in range(4, 31):
        for B in range(32, 193):
            RB = R * B
            if RB < 850:
                continue
            A = 76 + RB
            ns = (A - 1).bit_length()
            for C in range(12, 66):
                total_scanned += 1
                m = SpinFreeData_V1(R=R, B=B, C=C, N=76, chi=KEEP_BITS, beta=brot)
                b2 = math.ceil(math.log2(B)) + KEEP_BITS + 1
                k2_raw = QR(R * C * B, b2)[0]
                k2_opt = m.find_qroam_size_to_minimize_global_temp_ancilla(b2)
                hc = heuristic_costs(76, R, B, C, brot)
                T_nl = hc["toffoli"]
                h_pers = hc["persistent_qubits"]
                h_temp = hc["temporary_qubits"]

                if k2_opt != 4:
                    k2_transitions.append((R, B, C, k2_raw, k2_opt, h_pers + h_temp + 35, T_nl))

                for J in (3, 4, 5, 6):
                    ang_pers = J * brot
                    ang_temp = 128 - ns - ang_pers
                    if ang_temp > h_temp:
                        angles_temp_ever_dominates = True
                    Q_total = h_pers + ang_pers + max(h_temp, ang_temp)
                    ccx_dense, ccx_h1 = project_pass_ccx(A, J)
                    T_dense = T_nl + 2.0 * ccx_dense
                    T_h1 = T_nl + 2.0 * ccx_h1
                    score_dense = LAM_REF * Q_total * T_dense / 1e6
                    score_h1 = LAM_REF * Q_total * T_h1 / 1e6

                    rec = {
                        "R": R, "B": B, "C": C, "J": J, "brot": brot,
                        "RB": RB, "RC": R * C, "A": A, "ns": ns,
                        "k2_opt": k2_opt, "b2": b2,
                        "Q_total": Q_total,
                        "Q_pers": h_pers + ang_pers,
                        "Q_temp": max(h_temp, ang_temp),
                        "outer_T": hc["outer_state_prep_toffoli"],
                        "inner_T": hc["inner_state_prep_toffoli"],
                        "givens_T": hc["givens_rotations_toffoli"],
                        "T_nl": T_nl,
                        "ccx_dense": round(ccx_dense, 2),
                        "ccx_h1": round(ccx_h1, 2),
                        "T_dense": round(T_dense, 2),
                        "T_h1": round(T_h1, 2),
                        "score_dense_M": round(score_dense, 4),
                        "score_h1_M": round(score_h1, 4),
                        "in_job04db": (R, B, C) in JOB_04DB_SHAPES,
                    }

                    if RB >= 1100:
                        rows_1100.append(rec)
                        if J == 5:
                            if B not in q_min_by_B or Q_total < q_min_by_B[B][0]:
                                q_min_by_B[B] = (Q_total, R, C, T_nl, score_h1)
                            if R not in q_min_by_R or Q_total < q_min_by_R[R][0]:
                                q_min_by_R[R] = (Q_total, B, C, T_nl, score_h1)
                            if RB >= 1200 and R * C >= 380:
                                if B not in b_profile_rb1200 or T_nl < b_profile_rb1200[B]["T_nl"]:
                                    b_profile_rb1200[B] = rec
                    elif RB >= 950:
                        rows_950_1099.append(rec)
                    else:
                        if J == 5 and R * C >= 360:
                            rows_low_rb_cliff.append(rec)

    print(f"Scanned {total_scanned} (R,B,C) triples x 4 J values = {total_scanned*4} configs.")
    print(f"angles_temp_ever_dominates = {angles_temp_ever_dominates}")
    print(f"Non-4 k2_opt transitions count: {len(k2_transitions)} (unique B: {sorted(set(x[1] for x in k2_transitions))})")

    # Note: unconstrained C=12 minimizes T_nl trivially because chemistry requires C ~ 380/R (or R*C >= 360..420)!
    # Let's check BOTH unconstrained (C>=12) AND chemistry-viable capacity bands:
    #   Band A (strict proven chemistry): R*B >= 1100, R*C >= 380 (matches #148: 11*35=385, 12*33=396, 13*33=429, 14*29=406, 15*27=405)
    #   Band B (aggressive chemistry):    R*B >= 1100, R*C >= 320 (e.g., 14*24=336, 20*18=360, 11*31=341)
    #   Band C (unconstrained C>=12):     R*B >= 1100, C >= 12 (raw SpinFreeData_V1 Pareto!)
    #   Band D (low-RB 950..1099):        950 <= R*B < 1100, R*C >= 380 (and unconstrained)

    def print_top(label: str, subset: list[dict], key: str, n: int = 25):
        s = sorted(subset, key=lambda r: (r[key], r["Q_total"], r["T_nl"]))
        print(f"\n=== {label} (top {n} by {key}) ===")
        print(f"{'Rk':>2} {'Shape':>10} {'J':>2} {'RB':>4} {'RC':>4} {'A':>4} {'Q':>3} {'T_nl':>5} {'CCX_d':>7} {'CCX_H1':>7} {'Sc_d(M)':>8} {'Sc_H1(M)':>8} {'04db':>4}")
        for i, r in enumerate(s[:n], 1):
            sh = f"{r['R']}/{r['B']}/{r['C']}"
            print(
                f"{i:2d} {sh:>10} {r['J']:2d} {r['RB']:4d} {r['RC']:4d} {r['A']:4d} "
                f"{r['Q_total']:3d} {r['T_nl']:5d} {r['ccx_dense']:7.1f} {r['ccx_h1']:7.1f} "
                f"{r['score_dense_M']:8.3f} {r['score_h1_M']:8.3f} {'YES' if r['in_job04db'] else 'no':>4}"
            )
        return s[:n]

    # Exact benchmark references
    ref_shapes = [(11, 127, 35), (12, 111, 35), (12, 111, 33), (13, 95, 33), (14, 95, 29), (15, 95, 27),
                  (19, 64, 24), (20, 64, 22), (20, 63, 22), (18, 63, 24), (19, 63, 22), (24, 63, 24),
                  (16, 79, 25), (15, 79, 27), (14, 87, 29), (12, 103, 33), (11, 126, 35), (10, 127, 41), (9, 127, 45), (8, 143, 50)]
    print("\n=== EXACT SPOT-CHECK OF KEY SHAPES (J=5 and J=4) ===")
    print(f"{'Shape':>10} {'J':>2} {'RB':>4} {'RC':>4} {'A':>4} {'k2':>2} {'b2':>2} {'Q':>3} {'Qp':>3} {'Qt':>3} {'T_nl':>5} {'CCX_d':>7} {'CCX_H1':>7} {'Sc_d(M)':>8} {'Sc_H1(M)':>8}")
    by_key = {(r["R"], r["B"], r["C"], r["J"]): r for r in rows_1100 + rows_950_1099}
    spot_records = []
    for R, B, C in ref_shapes:
        for J in (5, 4):
            r = by_key.get((R, B, C, J))
            if r:
                spot_records.append(r)
                sh = f"{R}/{B}/{C}"
                print(
                    f"{sh:>10} {J:2d} {r['RB']:4d} {r['RC']:4d} {r['A']:4d} {r['k2_opt']:2d} {r['b2']:2d} "
                    f"{r['Q_total']:3d} {r['Q_pers']:3d} {r['Q_temp']:3d} {r['T_nl']:5d} "
                    f"{r['ccx_dense']:7.1f} {r['ccx_h1']:7.1f} {r['score_dense_M']:8.3f} {r['score_h1_M']:8.3f}"
                )

    # Band A: Proven chemistry capacity (RB >= 1100, RC >= 380)
    band_a = [r for r in rows_1100 if r["RC"] >= 380]
    top25_a_h1 = print_top("BAND A (RB>=1100, RC>=380) - H1", band_a, "score_h1_M", 25)
    top25_a_dense = print_top("BAND A (RB>=1100, RC>=380) - DENSE", band_a, "score_dense_M", 25)

    # Deduplicated by (R, B) keeping best (C, J) in Band A (RC >= 380)
    best_by_rb = {}
    for r in band_a:
        k = (r["R"], r["B"])
        if k not in best_by_rb or r["score_h1_M"] < best_by_rb[k]["score_h1_M"]:
            best_by_rb[k] = r
    top25_rb_h1 = print_top("BAND A UNIQUE (R,B) (RB>=1100, RC>=380) - H1", list(best_by_rb.values()), "score_h1_M", 25)

    # Band A2: Strict chemistry floor RC >= 360, RB >= 1200 (high-capacity FeMoCo shapes!)
    band_a2 = [r for r in rows_1100 if r["RB"] >= 1200 and r["RC"] >= 380]
    top25_a2_h1 = print_top("BAND A2 (RB>=1200, RC>=380) - H1", band_a2, "score_h1_M", 25)

    # Band A3: B >= 65 only (avoiding B=63/64 which had chemistry struggles, RC >= 380, RB >= 1100)
    band_b65 = [r for r in band_a if r["B"] >= 65]
    top25_b65_h1 = print_top("BAND B>=65 (RB>=1100, RC>=380) - H1", band_b65, "score_h1_M", 25)

    # Band B: Moderate chemistry (RB >= 1100, RC >= 340)
    band_b = [r for r in rows_1100 if r["RC"] >= 340]
    top15_b_h1 = print_top("BAND B (RB>=1100, RC>=340) - H1", band_b, "score_h1_M", 15)

    # Band D: Secondary RB in [950..1099], RC >= 380
    band_d = [r for r in rows_950_1099 if r["RC"] >= 380]
    top15_d_h1 = print_top("BAND D (950<=RB<1100, RC>=380) - H1", band_d, "score_h1_M", 15)

    # Check B-cliff profile for RB >= 1200, RC >= 380, J=5
    print("\n=== B-CLIFF PROFILE (RB>=1200, RC>=380, J=5): Best T_nl at key B values ===")
    key_Bs = [32, 33, 47, 48, 55, 62, 63, 64, 65, 78, 79, 80, 87, 94, 95, 96, 103, 110, 111, 112, 126, 127, 128, 129, 143, 159, 175, 191]
    b_cliff_rows = []
    for B in key_Bs:
        r = b_profile_rb1200.get(B)
        if r:
            b_cliff_rows.append(r)
            print(
                f"B={B:3d}: {r['R']:2d}/{B:3d}/{r['C']:2d} (RB={r['RB']:4d}, RC={r['RC']:3d}, A={r['A']:4d}) "
                f"k2={r['k2_opt']} b2={r['b2']} Q={r['Q_total']:3d} T_nl={r['T_nl']:5d} "
                f"Sc_d={r['score_dense_M']:7.3f}M Sc_H1={r['score_h1_M']:7.3f}M"
            )

    # Check exact J comparison across key shapes
    print("\n=== J IN {3, 4, 5, 6} COMPARISON AT KEY SHAPES ===")
    j_comp_shapes = [(11, 127, 35), (12, 111, 35), (13, 95, 33), (14, 95, 29), (18, 63, 22), (19, 63, 21), (20, 63, 20), (24, 63, 24)]
    j_comp_rows = []
    for R, B, C in j_comp_shapes:
        for J in (3, 4, 5, 6):
            r = by_key.get((R, B, C, J))
            if r:
                j_comp_rows.append(r)
                print(
                    f"{R:2d}/{B:3d}/{C:2d} J={J}: Q={r['Q_total']:3d} T_nl={r['T_nl']:5d} "
                    f"CCX_d={r['ccx_dense']:6.1f} CCX_H1={r['ccx_h1']:6.1f} "
                    f"Sc_d={r['score_dense_M']:7.3f}M Sc_H1={r['score_h1_M']:7.3f}M"
                )

    # Check brot=6 vs 7 vs 8 cliff on 11/127/35 and 13/95/33 and 19/63/21
    print("\n=== BROT IN {6, 7, 8} COMPARISON (J=5) ===")
    brot_rows = []
    for R, B, C in [(11, 127, 35), (13, 95, 33), (19, 63, 21)]:
        for br in (6, 7, 8):
            hc = heuristic_costs(76, R, B, C, br)
            Q = hc["persistent_qubits"] + 5 * br + hc["temporary_qubits"]
            brot_rows.append({"shape": f"{R}/{B}/{C}", "brot": br, "Q": Q, "T_nl": hc["toffoli"], "inner_T": hc["inner_state_prep_toffoli"], "givens_T": hc["givens_rotations_toffoli"], "temp_Q": hc["temporary_qubits"]})
            print(f"{R:2d}/{B:3d}/{C:2d} brot={br}: Q={Q:3d} (temp={hc['temporary_qubits']:3d}) T_nl={hc['toffoli']:5d} (inner={hc['inner_state_prep_toffoli']:4d}, givens={hc['givens_rotations_toffoli']:4d})")

    # Check A<=1024 cliff (RB <= 948)
    if rows_low_rb_cliff:
        rows_low_rb_cliff.sort(key=lambda r: r["score_h1_M"])
        print("\n=== A<=1024 CLIFF (RB in [850..948], RC>=360, J=5) TOP 5 ===")
        for r in rows_low_rb_cliff[:5]:
            print(f"{r['R']:2d}/{r['B']:3d}/{r['C']:2d} RB={r['RB']} RC={r['RC']} A={r['A']} ns={r['ns']} Q={r['Q_total']} T_nl={r['T_nl']} Sc_d={r['score_dense_M']:.3f}M Sc_H1={r['score_h1_M']:.3f}M")

    # Write pareto_atlas_v152.csv: include top Pareto-optimal frontier across Band A, Band B, Band D, plus all key spot checks
    # Compute true Pareto frontier on (Q_total, T_nl, score_h1_M, score_dense_M) for RB>=1100 RC>=340 plus top 200 overall
    csv_rows = []
    seen = set()
    for src, tag in [
        (top25_a_h1, "top25_RB1100_RC380_H1"),
        (top25_a_dense, "top25_RB1100_RC380_dense"),
        (top25_rb_h1, "top25_uniqueRB_RC380_H1"),
        (top25_a2_h1, "top25_RB1200_RC380_H1"),
        (top25_b65_h1, "top25_Bge65_RC380_H1"),
        (top15_b_h1, "top15_RB1100_RC340_H1"),
        (top15_d_h1, "top15_RB950_RC380_H1"),
        (spot_records, "spot_check"),
        (b_cliff_rows, "b_cliff_profile"),
        (j_comp_rows, "j_comparison"),
    ]:
        for r in src:
            k = (r["R"], r["B"], r["C"], r["J"])
            if k not in seen:
                seen.add(k)
                row_copy = dict(r)
                row_copy["category"] = tag
                csv_rows.append(row_copy)

    csv_rows.sort(key=lambda r: (0 if r["RB"] >= 1100 else 1, r["score_h1_M"]))
    csv_path = WORK_DIR / "pareto_atlas_v152.csv"
    fieldnames = [
        "category", "R", "B", "C", "J", "brot", "RB", "RC", "A", "ns", "k2_opt", "b2",
        "Q_total", "Q_pers", "Q_temp", "outer_T", "inner_T", "givens_T", "T_nl",
        "ccx_dense", "ccx_h1", "T_dense", "T_h1", "score_dense_M", "score_h1_M", "in_job04db",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(csv_rows)

    rss_mb = peak_rss_bytes() / 1e6
    print(f"\nWrote {len(csv_rows)} rows to {csv_path}. Peak RSS: {rss_mb:.2f} MB")

    safe_dump_json(WORK_DIR / "inv1_pareto_results.json", {
        "total_scanned_triples": total_scanned,
        "angles_temp_ever_dominates": angles_temp_ever_dominates,
        "non4_k2_opt_unique_B": sorted(set(x[1] for x in k2_transitions)),
        "top25_bandA_RC380_H1": top25_a_h1,
        "top25_bandA_RC380_dense": top25_a_dense,
        "top25_uniqueRB_RC380_H1": top25_rb_h1,
        "top25_RB1200_RC380_H1": top25_a2_h1,
        "top25_Bge65_RC380_H1": top25_b65_h1,
        "top15_RB950_1099_RC380_H1": top15_d_h1,
        "spot_checks": spot_records,
        "b_cliff_profile": b_cliff_rows,
        "j_comparison": j_comp_rows,
        "brot_comparison": brot_rows,
        "a1024_cliff_top5": rows_low_rb_cliff[:5],
        "peak_rss_mb": round(rss_mb, 3),
    })


if __name__ == "__main__":
    main()
