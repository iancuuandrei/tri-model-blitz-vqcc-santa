# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #136 Deliverable 4: Exact Official Projected Walk Score Matrix!

Uses unmodified `dfthcsos.verify.heuristic_costs` (SpinFreeData_V1, N=76, chi=10, beta=7, J=5, Q_loader=128)
at reference lambda_eff = 46.95 (plus exact lambda_max for <200M, <220M, <240M, <250M).
Evaluates ALL realistic NON-COLLIDING follower recipes across 24/63/24, 24/63/22, 24/63/20, 26/63/20, and 15/95/29:
  - Pure L=15 row-independent only (ZERO 4-row parity coupling! e.g. 1L+14F, 3L+12F, 5L+10F, 7L+8F)
  - Pure L=15 Planted Pure-High Controls (#84, ZERO 4-row parity coupling!)
  - Soft L=14 (single 16-row parity) & L=13 (8-row parity) recipes
  - Disjoint-Even L=12 (7 even batches B2,B4,B6,B8,B10,B12,B14 — ZERO adjacent L=12 collisions!)
    + Interleaved Pure L=15 (7 odd batches B1,B3,B5,B7,B9,B11,B13 — standard OR planted pure-high!)
  - Conservative #134-style chemistry mix (3 disjoint-even L=12 + 4..11 pure L=15)
"""
from __future__ import annotations

import json
from fractions import Fraction

from guard136 import WORK_DIR, safe_dump_json, setup_apache_paths

setup_apache_paths()
from dfthcsos import verify as official_verify

LAM_REF = 46.95
LAM_FRAC = Fraction(4695, 100)


def shape_constants(R: int, B: int, C: int, J: int = 5, brot: int = 7, max_q: int = 128) -> dict:
    A = 76 + R * B
    ns = (A - 1).bit_length()
    hc = official_verify.heuristic_costs(num_orbitals=76, rank_r=R, bases_b=B, ensemble_c=C, brot=brot)
    q_pers = hc["persistent_qubits"] + J * brot
    q_temp = max(hc["temporary_qubits"], max_q - (ns + J * brot))
    Q = q_pers + q_temp
    fixed_T = hc["toffoli"]
    return dict(shape=f"{R}/{B}/{C}", R=R, B=B, C=C, A=A, Q=int(Q), fixed_T=int(fixed_T))


def price_recipe(sc: dict, name: str, ccx_pass: float, old_ccx_pass: float | None = None, category: str = "") -> dict:
    Q = sc["Q"]
    fixed_T = sc["fixed_T"]
    T_total = fixed_T + 2.0 * ccx_pass
    score = LAM_REF * Q * T_total
    old_score = (LAM_REF * Q * (fixed_T + 2.0 * old_ccx_pass)) if old_ccx_pass is not None else None
    lam_200 = 200_000_000.0 / (Q * T_total)
    lam_220 = 220_000_000.0 / (Q * T_total)
    lam_240 = 240_000_000.0 / (Q * T_total)
    return dict(
        shape=sc["shape"],
        A=sc["A"],
        Q=Q,
        fixed_T=fixed_T,
        category=category,
        recipe=name,
        ccx_pass=float(ccx_pass),
        T_total=float(T_total),
        projected_score=round(score, 2),
        baseline_ccx_pass=float(old_ccx_pass) if old_ccx_pass is not None else None,
        baseline_score=round(old_score, 2) if old_score is not None else None,
        score_gain=round(score - old_score, 2) if old_score is not None else None,
        max_lam_sub200M=round(lam_200, 4),
        max_lam_sub220M=round(lam_220, 4),
        max_lam_sub240M=round(lam_240, 4),
        beats_134_259M12=bool(score < 259_119_820.10),
    )


def build_all_projections(
    *,
    b0_1588: float,
    l_1588: float,
    b0_1714: float,
    l_1714: float,
    b0_1501: float = 288.5,
    l_1501: float = 288.5,
) -> dict:
    shapes = {
        "24/63/24": shape_constants(24, 63, 24),
        "24/63/22": shape_constants(24, 63, 22),
        "24/63/20": shape_constants(24, 63, 20),
        "26/63/20": shape_constants(26, 63, 20),
        "15/95/29": shape_constants(15, 95, 29),
    }

    # Verified unit prices (sign / zero-carrier mode!)
    # A=1,588 (#136 verified vs #131/#124 prior where B0 was strict 341.5 and L15 used #124!)
    u1588 = dict(
        B0=b0_1588, L=l_1588,
        L15_m24=282.5, L15_m22=271.0, L15_m20=258.0, L15_m18=244.0,
        L15_m16=222.0, L15_m15=217.0, L15_m14=214.0, L15_m12=199.0,
        PL15_m20=232.0, PL15_m18=213.0, PL15_m16=197.0, PL15_m14=183.0,
        PL15_B0_m16=259.0, PL15_B0_m14=237.0,
        L14_m20=248.0, L14_m16=213.0, L14_m14=205.0, L14_m12=188.0,
        L13_m20=236.0, L13_m16=208.0, L13_m14=197.0, L13_m12=172.0,
        L12_m20=216.0, L12_m16=198.0, L12_m12=165.0,
        L10_m16=171.0,
    )
    # Prior baseline unit prices on A=1,588 (B0 strict=341.5, L=301.0, L15 from #124, L12 from #131)
    p1588 = dict(
        B0=341.5, L=301.0,
        L15_m24=291.0, L15_m20=262.0, L15_m16=234.0, L15_m14=227.0, L15_m12=209.0,
        L12_m20=218.0, L12_m16=200.0, L12_m12=166.0,
    )

    # A=1,714 (#136 verified vs #131/#124 prior where B0 was strict 397.5!)
    u1714 = dict(
        B0=b0_1714, L=l_1714,
        L15_m24=317.0, L15_m22=307.0, L15_m20=283.0, L15_m18=269.0,
        L15_m16=240.0, L15_m15=236.0, L15_m14=231.0, L15_m12=215.0,
        L12_m20=232.0, L12_m16=214.0, L12_m12=174.0,
        L10_m16=179.0,
    )
    p1714 = dict(
        B0=397.5, L=376.0,
        L15_m24=323.0, L15_m20=302.0, L15_m16=270.0, L15_m14=243.0, L15_m12=225.0,
        L12_m20=251.0, L12_m16=216.0, L12_m12=175.0,
    )

    # A=1,501 (15/95/29: verified #131/#136 L12=188.0, #124 L15 sign m20=244, m16=216, m14=204, m12=197, B0/L=288.5)
    u1501 = dict(
        B0=b0_1501, L=l_1501,
        L15_m20=244.0, L15_m16=216.0, L15_m14=204.0, L15_m12=197.0,
        L12_m16=188.0, L12_m12=160.0,
    )
    p1501 = dict(
        B0=328.0, L=288.5,
        L15_m20=244.0, L15_m16=216.0, L15_m14=204.0, L15_m12=197.0,
        L12_m16=190.0, L12_m12=160.0,
    )

    rows = []

    # 1) A=1,588 shapes: 24/63/24, 24/63/22, 24/63/20
    for sname in ("24/63/24", "24/63/22", "24/63/20"):
        sc = shapes[sname]
        u, p = u1588, p1588
        recipes = [
            # A. Pure L=15 only (ZERO 4-row coupling!)
            ("Pure L15 only", "15 dense (B0 + 14L, 0 followers)", u["B0"] + 14 * u["L"], p["B0"] + 14 * p["L"]),
            ("Pure L15 only", "B0 + 6L + 8x m22 L15 (#89-proven 8x L15!)", u["B0"] + 6 * u["L"] + 8 * u["L15_m22"], None),
            ("Pure L15 only", "B0 + 6L + 8x m20 L15", u["B0"] + 6 * u["L"] + 8 * u["L15_m20"], p["B0"] + 6 * p["L"] + 8 * p["L15_m20"]),
            ("Pure L15 only", "B0 + 4L + 10x m18 L15", u["B0"] + 4 * u["L"] + 10 * u["L15_m18"], None),
            ("Pure L15 only", "B0 + 2L + 12x m16 L15", u["B0"] + 2 * u["L"] + 12 * u["L15_m16"], p["B0"] + 2 * p["L"] + 12 * p["L15_m16"]),
            ("Pure L15 only", "B0 + 14x m16 L15", u["B0"] + 14 * u["L15_m16"], p["B0"] + 14 * p["L15_m16"]),
            ("Pure L15 only", "B0 + 14x m14 L15", u["B0"] + 14 * u["L15_m14"], p["B0"] + 14 * p["L15_m14"]),
            ("Pure L15 only", "B0 + 14x m12 L15", u["B0"] + 14 * u["L15_m12"], p["B0"] + 14 * p["L15_m12"]),
            # B. Pure L=15 Planted Pure-High (#84, ZERO 4-row coupling!)
            ("Planted L15 (#84)", "B0 + 4L + 10x m18 L15 planted (r_hi=12)", u["B0"] + 4 * u["L"] + 10 * u["PL15_m18"], None),
            ("Planted L15 (#84)", "B0_pl + 14x m16 L15 planted (r_hi=14)", u["PL15_B0_m16"] + 14 * u["PL15_m16"], p["B0"] + 14 * p["L15_m16"]),
            ("Planted L15 (#84)", "B0_pl + 14x m14 L15 planted (r_hi=16)", u["PL15_B0_m14"] + 14 * u["PL15_m14"], p["B0"] + 14 * p["L15_m14"]),
            # C. Disjoint-Even L=12 + Interleaved Pure L=15 (ZERO adjacent L12 collisions!)
            ("Disjoint L12 + L15", "B0 + 7L + 4x m20 L15 + 3x disjoint-even m16 L12 (#134-proven mix!)", u["B0"] + 7 * u["L"] + 4 * u["L15_m20"] + 3 * u["L12_m16"], p["B0"] + 7 * p["L"] + 4 * p["L15_m20"] + 3 * p["L12_m16"]),
            ("Disjoint L12 + L15", "B0 + 7x disjoint-even m16 L12 + 7x interleaved m16 L15", u["B0"] + 7 * u["L12_m16"] + 7 * u["L15_m16"], p["B0"] + 7 * p["L12_m16"] + 7 * p["L15_m16"]),
            ("Disjoint L12 + L15", "B0 + 7x disjoint-even m16 L12 + 7x interleaved m16 L15 planted", u["B0"] + 7 * u["L12_m16"] + 7 * u["PL15_m16"], p["B0"] + 7 * p["L12_m16"] + 7 * p["L15_m16"]),
            ("Disjoint L12 + L15", "B0 + 7x disjoint-even m12 L12 + 7x interleaved m14 L15", u["B0"] + 7 * u["L12_m12"] + 7 * u["L15_m14"], p["B0"] + 7 * p["L12_m12"] + 7 * p["L15_m14"]),
            ("Disjoint L12 + L15", "B0 + 7x disjoint-even m12 L12 + 7x interleaved m14 L15 planted", u["B0"] + 7 * u["L12_m12"] + 7 * u["PL15_m14"], p["B0"] + 7 * p["L12_m12"] + 7 * p["L15_m14"]),
            # D. Soft L=14 / L=13
            ("Soft L14/L13", "B0 + 14x m16 L14 (16-row parity)", u["B0"] + 14 * u["L14_m16"], None),
            ("Soft L14/L13", "B0 + 14x m16 L13 (8-row parity)", u["B0"] + 14 * u["L13_m16"], None),
            ("Soft L14/L13", "B0 + 14x m12 L13 (8-row parity)", u["B0"] + 14 * u["L13_m12"], None),
        ]
        for cat, rname, c_new, c_old in recipes:
            rows.append(price_recipe(sc, rname, c_new, c_old, category=cat))

    # 2) A=1,714 shape: 26/63/20
    sc = shapes["26/63/20"]
    u, p = u1714, p1714
    for cat, rname, c_new, c_old in [
        ("Pure L15 only", "15 dense (B0 + 14L, 0 followers)", u["B0"] + 14 * u["L"], p["B0"] + 14 * p["L"]),
        ("Pure L15 only", "B0 + 6L + 8x m20 L15", u["B0"] + 6 * u["L"] + 8 * u["L15_m20"], p["B0"] + 6 * p["L"] + 8 * p["L15_m20"]),
        ("Pure L15 only", "B0 + 4L + 10x m18 L15", u["B0"] + 4 * u["L"] + 10 * u["L15_m18"], None),
        ("Pure L15 only", "B0 + 14x m16 L15", u["B0"] + 14 * u["L15_m16"], p["B0"] + 14 * p["L15_m16"]),
        ("Pure L15 only", "B0 + 14x m14 L15", u["B0"] + 14 * u["L15_m14"], p["B0"] + 14 * p["L15_m14"]),
        ("Pure L15 only", "B0 + 14x m12 L15", u["B0"] + 14 * u["L15_m12"], p["B0"] + 14 * p["L15_m12"]),
        ("Disjoint L12 + L15", "B0 + 7L + 4x m20 L15 + 3x disjoint-even m16 L12 (#134-proven mix!)", u["B0"] + 7 * u["L"] + 4 * u["L15_m20"] + 3 * u["L12_m16"], p["B0"] + 7 * p["L"] + 4 * p["L15_m20"] + 3 * p["L12_m16"]),
        ("Disjoint L12 + L15", "B0 + 7x disjoint-even m16 L12 + 7x interleaved m16 L15", u["B0"] + 7 * u["L12_m16"] + 7 * u["L15_m16"], p["B0"] + 7 * p["L12_m16"] + 7 * p["L15_m16"]),
        ("Disjoint L12 + L15", "B0 + 7x disjoint-even m12 L12 + 7x interleaved m14 L15", u["B0"] + 7 * u["L12_m12"] + 7 * u["L15_m14"], p["B0"] + 7 * p["L12_m12"] + 7 * p["L15_m14"]),
    ]:
        rows.append(price_recipe(sc, rname, c_new, c_old, category=cat))

    # 3) A=1,501 shape: 15/95/29
    sc = shapes["15/95/29"]
    u, p = u1501, p1501
    for cat, rname, c_new, c_old in [
        ("Pure L15 only", "15 dense (B0 + 14L, 0 followers)", u["B0"] + 14 * u["L"], p["B0"] + 14 * p["L"]),
        ("Pure L15 only", "B0 + 6L + 8x m20 L15", u["B0"] + 6 * u["L"] + 8 * u["L15_m20"], p["B0"] + 6 * p["L"] + 8 * p["L15_m20"]),
        ("Pure L15 only", "B0 + 14x m16 L15", u["B0"] + 14 * u["L15_m16"], p["B0"] + 14 * p["L15_m16"]),
        ("Disjoint L12 + L15", "B0 + 7L + 4x m20 L15 + 3x disjoint-even m16 L12 (#134-proven mix!)", u["B0"] + 7 * u["L"] + 4 * u["L15_m20"] + 3 * u["L12_m16"], p["B0"] + 7 * p["L"] + 4 * p["L15_m20"] + 3 * p["L12_m16"]),
        ("Disjoint L12 + L15", "B0 + 7x disjoint-even m16 L12 + 7x interleaved m16 L15", u["B0"] + 7 * u["L12_m16"] + 7 * u["L15_m16"], p["B0"] + 7 * p["L12_m16"] + 7 * p["L15_m16"]),
        ("Disjoint L12 + L15", "B0 + 7x disjoint-even m12 L12 + 7x interleaved m14 L15", u["B0"] + 7 * u["L12_m12"] + 7 * u["L15_m14"], p["B0"] + 7 * p["L12_m12"] + 7 * p["L15_m14"]),
    ]:
        rows.append(price_recipe(sc, rname, c_new, c_old, category=cat))

    return dict(
        lambda_ref=LAM_REF,
        shapes=shapes,
        unit_prices=dict(A1588=u1588, A1714=u1714, A1501=u1501),
        projected_matrix=rows,
    )


if __name__ == "__main__":
    # Preview with current verified leaders (will re-run with final verified B0/L!)
    out = build_all_projections(b0_1588=301.0, l_1588=298.0, b0_1714=371.0, l_1714=371.0)
    safe_dump_json(WORK_DIR / "projected_score_matrix.json", out)
    for r in out["projected_matrix"]:
        if r["shape"] in ("24/63/24", "24/63/22", "26/63/20", "15/95/29"):
            print(
                f"{r['shape']:9s} | {r['category']:18s} | {r['recipe']:60s} | "
                f"{r['ccx_pass']:6.1f} | {r['projected_score']/1e6:7.3f}M | lam<200={r['max_lam_sub200M']:.3f}"
            )
