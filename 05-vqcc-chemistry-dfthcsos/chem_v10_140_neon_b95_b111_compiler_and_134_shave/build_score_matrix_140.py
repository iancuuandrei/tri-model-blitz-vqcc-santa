# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #140 Deliverable 1: Exact Official Walk Score Matrix across ALL EIGHT
B=95 / B=111 / B=127 shapes using unmodified `dfthcsos.verify.heuristic_costs` (lam = 46.94)
and ONLY 64-shot VERIFIED unit prices from `price_table_A{1311,1406,1408,1473,1501}.json`!
"""
from __future__ import annotations

import json

from guard140 import WORK_DIR, safe_dump_json, setup_apache_paths

setup_apache_paths()
from dfthcsos import verify as official_verify

LAM_REF = 46.94

TARGET_SHAPES = [
    (13, 95, 33),
    (14, 95, 31),
    (14, 95, 29),
    (12, 111, 33),
    (12, 111, 35),
    (15, 95, 29),
    (15, 95, 27),
    (11, 127, 37),
]


def shape_constants(R: int, B: int, C: int, J: int = 5, brot: int = 7, max_q: int = 128) -> dict:
    A = 76 + R * B
    ns = (A - 1).bit_length()
    hc = official_verify.heuristic_costs(num_orbitals=76, rank_r=R, bases_b=B, ensemble_c=C, brot=brot)
    q_pers = hc["persistent_qubits"] + J * brot
    q_temp = max(hc["temporary_qubits"], max_q - (ns + J * brot))
    Q = q_pers + q_temp
    fixed_T = hc["toffoli"]
    return dict(shape=f"{R}/{B}/{C}", R=R, B=B, C=C, A=A, H16=(A + 15) // 16, H8=(A + 7) // 8, Q=int(Q), fixed_T=int(fixed_T))


def load_verified_unit_prices() -> dict[int, dict[str, float]]:
    prices: dict[int, dict[str, float]] = {}
    for A in (1311, 1406, 1408, 1473, 1501):
        p = WORK_DIR / f"price_table_A{A}.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        u = {}
        for k, rec in data["entries"].items():
            assert rec["verify"]["verified"] and rec["verify"]["qubits"] <= 128 and rec["verify"]["z_pow"] == 0
            u[k] = float(rec["meta"]["expected_one_way"])
        prices[A] = u
    return prices


def price_row(sc: dict, mix_id: str, recipe_name: str, ccx_pass: float) -> dict:
    Q = sc["Q"]
    T_nl = sc["fixed_T"]
    T_tot = T_nl + 2.0 * ccx_pass
    score = LAM_REF * Q * T_tot
    return dict(
        shape=sc["shape"],
        A=sc["A"],
        Q=Q,
        T_nl=T_nl,
        mix_id=mix_id,
        recipe=recipe_name,
        ccx_pass=round(float(ccx_pass), 2),
        T_total=round(float(T_tot), 2),
        lambda_ref=LAM_REF,
        projected_score=round(float(score), 2),
        projected_score_M=round(float(score) / 1e6, 3),
        beats_134_259M12=bool(score < 259_119_820.10),
        max_lam_sub200M=round(200_000_000.0 / (Q * T_tot), 4),
        max_lam_sub220M=round(220_000_000.0 / (Q * T_tot), 4),
        max_lam_sub240M=round(240_000_000.0 / (Q * T_tot), 4),
    )


def build_score_matrix() -> dict:
    unit_prices = load_verified_unit_prices()
    shapes_info = {}
    rows = []

    for R, B, C in TARGET_SHAPES:
        sc = shape_constants(R, B, C)
        shapes_info[sc["shape"]] = sc
        u = unit_prices[sc["A"]]

        b0 = u["B0_zc"]
        b1 = u["B1_dense_r30"]
        l15_m20 = u["L15_m20"]
        l15_m16 = u["L15_m16"]
        l15_m14 = u["L15_m14"]
        pl_m20 = u["PL15_m20_r10"]
        pl_m16 = u["PL15_m16_r14"]
        pl_m14 = u["PL15_m14_r16"]
        pl_b0_m16 = u["PL15_B0_m16"]
        pl_b0_m14 = u["PL15_B0_m14"]
        l12_m16 = u["L12_m16"]
        l12_m12 = u["L12_m12"]
        l13_m16 = u["L13_m16"]
        l13_m12 = u["L13_m12"]
        l14_m16 = u["L14_m16"]

        mixes = [
            ("dense_only",         "0 followers: B0 + 14x dense B1",                                 b0 + 14 * b1),
            ("mix_134_7f",         "#134 mix: B0 + 7x B1 + 3x r16 L12 + 4x m20 L15",                 b0 + 7 * b1 + 3 * l12_m16 + 4 * l15_m20),
            ("mix_134_7f_planted", "B0 + 7x B1 + 3x r16 L12 + 4x m20 L15 planted pure-high",         b0 + 7 * b1 + 3 * l12_m16 + 4 * pl_m20),
            ("even_l12_odd_l15",   "B0 + 7x even r16 L12 + 7x odd m16 L15 (non-planted)",            b0 + 7 * l12_m16 + 7 * l15_m16),
            ("even_l12_odd_pl15",  "B0 + 7x even r16 L12 + 7x odd m16 L15 planted pure-high",        b0 + 7 * l12_m16 + 7 * pl_m16),
            ("all14_l15_m16",      "B0 + 14x m16 L15 (ZERO L=12, non-planted)",                      b0 + 14 * l15_m16),
            ("all14_l14_m16",      "B0 + 14x m16 Soft L=14 (16-row parity)",                         b0 + 14 * l14_m16),
            ("all14_l13_m16",      "B0 + 14x m16 Soft L=13 (8-row parity)",                          b0 + 14 * l13_m16),
            ("all14_pl15_m16",     "14x planted pure-high L15 m=16 (B0_pl + 14x m16, ZERO L=12!)",   pl_b0_m16 + 14 * pl_m16),
            ("all14_pl15_m14",     "14x planted pure-high L15 m=14 (B0_pl + 14x m14, ZERO L=12!)",   pl_b0_m14 + 14 * pl_m14),
            ("even_m12_odd_pl14",  "B0 + 7x even m12 L12 + 7x odd m14 L15 planted pure-high",        b0 + 7 * l12_m12 + 7 * pl_m14),
        ]
        for mid, rname, ccx_p in mixes:
            rows.append(price_row(sc, mid, rname, ccx_p))

    car5_path = WORK_DIR / "price_table_car5_bonus.json"
    car5_prices = json.loads(car5_path.read_text(encoding="utf-8")) if car5_path.exists() else {}
    car5_rows = []
    if car5_prices:
        for R, B, C in TARGET_SHAPES:
            sc = shapes_info[f"{R}/{B}/{C}"]
            c5 = car5_prices[str(sc["A"])]
            b0c = c5["B0_car5"]["exp"]
            b1c = c5["B1_dense_car5"]["exp"]
            m20c = c5["L15_m20_car5"]["exp"]
            m16c = c5["L15_m16_car5"]["exp"]
            l14c = c5["L14_m16_car5"]["exp"]
            l13c = c5["L13_m16_car5"]["exp"]
            l12c = c5["L12_m16_car5"]["exp"]
            for mid, rname, ccx_p in [
                ("car5_dense_only",    "car5 0 followers: B0_car5 + 14x B1_car5",                 b0c + 14 * b1c),
                ("car5_mix_134_7f",    "car5 #134 mix: B0 + 7x B1 + 3x r16 L12 + 4x m20 L15",     b0c + 7 * b1c + 3 * l12c + 4 * m20c),
                ("car5_all14_l15_m16", "car5 B0 + 14x m16 L15 (ZERO L=12)",                       b0c + 14 * m16c),
                ("car5_all14_l14_m16", "car5 B0 + 14x m16 Soft L=14 (16-row parity)",             b0c + 14 * l14c),
                ("car5_all14_l13_m16", "car5 B0 + 14x m16 Soft L=13 (8-row parity)",              b0c + 14 * l13c),
                ("car5_even_l12_odd_l15", "car5 B0 + 7x even r16 L12 + 7x odd m16 L15",           b0c + 7 * l12c + 7 * m16c),
            ]:
                car5_rows.append(price_row(sc, mid, rname, ccx_p))

    out = dict(
        lambda_ref=LAM_REF,
        shapes=shapes_info,
        unit_prices={str(k): v for k, v in unit_prices.items()},
        car5_unit_prices=car5_prices,
        score_matrix=rows,
        car5_score_matrix=car5_rows,
    )
    safe_dump_json(WORK_DIR / "official_score_matrix_140.json", out)
    return out


if __name__ == "__main__":
    out = build_score_matrix()
    print("=== ZERO-CARRIER VERIFIED SCORE MATRIX (lam = 46.94) ===")
    for r in out["score_matrix"]:
        print(
            f"{r['shape']:9s} (A={r['A']}) | {r['mix_id']:19s} | CCX={r['ccx_pass']:6.1f} | "
            f"T={r['T_total']:7.1f} | Score={r['projected_score_M']:7.3f}M | lam<200={r['max_lam_sub200M']:.3f}"
        )
    if out["car5_score_matrix"]:
        print("\n=== 5-CARRIER (car5, 0.000 mHa gauge) VERIFIED SCORE MATRIX (lam = 46.94) ===")
        for r in out["car5_score_matrix"]:
            print(
                f"{r['shape']:9s} (A={r['A']}) | {r['mix_id']:21s} | CCX={r['ccx_pass']:6.1f} | "
                f"T={r['T_total']:7.1f} | Score={r['projected_score_M']:7.3f}M | lam<200={r['max_lam_sub200M']:.3f}"
            )
