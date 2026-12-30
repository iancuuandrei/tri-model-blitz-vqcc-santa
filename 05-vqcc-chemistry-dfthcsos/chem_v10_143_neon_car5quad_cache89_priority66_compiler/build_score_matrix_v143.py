# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #143 Deliverable 2/4: Exact Official Walk Score Matrix (`official_score_matrix_v143.json`)

Computes exact official walk scores using unmodified `dfthcsos.verify.heuristic_costs` across ALL
NINE B=95 / B=111 / B=127 target shapes (`11/127/35`, `11/127/37`, `12/111/35`, `12/111/33`,
`13/95/33`, `14/95/31`, `14/95/29`, `15/95/29`, `15/95/27`), strictly from 64-shot VERIFIED
unit prices in `price_table_v143.json`, and computes exact `#143 vs #140` official score savings!
"""
from __future__ import annotations

import json

from guard143 import WORK_DIR, safe_dump_json, setup_apache_paths

setup_apache_paths()
from dfthcsos import verify as official_verify

LAM_REF = 46.94

TARGET_SHAPES = [
    (11, 127, 35),
    (11, 127, 37),
    (12, 111, 35),
    (12, 111, 33),
    (13, 95, 33),
    (14, 95, 31),
    (14, 95, 29),
    (15, 95, 29),
    (15, 95, 27),
]

REF_140_PATH = (
    WORK_DIR.parent
    / "chem_v10_140_neon_b95_b111_compiler_and_134_shave"
    / "price_table_car5_bonus.json"
)


def shape_constants(R: int, B: int, C: int, J: int = 5, brot: int = 7, max_q: int = 128) -> dict:
    A = 76 + R * B
    ns = (A - 1).bit_length()
    hc = official_verify.heuristic_costs(num_orbitals=76, rank_r=R, bases_b=B, ensemble_c=C, brot=brot)
    q_pers = hc["persistent_qubits"] + J * brot
    q_temp = max(hc["temporary_qubits"], max_q - (ns + J * brot))
    Q = q_pers + q_temp
    fixed_T = hc["toffoli"]
    return dict(
        shape=f"{R}/{B}/{C}", R=R, B=B, C=C, A=A,
        H16=(A + 15) // 16, H8=(A + 7) // 8,
        Q=int(Q), fixed_T=int(fixed_T),
    )


def price_row(sc: dict, mix_id: str, recipe_name: str, ccx_143: float, ccx_140: float | None) -> dict:
    Q = sc["Q"]
    T_nl = sc["fixed_T"]
    T_143 = T_nl + 2.0 * ccx_143
    score_143 = LAM_REF * Q * T_143
    d_ccx = None
    d_score_M = None
    score_140_M = None
    if ccx_140 is not None:
        T_140 = T_nl + 2.0 * ccx_140
        score_140 = LAM_REF * Q * T_140
        score_140_M = round(score_140 / 1e6, 3)
        d_ccx = round(ccx_143 - ccx_140, 2)
        d_score_M = round((score_143 - score_140) / 1e6, 3)
    return dict(
        shape=sc["shape"],
        A=sc["A"],
        Q=Q,
        T_nl=T_nl,
        mix_id=mix_id,
        recipe=recipe_name,
        ccx_pass_v143=round(float(ccx_143), 2),
        ccx_pass_v140=round(float(ccx_140), 2) if ccx_140 is not None else None,
        delta_ccx_vs_140=d_ccx,
        T_total_v143=round(float(T_143), 2),
        lambda_ref=LAM_REF,
        projected_score_v143=round(float(score_143), 2),
        projected_score_v143_M=round(float(score_143) / 1e6, 3),
        projected_score_v140_M=score_140_M,
        delta_score_vs_140_M=d_score_M,
        beats_134_259M12=bool(score_143 < 259_119_820.10),
        max_lam_sub200M=round(200_000_000.0 / (Q * T_143), 4),
        max_lam_sub220M=round(220_000_000.0 / (Q * T_143), 4),
        max_lam_sub240M=round(240_000_000.0 / (Q * T_143), 4),
    )


def build_score_matrix() -> dict:
    pt = json.loads((WORK_DIR / "price_table_v143.json").read_text(encoding="utf-8"))
    ref140 = json.loads(REF_140_PATH.read_text(encoding="utf-8")) if REF_140_PATH.exists() else {}

    shapes_info = {}
    rows = []
    for R, B, C in TARGET_SHAPES:
        sc = shape_constants(R, B, C)
        shapes_info[sc["shape"]] = sc
        u = {k: float(v["exp"]) for k, v in pt["entries"][str(sc["A"])].items()}
        r4 = {k: float(v["exp"]) for k, v in ref140.get(str(sc["A"]), {}).items()}

        def _mix(u_d):
            return {
                "car5_dense_only":       ("B0 + 14x dense B1",                                       u_d["B0_car5"] + 14 * u_d["B1_dense_car5"]),
                "car5_mix_134_7f":       ("#134 mix: B0 + 7x B1 + 3x L12_m16 + 4x L15_m20",          u_d["B0_car5"] + 7 * u_d["B1_dense_car5"] + 3 * u_d["L12_m16_car5"] + 4 * u_d["L15_m20_car5"]),
                "car5_all14_l15_m20":    ("B0 + 14x L15_m20",                                        u_d["B0_car5"] + 14 * u_d["L15_m20_car5"]),
                "car5_all14_l15_m16":    ("B0 + 14x L15_m16 (ZERO L=12)",                            u_d["B0_car5"] + 14 * u_d["L15_m16_car5"]),
                "car5_all14_l14_m20":    ("B0 + 14x L14_m20 (16-row parity)",                        u_d["B0_car5"] + 14 * u_d["L14_m20_car5"]) if "L14_m20_car5" in u_d else None,
                "car5_all14_l14_m16":    ("B0 + 14x L14_m16 (16-row parity)",                        u_d["B0_car5"] + 14 * u_d["L14_m16_car5"]),
                "car5_all14_l13_m20":    ("B0 + 14x L13_m20 (8-row parity)",                         u_d["B0_car5"] + 14 * u_d["L13_m20_car5"]) if "L13_m20_car5" in u_d else None,
                "car5_all14_l13_m16":    ("B0 + 14x L13_m16 (8-row parity)",                         u_d["B0_car5"] + 14 * u_d["L13_m16_car5"]),
                "car5_even_l12_odd_l15": ("B0 + 7x even L12_m16 + 7x odd L15_m16",                   u_d["B0_car5"] + 7 * u_d["L12_m16_car5"] + 7 * u_d["L15_m16_car5"]),
                "car5_all14_l12_m16":    ("B0 + 14x L12_m16",                                        u_d["B0_car5"] + 14 * u_d["L12_m16_car5"]),
            }

        m143 = _mix(u)
        m140 = _mix(r4) if r4 else {}
        for mid, val in m143.items():
            if val is None:
                continue
            rname, c143 = val
            c140 = m140[mid][1] if (mid in m140 and m140[mid] is not None) else None
            rows.append(price_row(sc, mid, rname, c143, c140))

    out = dict(
        lambda_ref=LAM_REF,
        label="PROJECTED (exact dfthcsos.verify.heuristic_costs from 100% 64-shot VERIFIED v143 car5_quad unit prices)",
        shapes=shapes_info,
        score_matrix=rows,
    )
    safe_dump_json(WORK_DIR / "official_score_matrix_v143.json", out)
    return out


if __name__ == "__main__":
    out = build_score_matrix()
    print("=== V10-TITAN #143 OFFICIAL WALK SCORE MATRIX (PROJECTED @ lam = 46.94, 64-shot VERIFIED unit prices) ===")
    for r in out["score_matrix"]:
        ds = f" (vs #140: {r['delta_ccx_vs_140']:+.1f} CCX / {r['delta_score_vs_140_M']:+.3f}M)" if r["delta_ccx_vs_140"] is not None else ""
        print(
            f"{r['shape']:9s} (A={r['A']}) | {r['mix_id']:21s} | CCX={r['ccx_pass_v143']:6.1f} | "
            f"T={r['T_total_v143']:7.1f} | Score={r['projected_score_v143_M']:7.3f}M{ds}"
        )
