# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #153 Deliverable 3: Exact Official Walk Score Matrix (`official_score_matrix_v153.json`)

Computes exact PROJECTED official walk scores via unmodified `dfthcsos.verify.heuristic_costs`
at `lambda_eff = 46.94` strictly from 64-shot VERIFIED unit prices in `price_table_v153.json`
(and `#143` `price_table_v143.json` for `job_04db` reference shapes) across ALL `job_04da2` &
`job_04db` shapes and ALL required mixes:
  - `dense_only` : B0 + 14 x B1_dense
  - `3xL12`      : B0 + 11 x B1_dense + 3 x L12_m16
  - `H1 (7F)`    : B0 +  7 x B1_dense + 4 x L15_m20 + 3 x L12_m16
  - `H4full (8F)`: B0 +  6 x B1_dense + 4 x L15_m20 + 4 x L12_m16
  - `H1_L13`     : B0 +  7 x B1_dense + 4 x L13_m20 + 3 x L12_m16
  - Plus bonus rows: `H1_L14`, `14xL15_m20`, `14xL15_m16`, `14xL12_m16`!
"""
from __future__ import annotations

import json

from guard153 import DIR_143, WORK_DIR, peak_rss_bytes, safe_dump_json, setup_apache_paths

setup_apache_paths()
from dfthcsos import verify as official_verify

LAM_REF = 46.94
PUBLIC_SOTA = 243_730_000.0
CERT_134 = 259_119_820.10
CERT_148 = 255_449_000.0  # #148 verified ~255.45M

# All 10 required new Pareto shapes (job_04da2 & secondary Pareto) + 6 job_04db reference shapes!
NEW_PARETO_SHAPES = [
    (18, 79, 23),  # A=1498 (job_04da2!)
    (17, 79, 25),  # A=1419 (job_04da2!)
    (17, 79, 24),  # A=1419 (job_04da2!)
    (16, 79, 26),  # A=1340 (job_04da2!)
    (16, 79, 25),  # A=1340 (job_04da2!)
    (15, 79, 27),  # A=1261 (job_04da2!)
    (14, 87, 29),  # A=1294 (secondary Pareto)
    (15, 87, 27),  # A=1381 (secondary Pareto)
    (20, 63, 22),  # A=1336 (secondary Pareto B=63 cliff)
    (11, 111, 39), # A=1297 (secondary Pareto B=111 rem1)
]

REF_04DB_SHAPES = [
    (11, 127, 35),  # A=1473
    (12, 111, 35),  # A=1408
    (12, 111, 33),  # A=1408
    (13, 95, 33),   # A=1311
    (14, 95, 29),   # A=1406
    (15, 95, 27),   # A=1501
]


def shape_constants(R: int, B: int, C: int, J: int = 5, brot: int = 7, max_q: int = 128) -> dict:
    A = 76 + R * B
    ns = (A - 1).bit_length()
    hc = official_verify.heuristic_costs(num_orbitals=76, rank_r=R, bases_b=B, ensemble_c=C, brot=brot)
    q_pers = hc["persistent_qubits"] + J * brot
    q_temp = max(hc["temporary_qubits"], max_q - (ns + J * brot))
    Q = q_pers + q_temp
    fixed_T = hc["toffoli"]
    return dict(
        shape=f"{R}/{B}/{C}",
        R=R, B=B, C=C,
        RB=R * B, RC=R * C,
        A=A, ns=ns,
        H16=(A + 15) // 16, rem16=A % 16,
        H8=(A + 7) // 8, rem8=A % 8,
        Q=int(Q),
        fixed_T=int(fixed_T),
        super_orbital_B_gt_76=(B > 76),
    )


def price_row(sc: dict, source: str, mix_id: str, recipe_name: str, ccx_pass: float) -> dict:
    Q = sc["Q"]
    T_nl = sc["fixed_T"]
    T_tot = T_nl + 2.0 * ccx_pass
    score = LAM_REF * Q * T_tot
    return dict(
        shape=sc["shape"],
        A=sc["A"],
        RB=sc["RB"],
        RC=sc["RC"],
        Q=Q,
        T_nl=T_nl,
        price_source=source,
        mix_id=mix_id,
        recipe=recipe_name,
        ccx_pass=round(float(ccx_pass), 3),
        T_total=round(float(T_tot), 3),
        lambda_ref=LAM_REF,
        projected_score=round(float(score), 2),
        projected_score_M=round(float(score) / 1e6, 3),
        delta_vs_public_243M73_M=round((score - PUBLIC_SOTA) / 1e6, 3),
        beats_public_243M73=bool(score < PUBLIC_SOTA),
        beats_134_259M12=bool(score < CERT_134),
        max_lam_sub243M73=round(PUBLIC_SOTA / (Q * T_tot), 4),
        max_lam_sub230M=round(230_000_000.0 / (Q * T_tot), 4),
        max_lam_sub220M=round(220_000_000.0 / (Q * T_tot), 4),
        max_lam_sub200M=round(200_000_000.0 / (Q * T_tot), 4),
    )


def build_score_matrix() -> dict:
    pt153 = json.loads((WORK_DIR / "price_table_v153.json").read_text(encoding="utf-8"))
    pt143_path = DIR_143 / "price_table_v143.json"
    pt143 = json.loads(pt143_path.read_text(encoding="utf-8")) if pt143_path.exists() else {"entries": {}}

    shapes_info = {}
    rows = []
    summary_by_shape = {}

    for group_tag, shape_list in (("new_pareto_v153", NEW_PARETO_SHAPES), ("ref_04db_v143", REF_04DB_SHAPES)):
        for R, B, C in shape_list:
            sc = shape_constants(R, B, C)
            sc["group"] = group_tag
            shapes_info[sc["shape"]] = sc
            A_s = str(sc["A"])
            if A_s in pt153["entries"]:
                u = {k: float(v["exp"]) for k, v in pt153["entries"][A_s].items()}
                src = "v153_verified_64shot"
            elif A_s in pt143["entries"]:
                u = {k: float(v["exp"]) for k, v in pt143["entries"][A_s].items()}
                src = "v143_verified_64shot"
            else:
                raise KeyError(f"Missing verified unit prices for A={A_s}")

            mixes = [
                ("dense_only",  "B0 + 14x B1_dense",                                 u["B0_car5"] + 14 * u["B1_dense_car5"]),
                ("3xL12",       "B0 + 11x B1_dense + 3x L12_m16",                    u["B0_car5"] + 11 * u["B1_dense_car5"] + 3 * u["L12_m16_car5"]),
                ("H1_7F",       "B0 + 7x B1_dense + 4x L15_m20 + 3x L12_m16",        u["B0_car5"] + 7 * u["B1_dense_car5"] + 4 * u["L15_m20_car5"] + 3 * u["L12_m16_car5"]),
                ("H4full_8F",   "B0 + 6x B1_dense + 4x L15_m20 + 4x L12_m16",        u["B0_car5"] + 6 * u["B1_dense_car5"] + 4 * u["L15_m20_car5"] + 4 * u["L12_m16_car5"]),
                ("H1_L13",      "B0 + 7x B1_dense + 4x L13_m20 + 3x L12_m16",        u["B0_car5"] + 7 * u["B1_dense_car5"] + 4 * u["L13_m20_car5"] + 3 * u["L12_m16_car5"]),
                ("H1_L14",      "B0 + 7x B1_dense + 4x L14_m20 + 3x L12_m16",        u["B0_car5"] + 7 * u["B1_dense_car5"] + 4 * u["L14_m20_car5"] + 3 * u["L12_m16_car5"]),
                ("14xL15_m20",  "B0 + 14x L15_m20",                                  u["B0_car5"] + 14 * u["L15_m20_car5"]),
                ("14xL15_m16",  "B0 + 14x L15_m16",                                  u["B0_car5"] + 14 * u["L15_m16_car5"]),
                ("14xL12_m16",  "B0 + 14x L12_m16",                                  u["B0_car5"] + 14 * u["L12_m16_car5"]),
            ]

            sum_row = dict(shape=sc["shape"], A=sc["A"], RB=sc["RB"], RC=sc["RC"], Q=sc["Q"], T_nl=sc["fixed_T"], group=group_tag)
            for mid, rname, c_tot in mixes:
                pr = price_row(sc, src, mid, rname, c_tot)
                rows.append(pr)
                sum_row[mid] = dict(ccx_pass=pr["ccx_pass"], score_M=pr["projected_score_M"])
            summary_by_shape[sc["shape"]] = sum_row

    out = dict(
        lambda_ref=LAM_REF,
        public_sota_M=243.73,
        label="PROJECTED (exact dfthcsos.verify.heuristic_costs from 100% 64-shot VERIFIED v153/v143 car5_quad unit prices)",
        shapes=shapes_info,
        summary_by_shape=summary_by_shape,
        score_matrix=rows,
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
    safe_dump_json(WORK_DIR / "official_score_matrix_v153.json", out)
    return out


if __name__ == "__main__":
    out = build_score_matrix()
    print("=== V10-TITAN #153 OFFICIAL WALK SCORE MATRIX (PROJECTED @ lam = 46.94, 64-shot VERIFIED prices) ===")
    print(f"{'Shape':>9} {'A':>4} {'RB':>4} {'RC':>3} {'Q':>3} {'T_nl':>5} | {'dense_only':>10} {'3xL12':>8} {'H1(7F)':>8} {'H4full':>8} {'H1_L13':>8} | {'14xL15':>8} {'14xL12':>8}")
    for sh, s in out["summary_by_shape"].items():
        print(
            f"{sh:>9} {s['A']:4d} {s['RB']:4d} {s['RC']:3d} {s['Q']:3d} {s['T_nl']:5d} | "
            f"{s['dense_only']['score_M']:9.3f}M {s['3xL12']['score_M']:7.3f}M {s['H1_7F']['score_M']:7.3f}M "
            f"{s['H4full_8F']['score_M']:7.3f}M {s['H1_L13']['score_M']:7.3f}M | "
            f"{s['14xL15_m20']['score_M']:7.3f}M {s['14xL12_m16']['score_M']:7.3f}M"
        )
