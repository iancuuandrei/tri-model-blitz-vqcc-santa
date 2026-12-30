# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #159 Deliverable 1b: Exact Official Walk Score Matrix (`score_matrix_job04db_v159.json`).

Computes exact PROJECTED official walk scores via unmodified `dfthcsos.verify.heuristic_costs`
strictly from 100% 64-shot VERIFIED unit prices (`#143`, `#148`, `#150`, `#153`, `#156`, `#159`)
for ALL 9 `job_04db` shapes + `18/79/24` (plus bonus `15/87/27`, `11/127/35`):
  - `15/95/29` (A=1501), `12/111/33` (A=1408), `12/111/35` (A=1408), `9/127/48` (A=1219),
    `15/95/27` (A=1501), `11/127/33` (A=1473), `11/111/39` (A=1297), `14/95/31` (A=1406),
    `12/107/34` (A=1360), `18/79/24` (A=1498), plus `15/87/27` (A=1381) and `11/127/35` (A=1473)
across ALL 7 required mixes (+ bonus `P7_L12_shared`):
  - `dense_only` : B0 + 14x B1_dense
  - `3xL12`      : B0 + 11x B1_dense + 3x L12_m16
  - `H1_7F`      : B0 +  7x B1_dense + 4x L15_m20 + 3x L12_m16
  - `H4full_8F`  : B0 +  6x B1_dense + 4x L15_m20 + 4x L12_m16
  - `P7_shared`  : B0 +  8x B1_dense + 3x planted_L15_m20 + 3x planted_L15_m16
  - `P9_shared`  : B0 +  6x B1_dense + 4x planted_L15_m20 + 4x planted_L15_m16
  - `P11_shared` : B0 +  4x B1_dense + 3x planted_L15_m20 + 4x planted_L15_m16 + 3x planted_L15_m14
  - `P7_L12_sh`  : B0 +  8x B1_dense + 3x planted_L15_m20 + 3x planted_L12_m16
"""
from __future__ import annotations

import json
from pathlib import Path

import guard159 as g

g.setup_apache_paths()
from dfthcsos import verify as official_verify

LAM_REF = 46.94
PUBLIC_SOTA = 243_730_000.0
CERT_148 = 255_449_772.35

# All 9 job_04db shapes + 18/79/24 (plus bonus 15/87/27 & 11/127/35 reference!)
TARGET_SHAPES = [
    ("job_04db", (15, 95, 29)),   # A=1501
    ("job_04db", (12, 111, 33)),  # A=1408
    ("job_04db", (12, 111, 35)),  # A=1408
    ("job_04db", (9, 127, 48)),   # A=1219
    ("job_04db", (15, 95, 27)),   # A=1501
    ("job_04db", (11, 127, 33)),  # A=1473
    ("job_04db", (11, 111, 39)),  # A=1297
    ("job_04db", (14, 95, 31)),   # A=1406
    ("job_04db", (12, 107, 34)),  # A=1360
    ("super_b79", (18, 79, 24)),  # A=1498
    ("bonus_b87", (15, 87, 27)),  # A=1381
    ("ref_cert",  (11, 127, 35)), # A=1473 (#148 baseline)
]


def load_verified_unit_prices() -> dict[int, dict[str, tuple[float, str]]]:
    """Assemble strictly 64-shot VERIFIED unit prices (taking lowest verified CCX across
    #143, #148, #150, #153, #156, #159) with exact source attribution per (A, loader_type)!
    """
    prices: dict[int, dict[str, tuple[float, str]]] = {}

    def _put(A: int, key: str, val: float, src: str):
        dA = prices.setdefault(int(A), {})
        if key not in dA or val < dA[key][0]:
            dA[key] = (float(val), src)

    # 1) #143 price_table_v143.json
    p143 = json.loads((g.DIR_143 / "price_table_v143.json").read_text(encoding="utf-8"))
    for A_s, ent in p143["entries"].items():
        A = int(A_s)
        for k, v in ent.items():
            _put(A, k, float(v["exp"]), "v143_64shot")

    # 2) #148 certified B0 on A=1473 (278.0 CCX)
    b0_148 = json.loads((g.DIR_148 / "B0_4.json").read_text(encoding="utf-8"))
    _put(1473, "B0_car5", float(b0_148["meta"]["expected_one_way"]), "v148_cert_B0")

    # 3) #150 verified rolling B0 ports on A=1311 (259), 1406 (271), 1408 (272)
    p150_res = json.loads((g.DIR_150 / "results.json").read_text(encoding="utf-8")) if (g.DIR_150 / "results.json").exists() else {}
    for A_r, b0_v in ((1311, 259.0), (1406, 271.0), (1408, 272.0)):
        # Confirm proof exists in #150/proofs before crediting!
        pt150 = g.DIR_150 / "price_table_softleader_v150.json"
        if pt150.exists():
            # Verify via #150 proofs matching A_r
            for pf in (g.DIR_150 / "proofs").glob(f"*_{A_r}_*.json"):
                pd = json.loads(pf.read_text(encoding="utf-8"))
                if pd.get("verify", {}).get("verified") and pd.get("verify", {}).get("mode") == "strict" and abs(pd["verify"]["expected_one_way"] - b0_v) < 1e-6:
                    _put(A_r, "B0_car5", b0_v, f"v150_64shot:{pf.stem}")
                    break

    # 4) #153 price_table_v153.json + d2_batched_cczif_b0_results.json
    p153 = json.loads((g.DIR_153 / "price_table_v153.json").read_text(encoding="utf-8"))
    for A_s, ent in p153["entries"].items():
        A = int(A_s)
        for k, v in ent.items():
            _put(A, k, float(v["exp"]), "v153_64shot")
    d2_153_p = g.DIR_153 / "d2_batched_cczif_b0_results.json"
    if d2_153_p.exists():
        d2_153 = json.loads(d2_153_p.read_text(encoding="utf-8"))
        for row in d2_153.get("rolling_b0_ablation", []):
            if row.get("rolling_verified") and row.get("rolling_exp") is not None:
                _put(int(row["A"]), "B0_car5", float(row["rolling_exp"]), "v153_d2_rolling_64shot")

    # 5) #156 price_table_planted_v156.json (planted pure-high shared fixtures)
    p156 = json.loads((g.DIR_156 / "price_table_planted_v156.json").read_text(encoding="utf-8"))
    for A_s, ent in p156["deterministic_fixtures"].items():
        A = int(A_s)
        for k, v in ent.items():
            _put(A, f"planted_{k}", float(v), "v156_64shot")

    # 6) #159 price_table_a1219_a1360_v159.json (NEW verified A=1219, A=1360, soft-leaders & planted!)
    p159_p = g.WORK_DIR / "price_table_a1219_a1360_v159.json"
    if p159_p.exists():
        p159 = json.loads(p159_p.read_text(encoding="utf-8"))
        for A_s, ent in p159["entries"].items():
            A = int(A_s)
            for k, v in ent.items():
                _put(A, k, float(v["exp"]), "v159_64shot")

    return prices


def shape_constants(R: int, B: int, C: int, J: int = 5, brot: int = 7, max_q: int = 128) -> dict:
    A = 76 + R * B
    ns = (A - 1).bit_length()
    hc = official_verify.heuristic_costs(num_orbitals=76, rank_r=R, bases_b=B, ensemble_c=C, brot=brot)
    q_pers = hc["persistent_qubits"] + J * brot
    q_temp = max(hc["temporary_qubits"], max_q - (ns + J * brot))
    Q = q_pers + q_temp
    return dict(
        shape=f"{R}/{B}/{C}",
        R=R, B=B, C=C,
        RB=R * B, RC=R * C,
        A=A, ns=ns,
        H16=(A + 15) // 16, rem16=A % 16,
        H8=(A + 7) // 8, rem8=A % 8,
        Q=int(Q),
        persistent_qubits=int(q_pers),
        temporary_qubits=int(q_temp),
        fixed_T=int(hc["toffoli"]),
        outer_T=int(hc["outer_state_prep_toffoli"]),
        inner_T=int(hc["inner_state_prep_toffoli"]),
        givens_T=int(hc["givens_rotations_toffoli"]),
    )


def price_row(sc: dict, mix_id: str, recipe: str, ccx_pass: float, sources: dict[str, str]) -> dict:
    Q = sc["Q"]
    T_nl = sc["fixed_T"]
    T_tot = T_nl + 2.0 * ccx_pass
    score = LAM_REF * Q * T_tot
    return dict(
        shape=sc["shape"],
        group=sc["group"],
        A=sc["A"],
        RB=sc["RB"],
        RC=sc["RC"],
        Q=Q,
        T_nl=T_nl,
        mix_id=mix_id,
        recipe=recipe,
        ccx_pass=round(float(ccx_pass), 3),
        T_total=round(float(T_tot), 3),
        lambda_ref=LAM_REF,
        projected_score=round(float(score), 2),
        projected_score_M=round(float(score) / 1e6, 3),
        delta_vs_public_243M73_M=round((score - PUBLIC_SOTA) / 1e6, 3),
        beats_public_243M73=bool(score < PUBLIC_SOTA),
        beats_148_255M45=bool(score < CERT_148),
        max_lam_sub243M73=round(PUBLIC_SOTA / (Q * T_tot), 4),
        max_lam_sub235M=round(235_000_000.0 / (Q * T_tot), 4),
        unit_price_sources=sources,
    )


def build_score_matrix() -> dict:
    prices = load_verified_unit_prices()
    shapes_info = {}
    rows = []
    summary_by_shape = {}
    unit_ledger = {}

    for group_tag, (R, B, C) in TARGET_SHAPES:
        sc = shape_constants(R, B, C)
        sc["group"] = group_tag
        shapes_info[sc["shape"]] = sc
        A = sc["A"]
        assert A in prices, f"Missing verified unit prices for A={A}"
        u_map = prices[A]

        def _get(k: str) -> tuple[float, str]:
            assert k in u_map, f"Missing verified unit price ({A}, {k}); have {sorted(u_map)}"
            return u_map[k]

        b0, s_b0 = _get("B0_car5")
        b1, s_b1 = _get("B1_dense_car5")
        l15_20, s_l15_20 = _get("L15_m20_car5")
        l12_16, s_l12_16 = _get("L12_m16_car5")
        pl_20, s_pl_20 = _get("planted_L15_m20")
        pl_16, s_pl_16 = _get("planted_L15_m16")
        pl_14, s_pl_14 = _get("planted_L15_m14")
        pl_l12, s_pl_l12 = _get("planted_L12_m16")

        unit_ledger[str(A)] = {
            k: dict(exp=v[0], source=v[1])
            for k, v in sorted(u_map.items())
        }

        mixes = [
            ("dense_only", "B0 + 14x B1_dense", b0 + 14 * b1, dict(B0=s_b0, B1=s_b1)),
            ("3xL12", "B0 + 11x B1_dense + 3x L12_m16", b0 + 11 * b1 + 3 * l12_16, dict(B0=s_b0, B1=s_b1, L12=s_l12_16)),
            ("H1_7F", "B0 + 7x B1_dense + 4x L15_m20 + 3x L12_m16", b0 + 7 * b1 + 4 * l15_20 + 3 * l12_16, dict(B0=s_b0, B1=s_b1, L15_m20=s_l15_20, L12=s_l12_16)),
            ("H4full_8F", "B0 + 6x B1_dense + 4x L15_m20 + 4x L12_m16", b0 + 6 * b1 + 4 * l15_20 + 4 * l12_16, dict(B0=s_b0, B1=s_b1, L15_m20=s_l15_20, L12=s_l12_16)),
            ("P7_shared", "B0 + 8x B1_dense + 3x pl_m20 + 3x pl_m16", b0 + 8 * b1 + 3 * pl_20 + 3 * pl_16, dict(B0=s_b0, B1=s_b1, pl_m20=s_pl_20, pl_m16=s_pl_16)),
            ("P9_shared", "B0 + 6x B1_dense + 4x pl_m20 + 4x pl_m16", b0 + 6 * b1 + 4 * pl_20 + 4 * pl_16, dict(B0=s_b0, B1=s_b1, pl_m20=s_pl_20, pl_m16=s_pl_16)),
            ("P11_shared", "B0 + 4x B1_dense + 3x pl_m20 + 4x pl_m16 + 3x pl_m14", b0 + 4 * b1 + 3 * pl_20 + 4 * pl_16 + 3 * pl_14, dict(B0=s_b0, B1=s_b1, pl_m20=s_pl_20, pl_m16=s_pl_16, pl_m14=s_pl_14)),
            ("P7_L12_shared", "B0 + 8x B1_dense + 3x pl_m20 + 3x pl_L12_m16", b0 + 8 * b1 + 3 * pl_20 + 3 * pl_l12, dict(B0=s_b0, B1=s_b1, pl_m20=s_pl_20, pl_L12=s_pl_l12)),
        ]

        sum_row = dict(
            shape=sc["shape"], group=group_tag, A=A, RB=sc["RB"], RC=sc["RC"], Q=sc["Q"], T_nl=sc["fixed_T"],
            unit_B0=b0, unit_B1=b1,
        )
        for mid, rname, c_tot, srcs in mixes:
            pr = price_row(sc, mid, rname, c_tot, srcs)
            rows.append(pr)
            sum_row[mid] = dict(ccx_pass=pr["ccx_pass"], score_M=pr["projected_score_M"], beats_243M73=pr["beats_public_243M73"])
        summary_by_shape[sc["shape"]] = sum_row

    out = dict(
        status="PROJECTED (exact unmodified dfthcsos.verify.heuristic_costs from 100% 64-shot VERIFIED unit prices across #143/#148/#150/#153/#156/#159)",
        lambda_ref=LAM_REF,
        public_sota_M=243.73,
        cert_148_M=255.45,
        shapes=shapes_info,
        verified_unit_prices_by_A=unit_ledger,
        summary_by_shape=summary_by_shape,
        score_matrix=rows,
        peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
    )
    g.safe_dump_json(g.WORK_DIR / "score_matrix_job04db_v159.json", out)
    return out


if __name__ == "__main__":
    out = build_score_matrix()
    print("=== V10-TITAN #159 JOB_04DB + 18/79/24 OFFICIAL WALK SCORE MATRIX (PROJECTED @ lam=46.94, 100% 64-shot VERIFIED unit prices) ===")
    print(f"{'Shape':>9} {'A':>4} {'Q':>3} {'T_nl':>5} | {'dense':>8} {'3xL12':>8} {'H1(7F)':>8} {'H4full':>8} | {'P7_sh':>8} {'P9_sh':>8} {'P11_sh':>8}")
    for sh, s in out["summary_by_shape"].items():
        print(
            f"{sh:>9} {s['A']:4d} {s['Q']:3d} {s['T_nl']:5d} | "
            f"{s['dense_only']['score_M']:7.3f}M {s['3xL12']['score_M']:7.3f}M {s['H1_7F']['score_M']:7.3f}M {s['H4full_8F']['score_M']:7.3f}M | "
            f"{s['P7_shared']['score_M']:7.3f}M {s['P9_shared']['score_M']:7.3f}M {s['P11_shared']['score_M']:7.3f}M"
        )
