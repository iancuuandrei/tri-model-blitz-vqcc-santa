# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #153 Deliverable 1: Full 64-Shot Bidirectional Kickmix VERIFIED `car5_quad` Price Table
across ALL 8 NEW PARETO ADDRESS COUNTS:
  - Super-orbital B=79: A in {1261 (15/79/27), 1340 (16/79/25,26), 1419 (17/79/24,25), 1498 (18/79/23)}
  - Secondary Pareto  : A in {1294 (14/87/29), 1297 (11/111/39), 1336 (20/63/22), 1381 (15/87/27)}

Covers ALL 7 required loader types x 8 A values = 56 verified circuits (Q <= 128, 0 errors,
0 Z_POW, >= 11 mutation rejections, all .kmb saved in `kmb_price_v153/`):
  1) B0_car5         (0 -> B0, strict + gauged(5), car5_quad, #148 rolling B0 + #152 batched CCZ_IF)
  2) B1_dense_car5   (B0 -> B1, m=30, L=15, planted car5_quad)
  3) L15_m20_car5    (m=20, L=15, planted car5_quad)
  4) L14_m20_car5    (m=20, L=14, planted car5_quad)
  5) L13_m20_car5    (m=20, L=13, planted car5_quad)
  6) L15_m16_car5    (m=16, L=15, planted car5_quad)
  7) L12_m16_car5    (m=16, L=12, planted car5_quad)
"""
from __future__ import annotations

import argparse
import gc
import json
import time
import numpy as np

from guard153 import WORK_DIR, peak_rss_bytes, safe_dump_json, setup_apache_paths, sha256_bytes

setup_apache_paths()
from bench_price_table_140 import make_omitted_pair, make_pure_l15_pair, make_zc_dense_pair
from gl_general_153 import make_car5_quad_rows
from v10_mega_compile_v153 import compile_best_v153_loader
from verify153 import verify_single_kmb

ALL_8_AS = [1261, 1294, 1297, 1336, 1340, 1381, 1419, 1498]
LOADER_KEYS = [
    "B0_car5",
    "B1_dense_car5",
    "L15_m20_car5",
    "L14_m20_car5",
    "L13_m20_car5",
    "L15_m16_car5",
    "L12_m16_car5",
]


def run_for_A(A: int, prefix_budget: int = 40_000_000, deep: bool = False) -> dict:
    tA = time.monotonic()
    kmb_dir = WORK_DIR / "kmb_price_v153"
    kmb_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = WORK_DIR / "price_shards_v153"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shard_dir / f"price_A{A}.json"

    cq = (make_car5_quad_rows(A) << 6).astype(np.uint8)
    zA = np.zeros((A, 5), dtype=np.uint8)
    B0_zc, B1_zc = make_zc_dense_pair(A, 1400)
    B0_c, B1_c = (B0_zc ^ cq).astype(np.uint8), (B1_zc ^ cq).astype(np.uint8)

    specs = [
        ("B0_car5",       zA,   B0_c, "strict"),
        ("B1_dense_car5", B0_c, B1_c, "planted"),
    ]
    for key, L_t, m_t in (
        ("L15_m20_car5", 15, 20),
        ("L14_m20_car5", 14, 20),
        ("L13_m20_car5", 13, 20),
        ("L15_m16_car5", 15, 16),
        ("L12_m16_car5", 12, 16),
    ):
        if L_t == 15:
            p0, p1 = make_pure_l15_pair(A, m=m_t, seed=1400 + 10 * L_t + m_t)
        else:
            p0, p1 = make_omitted_pair(A, m=m_t, L_target=L_t, seed=1400 + 10 * L_t + m_t)
        specs.append((key, (p0 ^ cq).astype(np.uint8), (p1 ^ cq).astype(np.uint8), "planted"))

    ent_A = json.loads(shard_path.read_text(encoding="utf-8")).get("entries", {}) if shard_path.exists() else {}
    print(f"\n=== PRICE TABLE v153: A = {A} (H16={(A+15)//16}, r16={A%16}, H8={(A+7)//8}, r8={A%8}) ===", flush=True)
    for key, prev_w, nxt_w, mode in specs:
        tk = time.monotonic()
        raw, meta, vmode, info = compile_best_v153_loader(
            prev_w, nxt_w,
            mode=mode,
            n_gl11=2,
            seed=153,
            prefix_budget=prefix_budget,
            deep=deep,
            use_rolling_b0=True,
            use_batched_cczif=True,
        )
        ver = verify_single_kmb(raw, prev_w, nxt_w, mode=vmode, salt=f"pt153-{A}-{key}", repeats=16)
        assert ver["verified"] and ver["qubits"] <= 128 and ver["z_pow"] == 0 and ver["mutations_rejected"] >= 11
        kmb_file = kmb_dir / f"A{A}_{key}.kmb"
        kmb_file.write_bytes(raw)

        ent_A[key] = dict(
            exp=float(meta["expected_one_way"]),
            ccx=int(meta["ccx"]),
            ccz=int(meta["ccz_if"]),
            ccz_batched_ks=meta.get("ccz_batched_ks", []),
            stalls=meta.get("stalls", meta.get("evictions", 0)),
            rolling_b0_targets=meta.get("rolling_b0_targets", 0),
            t_regime=meta.get("t_regime", "post_rem1" if meta.get("t_hyperplane") else "full"),
            engine=meta.get("engine", ""),
            plan=meta.get("plan_name", meta.get("t_regime", "")),
            comp=meta.get("components", {}),
            obs=float(ver["observed_mean_one_way"]),
            qubits=int(ver["qubits"]),
            z_pow=int(ver["z_pow"]),
            mutations_rejected=int(ver["mutations_rejected"]),
            kmb=str(kmb_file.relative_to(WORK_DIR)).replace("\\", "/"),
            sha256=sha256_bytes(raw),
            seconds=round(time.monotonic() - tk, 2),
        )
        bks = ent_A[key]["ccz_batched_ks"]
        bks_s = f" bks={bks}" if bks else ""
        print(
            f"  [{A} {key:14s}] exp={ent_A[key]['exp']:6.2f} (ccx={ent_A[key]['ccx']}, ccz={ent_A[key]['ccz']}{bks_s}) "
            f"eng={ent_A[key]['engine']:14s} plan={ent_A[key]['plan']:22s} st={ent_A[key]['stalls']} "
            f"comp={ent_A[key]['comp']} obs={ent_A[key]['obs']:.5f} Q={ent_A[key]['qubits']} "
            f"mut={ent_A[key]['mutations_rejected']} t={ent_A[key]['seconds']}s rss={peak_rss_bytes()/1e6:.1f}MB",
            flush=True,
        )
        gc.collect()
        shard_obj = dict(
            A=A,
            H16=(A + 15) // 16,
            rem16=A % 16,
            H8=(A + 7) // 8,
            rem8=A % 8,
            entries=ent_A,
            elapsed_s=round(time.monotonic() - tA, 2),
            peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
        )
        safe_dump_json(shard_path, shard_obj)

    print(f"  [Saved shard A={A} in {time.monotonic()-tA:.1f}s, peak_rss={peak_rss_bytes()/1e6:.1f}MB]", flush=True)
    return ent_A


def merge_shards(A_list: list[int]) -> dict:
    shard_dir = WORK_DIR / "price_shards_v153"
    entries = {}
    max_rss = 0.0
    total_s = 0.0
    total_circs = 0
    for A in sorted(A_list):
        sp = shard_dir / f"price_A{A}.json"
        if not sp.exists():
            raise FileNotFoundError(f"Missing shard: {sp}")
        sd = json.loads(sp.read_text(encoding="utf-8"))
        entries[str(A)] = sd["entries"]
        max_rss = max(max_rss, float(sd.get("peak_rss_mb", 0.0)))
        total_s += float(sd.get("elapsed_s", 0.0))
        total_circs += len(sd["entries"])

    out = dict(
        compiler="v10_mega_compile_v153",
        carrier_family="car5_quad",
        verification="64-shot bidirectional native Kickmix (repeats=16, Q<=128, 0 errs, 0 Z_POW, >=11 mutation rejections)",
        address_counts=sorted(A_list),
        loader_types=LOADER_KEYS,
        total_verified_circuits=total_circs,
        entries=entries,
        sum_worker_elapsed_s=round(total_s, 2),
        max_worker_peak_rss_mb=round(max_rss, 2),
    )
    out_path = WORK_DIR / "price_table_v153.json"
    safe_dump_json(out_path, out)
    print(f"Merged {total_circs} verified circuits across {len(A_list)} A values -> {out_path} (max worker peak RSS = {max_rss:.2f} MB)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--As", default=",".join(map(str, ALL_8_AS)), help="Comma-separated A values")
    ap.add_argument("--prefix-budget", type=int, default=40_000_000)
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--merge", action="store_true", help="Only merge existing shards into price_table_v153.json")
    args = ap.parse_args()

    A_list = [int(x.strip()) for x in args.As.split(",") if x.strip()]
    if args.merge:
        merge_shards(A_list)
        return
    for A in A_list:
        run_for_A(A, prefix_budget=args.prefix_budget, deep=args.deep)
    if set(A_list) == set(ALL_8_AS):
        merge_shards(ALL_8_AS)


if __name__ == "__main__":
    main()
