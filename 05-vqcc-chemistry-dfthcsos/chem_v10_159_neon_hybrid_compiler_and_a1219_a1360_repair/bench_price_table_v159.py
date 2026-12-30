# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #159 Deliverable 1: 64-Shot Verified `car5_quad` Price Tables for:
  1) Missing core `A = 1,219` (`9/127/48`) and `A = 1,360` (`12/107/34`):
     ALL 7 core loader types via `#153` `v10_mega_compile_v153.compile_best_v153_loader` (read-only):
       B0_car5, B1_dense_car5, L15_m20_car5, L14_m20_car5, L13_m20_car5, L15_m16_car5, L12_m16_car5
  2) Soft-Leaders `m22/m24/m26` (`L15_m22_car5`, `L15_m24_car5`, `L15_m26_car5`,
     plus `L12_m22_car5`, `L12_m24_car5`, `L12_m26_car5`) on `A = 1,219` and `A = 1,360`
     via `v10_hybrid_compile_v159.compile_best_hybrid_loader_v159`!
  3) Missing `#156`-style Planted Pure-High (`shared`: `planted_L15_m20`, `planted_L15_m16`,
     `planted_L15_m14`, `planted_L12_m16`) on `A in {1297, 1360, 1381, 1498}` (racing `#156`
     `engine47_v10` vs `#153` `priority66_153`!) so `score_matrix_job04db_v159.json` is 100%
     64-shot VERIFIED across ALL job_04db + 18/79/24 + 15/87/27 shapes!

100% CPU-Only, Single-Threaded, <= 220 MB working set / <= 240 MB Peak RSS, Clean-Room Apache-2.0.
"""
from __future__ import annotations

import argparse
import gc
import json
import time

import numpy as np

import guard159 as g

g.setup_apache_paths()
from bench_price_table_140 import make_omitted_pair, make_pure_l15_pair, make_zc_dense_pair
from gl_general_153 import make_car5_quad_rows
from v10_hybrid_compile_v159 import compile_best_hybrid_loader_v159
from v10_mega_compile_v153 import compile_best_v153_loader
from verify153 import verify_single_kmb

CORE_7_KEYS = [
    "B0_car5",
    "B1_dense_car5",
    "L15_m20_car5",
    "L14_m20_car5",
    "L13_m20_car5",
    "L15_m16_car5",
    "L12_m16_car5",
]
SOFT_KEYS = [
    "L15_m26_car5",
    "L15_m24_car5",
    "L15_m22_car5",
    "L12_m26_car5",
    "L12_m24_car5",
    "L12_m22_car5",
]
PLANTED_4_KEYS = [
    "planted_L15_m20",
    "planted_L15_m16",
    "planted_L15_m14",
    "planted_L12_m16",
]


def make_planted_purehigh_fixture(A: int, L: int, m: int, independent: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Exact `#156/emit.py` deterministic planted pure-high `car5_quad` fixture generator."""
    rng = np.random.default_rng(A * 10000 + L * 100 + m)
    h = np.arange(A) // 16
    car = make_car5_quad_rows(A).astype(np.uint8)
    p = (30 - m + 4 - np.arange(5)) // 5
    mask = ((1 << p) - 1).astype(np.uint8)

    def high():
        return (rng.integers(64, size=(h[-1] + 1, 5), dtype=np.uint8)[h] & mask).astype(np.uint8)

    def endpoint(H_mat):
        a = ((rng.integers(64, size=(A, 5), dtype=np.uint8) & (~mask & 0xFF)) | H_mat).astype(np.uint8)
        return (a | (((a >> 5) ^ car) << 6)).astype(np.uint8)

    H0 = high()
    x = endpoint(H0)
    y = endpoint(high() if independent else H0)
    if L == 12:
        d = (x ^ y).astype(np.uint8)
        for i in (9, 11, 13):
            ix = np.array([j for j in range(i) if (i & j) == j], dtype=np.int64)
            for z in range(i, A, 16):
                d[z] = np.bitwise_xor.reduce(d[z - i + ix], axis=0)
        y = (x ^ d).astype(np.uint8)
    return x, y


def _verify_and_record(
    A: int,
    key: str,
    prev_w: np.ndarray,
    nxt_w: np.ndarray,
    raw: bytes,
    meta: dict,
    vmode: str,
    tk: float,
) -> dict:
    ver = verify_single_kmb(raw, prev_w, nxt_w, mode=vmode, salt=f"pt159-{A}-{key}", repeats=16)
    assert (
        ver["verified"]
        and ver["qubits"] <= 128
        and ver["z_pow"] == 0
        and ver["mutations_rejected"] >= 11
        and ver["word_errors"] == 0
        and ver["phase_errors"] == 0
        and ver["selection_errors"] == 0
        and ver["scratch_errors"] == 0
    ), f"Verification failed on A={A} {key}: {ver}"

    kmb_dir = g.WORK_DIR / "kmb_price_v159"
    kmb_dir.mkdir(parents=True, exist_ok=True)
    kmb_file = kmb_dir / f"A{A}_{key}.kmb"
    kmb_file.write_bytes(raw)

    rec = dict(
        status="VERIFIED",
        exp=float(meta["expected_one_way"]),
        ccx=int(meta["ccx"]),
        ccz=int(meta.get("ccz_if", 0)),
        ccz_batched_ks=meta.get("ccz_batched_ks", []),
        stalls=meta.get("stalls", meta.get("evictions", 0)),
        n_planted_high=int(meta.get("n_planted_high", meta.get("detected_structure", {}).get("n_planted_high", 0))),
        t_regime=meta.get("t_regime", "post_rem1" if meta.get("t_hyperplane") else "full"),
        engine=meta.get("engine", ""),
        plan=meta.get("plan_name", meta.get("t_regime", "")),
        comp=meta.get("components", {}),
        obs=float(ver["observed_mean_one_way"]),
        qubits=int(ver["qubits"]),
        z_pow=int(ver["z_pow"]),
        mutations_rejected=int(ver["mutations_rejected"]),
        shots_per_addr_per_dir=int(ver["shots_per_addr_per_dir"]),
        kmb=str(kmb_file.relative_to(g.WORK_DIR)).replace("\\", "/"),
        sha256=g.sha256_bytes(raw),
        seconds=round(time.monotonic() - tk, 2),
        peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
    )
    print(
        f"  [{A} {key:16s}] exp={rec['exp']:6.2f} (ccx={rec['ccx']}, ccz={rec['ccz']}) "
        f"eng={rec['engine']:17s} ph={rec['n_planted_high']:2d} st={rec['stalls']} "
        f"obs={rec['obs']:.5f} Q={rec['qubits']} mut={rec['mutations_rejected']} "
        f"t={rec['seconds']}s rss={rec['peak_rss_mb']}MB",
        flush=True,
    )
    return rec


def run_core_and_soft(A: int, *, include_soft: bool = True, include_planted: bool = False, prefix_budget: int = 36_000_000, deep: bool = False) -> dict:
    tA = time.monotonic()
    shard_dir = g.WORK_DIR / "price_shards_v159"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shard_dir / f"price_A{A}.json"
    ent_A = json.loads(shard_path.read_text(encoding="utf-8")).get("entries", {}) if shard_path.exists() else {}

    cq = (make_car5_quad_rows(A) << 6).astype(np.uint8)
    zA = np.zeros((A, 5), dtype=np.uint8)
    B0_zc, B1_zc = make_zc_dense_pair(A, 1400)
    B0_c, B1_c = (B0_zc ^ cq).astype(np.uint8), (B1_zc ^ cq).astype(np.uint8)

    print(f"\n=== PRICE TABLE v159: A = {A} (H16={(A+15)//16}, r16={A%16}, H8={(A+7)//8}, r8={A%8}) ===", flush=True)

    # 1) Core 7 loader types via #153 `v10_mega_compile_v153.py` (read-only!)
    if A in (1219, 1360):
        core_specs = [
            ("B0_car5", zA, B0_c, "strict"),
            ("B1_dense_car5", B0_c, B1_c, "planted"),
        ]
        for key, L_t, m_t in (
            ("L15_m20_car5", 15, 20),
            ("L14_m20_car5", 14, 20),
            ("L13_m20_car5", 13, 20),
            ("L15_m16_car5", 15, 16),
            ("L12_m16_car5", 12, 16),
        ):
            p0, p1 = make_pure_l15_pair(A, m=m_t, seed=1400 + 10 * L_t + m_t) if L_t == 15 else make_omitted_pair(A, m=m_t, L_target=L_t, seed=1400 + 10 * L_t + m_t)
            core_specs.append((key, (p0 ^ cq).astype(np.uint8), (p1 ^ cq).astype(np.uint8), "planted"))

        for key, prev_w, nxt_w, mode in core_specs:
            if key in ent_A and (g.WORK_DIR / ent_A[key]["kmb"]).exists():
                print(f"  [{A} {key:16s}] CACHED exp={ent_A[key]['exp']}", flush=True)
                continue
            tk = time.monotonic()
            raw, meta, vmode, _ = compile_best_v153_loader(
                prev_w, nxt_w,
                mode=mode, n_gl11=2, seed=153,
                prefix_budget=prefix_budget, deep=deep,
                use_rolling_b0=True, use_batched_cczif=True,
            )
            ent_A[key] = _verify_and_record(A, key, prev_w, nxt_w, raw, meta, vmode, tk)
            gc.collect()
            _save_shard(shard_path, A, ent_A, tA)

    # 2) Soft-Leaders m22/m24/m26 (L15 and L12) via unified hybrid compiler (#150+#153)
    if include_soft and A in (1219, 1360):
        for key, L_t, m_t in (
            ("L15_m26_car5", 15, 26),
            ("L15_m24_car5", 15, 24),
            ("L15_m22_car5", 15, 22),
            ("L12_m26_car5", 12, 26),
            ("L12_m24_car5", 12, 24),
            ("L12_m22_car5", 12, 22),
        ):
            if key in ent_A and (g.WORK_DIR / ent_A[key]["kmb"]).exists():
                print(f"  [{A} {key:16s}] CACHED exp={ent_A[key]['exp']}", flush=True)
                continue
            p0, p1 = make_pure_l15_pair(A, m=m_t, seed=1400 + 10 * L_t + m_t) if L_t == 15 else make_omitted_pair(A, m=m_t, L_target=L_t, seed=1400 + 10 * L_t + m_t)
            prev_w, nxt_w = (p0 ^ cq).astype(np.uint8), (p1 ^ cq).astype(np.uint8)
            tk = time.monotonic()
            raw, meta, vmode, _ = compile_best_hybrid_loader_v159(
                prev_w, nxt_w, mode="planted", n_gl11=1, seed=159,
                prefix_budget=16_000_000, fast=False, deep=False,
            )
            ent_A[key] = _verify_and_record(A, key, prev_w, nxt_w, raw, meta, vmode, tk)
            gc.collect()
            _save_shard(shard_path, A, ent_A, tA)

    # 3) Planted Pure-High (`shared`: L15_m20, L15_m16, L15_m14, L12_m16) via hybrid compiler (#156 vs #153)
    if include_planted:
        for key, L_t, m_t in (
            ("planted_L15_m20", 15, 20),
            ("planted_L15_m16", 15, 16),
            ("planted_L15_m14", 15, 14),
            ("planted_L12_m16", 12, 16),
        ):
            if key in ent_A and (g.WORK_DIR / ent_A[key]["kmb"]).exists():
                print(f"  [{A} {key:16s}] CACHED exp={ent_A[key]['exp']}", flush=True)
                continue
            prev_w, nxt_w = make_planted_purehigh_fixture(A, L_t, m_t, independent=False)
            tk = time.monotonic()
            raw, meta, vmode, info = compile_best_hybrid_loader_v159(
                prev_w, nxt_w, mode="planted", n_gl11=1, seed=159, fast=True,
            )
            assert info["n_planted_high"] == 35 - m_t, f"Expected ph={35-m_t}, got {info['n_planted_high']}"
            ent_A[key] = _verify_and_record(A, key, prev_w, nxt_w, raw, meta, vmode, tk)
            gc.collect()
            _save_shard(shard_path, A, ent_A, tA)

    _save_shard(shard_path, A, ent_A, tA)
    return ent_A


def _save_shard(shard_path, A: int, ent_A: dict, tA: float) -> None:
    g.safe_dump_json(
        shard_path,
        dict(
            A=A,
            H16=(A + 15) // 16,
            rem16=A % 16,
            H8=(A + 7) // 8,
            rem8=A % 8,
            entries=ent_A,
            elapsed_s=round(time.monotonic() - tA, 2),
            peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
        ),
    )


def merge_all_shards(A_list: list[int]) -> dict:
    shard_dir = g.WORK_DIR / "price_shards_v159"
    entries = {}
    max_rss = 0.0
    total_circs = 0
    for A in sorted(A_list):
        sp = shard_dir / f"price_A{A}.json"
        if not sp.exists():
            continue
        sd = json.loads(sp.read_text(encoding="utf-8"))
        entries[str(A)] = sd["entries"]
        max_rss = max(max_rss, float(sd.get("peak_rss_mb", 0.0)))
        total_circs += len(sd["entries"])

    out = dict(
        status="VERIFIED",
        compiler="v10_mega_compile_v153 (core 7) + v10_hybrid_compile_v159 (soft-leaders + planted pure-high)",
        carrier_family="car5_quad",
        verification="64-shot bidirectional native Kickmix (repeats=16, Q<=128, 0 errs, 0 Z_POW, >=11 mutation rejections)",
        address_counts=sorted(int(k) for k in entries),
        core_loader_types=CORE_7_KEYS,
        soft_leader_types=SOFT_KEYS,
        planted_purehigh_types=PLANTED_4_KEYS,
        total_verified_circuits=total_circs,
        entries=entries,
        max_worker_peak_rss_mb=round(max_rss, 2),
    )
    out_path = g.WORK_DIR / "price_table_a1219_a1360_v159.json"
    g.safe_dump_json(out_path, out)
    print(f"Merged {total_circs} 64-shot VERIFIED circuits -> {out_path} (max peak RSS = {max_rss:.2f} MB)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--As", default="1219,1360", help="Comma-separated A values for core/soft")
    ap.add_argument("--planted-As", default="1297,1360,1381,1498", help="Comma-separated A values for planted pure-high")
    ap.add_argument("--no-soft", action="store_true")
    ap.add_argument("--no-planted", action="store_true")
    ap.add_argument("--prefix-budget", type=int, default=36_000_000)
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    core_As = [int(x) for x in args.As.split(",") if x.strip()]
    pl_As = [] if args.no_planted else [int(x) for x in args.planted_As.split(",") if x.strip()]
    all_As = sorted(set(core_As) | set(pl_As))

    if args.merge:
        merge_all_shards(all_As)
        return

    for A in all_As:
        run_core_and_soft(
            A,
            include_soft=(not args.no_soft and A in core_As),
            include_planted=(A in pl_As),
            prefix_budget=args.prefix_budget,
            deep=args.deep,
        )
    merge_all_shards(all_As)


if __name__ == "__main__":
    main()
