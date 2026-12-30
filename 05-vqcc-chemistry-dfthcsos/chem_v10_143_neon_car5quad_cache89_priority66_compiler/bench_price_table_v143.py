# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #143 Deliverable 2: Full 64-Shot Verified `car5` / `car5_quad` Price Table
across ALL FIVE B=95 / B=111 / B=127 Address Counts (`A in {1311, 1406, 1408, 1473, 1501}`)!

Covers ALL 9 required loader types (5 x 9 = 45 circuits, 100% 64-shot bidirectional native Kickmix
verified, Q <= 128, 0 errors, 0 Z_POW, mutation rejection, all .kmb saved to `kmb_price_v143/`):
  1) B0_car5         (0 -> B0, strict + gauged(5), car5_quad)
  2) B1_dense_car5   (B0 -> B1, m=30, L=15, planted car5_quad)
  3) L15_m20_car5    (m=20, L=15, planted car5_quad)
  4) L15_m16_car5    (m=16, L=15, planted car5_quad)
  5) L14_m20_car5    (m=20, L=14, planted car5_quad)
  6) L14_m16_car5    (m=16, L=14, planted car5_quad)
  7) L13_m20_car5    (m=20, L=13, planted car5_quad)
  8) L13_m16_car5    (m=16, L=13, planted car5_quad)
  9) L12_m16_car5    (m=16, L=12, planted car5_quad)
"""
from __future__ import annotations

import argparse
import gc
import json
import time
import numpy as np

from guard143 import WORK_DIR, peak_rss_bytes, safe_dump_json, setup_apache_paths, sha256_bytes

setup_apache_paths()
from bench_price_table_140 import make_omitted_pair, make_pure_l15_pair, make_zc_dense_pair
from car5_quad_143 import make_car5_quad_rows
from v10_mega_compile_v143 import compile_best_v143_loader
from verify143 import verify_single_kmb

REF_140_PATH = (
    WORK_DIR.parent
    / "chem_v10_140_neon_b95_b111_compiler_and_134_shave"
    / "price_table_car5_bonus.json"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--As", default="1311,1406,1408,1473,1501", help="Comma-separated A values")
    ap.add_argument("--prefix-budget", type=int, default=40_000_000)
    ap.add_argument("--deep", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    A_list = [int(x.strip()) for x in args.As.split(",") if x.strip()]
    kmb_dir = WORK_DIR / "kmb_price_v143"
    kmb_dir.mkdir(parents=True, exist_ok=True)
    out_path = WORK_DIR / "price_table_v143.json"

    ref140 = json.loads(REF_140_PATH.read_text(encoding="utf-8")) if REF_140_PATH.exists() else {}
    table = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"entries": {}}
    entries = table.get("entries", {})

    for A in A_list:
        tA = time.monotonic()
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
            ("L15_m16_car5", 15, 16),
            ("L14_m20_car5", 14, 20),
            ("L14_m16_car5", 14, 16),
            ("L13_m20_car5", 13, 20),
            ("L13_m16_car5", 13, 16),
            ("L12_m16_car5", 12, 16),
        ):
            if L_t == 15:
                p0, p1 = make_pure_l15_pair(A, m=m_t, seed=1400 + 10 * L_t + m_t)
            else:
                p0, p1 = make_omitted_pair(A, m=m_t, L_target=L_t, seed=1400 + 10 * L_t + m_t)
            specs.append((key, (p0 ^ cq).astype(np.uint8), (p1 ^ cq).astype(np.uint8), "planted"))

        ent_A = entries.get(str(A), {})
        print(f"\n=== PRICE TABLE v143: A = {A} (car5_quad, 64-shot verified) ===", flush=True)
        for key, prev_w, nxt_w, mode in specs:
            tk = time.monotonic()
            raw, meta, vmode, info = compile_best_v143_loader(
                prev_w, nxt_w,
                mode=mode,
                n_gl11=2,
                seed=143,
                prefix_budget=args.prefix_budget,
                deep=args.deep,
            )
            ver = verify_single_kmb(raw, prev_w, nxt_w, mode=vmode, salt=f"pt143-{A}-{key}", repeats=16)
            assert ver["verified"] and ver["qubits"] <= 128 and ver["z_pow"] == 0
            kmb_file = kmb_dir / f"A{A}_{key}.kmb"
            kmb_file.write_bytes(raw)

            r140 = ref140.get(str(A), {}).get(key, {}).get("exp")
            delta_s = f" (vs #140 {r140:.1f}: {meta['expected_one_way'] - r140:+.1f})" if r140 is not None else ""
            ent_A[key] = dict(
                exp=float(meta["expected_one_way"]),
                ccx=int(meta["ccx"]),
                ccz=int(meta["ccz_if"]),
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
                ref_140_exp=r140,
            )
            print(
                f"  [{A} {key:14s}] exp={meta['expected_one_way']:5.1f}{delta_s:22s} "
                f"eng={meta['engine']:14s} comp={meta.get('components',{})} "
                f"obs={ver['observed_mean_one_way']:.5f} Q={ver['qubits']} mut={ver['mutations_rejected']} "
                f"t={ent_A[key]['seconds']}s rss={peak_rss_bytes()/1e6:.1f}MB",
                flush=True,
            )
            gc.collect()

        entries[str(A)] = ent_A
        table = dict(
            carrier_family="car5_quad",
            verification="64-shot bidirectional native Kickmix (repeats=16, Q<=128, 0 errs, 0 Z_POW, mutation rejection)",
            entries=entries,
            elapsed_s=round(time.monotonic() - t0, 2),
            peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
        )
        safe_dump_json(out_path, table)
        print(f"  [Saved A={A} in {time.monotonic()-tA:.1f}s, peak_rss={table['peak_rss_mb']}MB]", flush=True)

    print(f"\n=== ALL {len(A_list)} A VALUES VERIFIED & SAVED TO {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
