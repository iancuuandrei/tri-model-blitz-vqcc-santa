# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #153 Deliverable 2: Controlled 64-Shot Verification of:
  (A) `#148` B0 Early-Anchor Rolling Quadratic Protection (`use_rolling_b0=True` vs `False`)
      across A = 1473 (real `#148` lower.npz AND synthetic car5_quad), A = 1498 (18/79/23),
      A = 1501 (15/95/27,29), A = 1340 (16/79/25), and A = 1297 (11/111/39)!
  (B) `#152` Batched `k`-Qubit Shared-Factor `CCZ_IF` Merging (`1 - 2^{-k}`) vs Unbatched `CCZ_IF`
      (`0.5*k`) vs Pure Quadratic Bridges (`1.0*br`) on FULL compiled `A = 1498`, `A = 1501`, and
      `A = 1473` circuits — verified via unmodified `dfthcsos.scoreinfra.circuits.recover_words_from_circuits`
      at 64 shots/address in BOTH directions (`Q <= 128`, `0` errors, `0 Z_POW`, `>= 11` mutation rejections)!
"""
from __future__ import annotations

import gc
import time
import numpy as np

from guard153 import INP_148_SUB, WORK_DIR, peak_rss_bytes, safe_dump_json, setup_apache_paths, sha256_bytes

setup_apache_paths()
from bench_price_table_140 import make_zc_dense_pair
from cache89_153 import compile_cache89_153
from gl_general_153 import make_car5_quad_rows
from verify153 import verify_single_kmb


def run_case(label: str, prev_w: np.ndarray, nxt_w: np.ndarray, kmb_dir, **kw) -> dict:
    t0 = time.monotonic()
    raw, meta, vmode = compile_cache89_153(prev_w, nxt_w, **kw)
    ver = verify_single_kmb(raw, prev_w, nxt_w, mode=vmode, salt=f"d2-{label}", repeats=16)
    assert ver["verified"] and ver["qubits"] <= 128 and ver["z_pow"] == 0 and ver["mutations_rejected"] >= 11
    kmb_p = kmb_dir / f"{label}.kmb"
    kmb_p.write_bytes(raw)
    rec = dict(
        label=label,
        A=int(len(nxt_w)),
        mode=vmode,
        t_regime=meta["t_regime"],
        n_keep_anc=meta["n_keep_anc"],
        rolling_b0_targets=meta["rolling_b0_targets"],
        stalls=meta["stalls"],
        terminal_bridges=meta["terminal_bridges"],
        components=meta["components"],
        ccx=meta["ccx"],
        ccz_if=meta["ccz_if"],
        ccz_batched_ks=meta["ccz_batched_ks"],
        expected_one_way=meta["expected_one_way"],
        observed_mean_one_way=ver["observed_mean_one_way"],
        official_recover_checked=ver["official_recover_checked"],
        qubits=ver["qubits"],
        z_pow=ver["z_pow"],
        mutations_rejected=ver["mutations_rejected"],
        kmb=str(kmb_p.relative_to(WORK_DIR)).replace("\\", "/"),
        sha256=sha256_bytes(raw),
        seconds=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
    print(
        f"  [{label:30s}] exp={rec['expected_one_way']:7.4f} obs={rec['observed_mean_one_way']:.5f} "
        f"(ccx={rec['ccx']}, ccz={rec['ccz_if']}, bks={rec['ccz_batched_ks']}, br={rec['terminal_bridges']}, "
        f"st={rec['stalls']}, anc={rec['n_keep_anc']}, roll={rec['rolling_b0_targets']}) "
        f"Q={rec['qubits']} mut={rec['mutations_rejected']} t={rec['seconds']}s rss={rec['peak_rss_mb']}MB",
        flush=True,
    )
    gc.collect()
    return rec


def main():
    t_all = time.monotonic()
    kmb_dir = WORK_DIR / "kmb_d2_v153"
    kmb_dir.mkdir(parents=True, exist_ok=True)

    results = {"part_a_rolling_b0": [], "part_b_batched_cczif": []}

    # =========================================================================
    # PART A: `#148` B0 Early-Anchor Rolling Quadratic Protection (`roll=True` vs `False`)
    # =========================================================================
    print("=== DELIVERABLE 2A: #148 B0 EARLY-ANCHOR ROLLING QUADRATIC PROTECTION ===", flush=True)
    b0_tables = []

    # 1) Real #148 B0 (A=1473, lower.npz)
    if INP_148_SUB.exists():
        with np.load(INP_148_SUB, allow_pickle=False) as z:
            b0_real148 = z["angle_words"][:, :5].astype(np.uint8)
        b0_tables.append(("A1473_real148_B0", np.zeros_like(b0_real148), b0_real148, 1210))

    # 2) Synthetic car5_quad B0 at A = 1473, 1498, 1501, 1340, 1297
    for A, sd in ((1473, 153), (1498, 153), (1501, 153), (1340, 153), (1297, 153)):
        cq = (make_car5_quad_rows(A) << 6).astype(np.uint8)
        b0z, _ = make_zc_dense_pair(A, 1400)
        b0c = (b0z ^ cq).astype(np.uint8)
        b0_tables.append((f"A{A}_car5q_B0", np.zeros_like(b0c), b0c, sd))

    for tag, zA, b0_w, sd in b0_tables:
        r_no = run_case(
            f"{tag}_anc7_noroll", zA, b0_w, kmb_dir,
            mode="strict", use_t_hyperplane=True, prefix_budget=36_000_000,
            max_gap_lock=26, seed=sd, use_rolling_b0=False, use_batched_cczif=True,
        )
        r_yes = run_case(
            f"{tag}_anc4_roll148", zA, b0_w, kmb_dir,
            mode="strict", use_t_hyperplane=True, prefix_budget=36_000_000,
            max_gap_lock=26, seed=sd, use_rolling_b0=True, use_batched_cczif=True,
        )
        delta_ccx = round(r_yes["expected_one_way"] - r_no["expected_one_way"], 4)
        print(f"    -> [{tag}] Rolling B0 delta: {delta_ccx:+.4f} CCX (noroll={r_no['expected_one_way']:.3f} -> roll={r_yes['expected_one_way']:.3f})", flush=True)
        results["part_a_rolling_b0"].append(dict(
            case=tag, A=int(len(b0_w)),
            noroll=r_no, roll=r_yes,
            delta_expected_ccx=delta_ccx,
            delta_observed_ccx=round(r_yes["observed_mean_one_way"] - r_no["observed_mean_one_way"], 5),
        ))

    # =========================================================================
    # PART B: `#152` Batched `k`-Qubit Shared-Factor `CCZ_IF` (`1 - 2^{-k}`) vs Unbatched vs Pure-Bridge
    #         on A = 1498 (18/79/23), A = 1501 (15/95/27,29), and A = 1473 (B0)
    # =========================================================================
    print("\n=== DELIVERABLE 2B: #152 BATCHED k-QUBIT SHARED-FACTOR CCZ_IF ON A=1498, 1501, 1473 ===", flush=True)
    # Test BOTH:
    #   (i) Natural B0/B1 high-A regime (A=1498, 1501) with standard anc=4 rolling vs anc=7
    #   (ii) Tight-anchor regime (n_keep_anc=2 on B0 at A=1498, 1501, 1473) where terminal cleanup
    #        genuinely triggers non-quadratic erasure -> directly contrasts:
    #          - pure_bridge (max_ccz=0): adds +1..+2 CCX bridges
    #          - unbatched_cczif (max_ccz=8, use_batched_cczif=False): 0.5*k
    #          - batched_cczif (max_ccz=8, use_batched_cczif=True): 1 - 2^{-k}!
    for A in (1498, 1501, 1473):
        cq = (make_car5_quad_rows(A) << 6).astype(np.uint8)
        zA = np.zeros((A, 5), dtype=np.uint8)
        b0z, b1z = make_zc_dense_pair(A, 1400)
        b0c, b1c = (b0z ^ cq).astype(np.uint8), (b1z ^ cq).astype(np.uint8)

        # (i) Tight-anchor B0 (n_keep_anc=2, use_rolling_b0=False) -> forces terminal non-quadratic erasure!
        base_kw = dict(
            mode="strict", use_t_hyperplane=True, prefix_budget=24_000_000,
            max_gap_lock=25, n_keep_anc=2, use_rolling_b0=False, seed=153,
        )
        r_br = run_case(f"A{A}_B0_anc2_bridge0ccz", zA, b0c, kmb_dir, max_ccz=0, use_batched_cczif=False, **base_kw)
        r_unb = run_case(f"A{A}_B0_anc2_unbatched", zA, b0c, kmb_dir, max_ccz=8, use_batched_cczif=False, **base_kw)
        r_bat = run_case(f"A{A}_B0_anc2_batched", zA, b0c, kmb_dir, max_ccz=8, use_batched_cczif=True, **base_kw)
        print(
            f"    -> [A={A} B0 tight-anc2] bridge={r_br['expected_one_way']:.4f} | "
            f"unbatched={r_unb['expected_one_way']:.4f} (obs {r_unb['observed_mean_one_way']:.5f}) | "
            f"batched={r_bat['expected_one_way']:.4f} (obs {r_bat['observed_mean_one_way']:.5f}, bks={r_bat['ccz_batched_ks']}) | "
            f"gain vs bridge={r_bat['expected_one_way']-r_br['expected_one_way']:+.4f}, "
            f"vs unbatched={r_bat['expected_one_way']-r_unb['expected_one_way']:+.4f}",
            flush=True,
        )
        results["part_b_batched_cczif"].append(dict(
            case=f"A{A}_B0_tight_anc2",
            A=A,
            bridge=r_br,
            unbatched=r_unb,
            batched=r_bat,
            delta_batched_vs_bridge=round(r_bat["expected_one_way"] - r_br["expected_one_way"], 5),
            delta_batched_vs_unbatched=round(r_bat["expected_one_way"] - r_unb["expected_one_way"], 5),
            delta_obs_batched_vs_unbatched=round(r_bat["observed_mean_one_way"] - r_unb["observed_mean_one_way"], 5),
        ))

        # (ii) High-A B1 dense with tight anc=2 (shows car5_quad cliff vs batched CCZ_IF!) on A=1498 and A=1501
        if A in (1498, 1501):
            kw_b1 = dict(
                mode="planted", use_t_hyperplane=True, prefix_budget=24_000_000,
                max_gap_lock=26, n_keep_anc=2, use_rolling_b0=False, seed=153,
            )
            r1_br = run_case(f"A{A}_B1_anc2_bridge0ccz", b0c, b1c, kmb_dir, max_ccz=0, use_batched_cczif=False, **kw_b1)
            r1_unb = run_case(f"A{A}_B1_anc2_unbatched", b0c, b1c, kmb_dir, max_ccz=8, use_batched_cczif=False, **kw_b1)
            r1_bat = run_case(f"A{A}_B1_anc2_batched", b0c, b1c, kmb_dir, max_ccz=8, use_batched_cczif=True, **kw_b1)
            results["part_b_batched_cczif"].append(dict(
                case=f"A{A}_B1_tight_anc2",
                A=A,
                bridge=r1_br,
                unbatched=r1_unb,
                batched=r1_bat,
                delta_batched_vs_bridge=round(r1_bat["expected_one_way"] - r1_br["expected_one_way"], 5),
                delta_batched_vs_unbatched=round(r1_bat["expected_one_way"] - r1_unb["expected_one_way"], 5),
                delta_obs_batched_vs_unbatched=round(r1_bat["observed_mean_one_way"] - r1_unb["observed_mean_one_way"], 5),
            ))

    results["elapsed_s"] = round(time.monotonic() - t_all, 2)
    results["peak_rss_mb"] = round(peak_rss_bytes() / 1e6, 2)
    safe_dump_json(WORK_DIR / "d2_batched_cczif_b0_results.json", results)
    print(f"\n=== DELIVERABLE 2 COMPLETE in {results['elapsed_s']}s, Peak RSS = {results['peak_rss_mb']} MB ===", flush=True)


if __name__ == "__main__":
    main()
