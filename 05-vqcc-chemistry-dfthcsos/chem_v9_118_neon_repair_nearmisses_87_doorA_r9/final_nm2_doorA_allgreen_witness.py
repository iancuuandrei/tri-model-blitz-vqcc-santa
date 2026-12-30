# SPDX-License-Identifier: Apache-2.0
"""Near-Miss 2 (Door A) Final All-Green Witness Builder:
  Runs Iterative Exact-Schur Bit-Flip GF(2) Rank Reduction on original B14 of #106 15_95_29_margin.npz
  with strong offset+1-body polish (w_lam=2.0, gamma_1b=25.0) so e1<=20.0, e2<=20.0, lam_eff<47.0 ALL-GREEN!
  Compiles the deepest ALL-GREEN rank-reduced B14 via #103 dynamic38 + #112 4|7 + 64-shot native Kickmix!
"""
from __future__ import annotations

import json
import time

import numpy as np

from chem_core import (
    SRC_106,
    WS_ROOT,
    check_rss_cap,
    load_table,
    peak_rss_bytes,
    save_physical_npz,
)
from repair_nm2_softleaf_allgreen import compile_103_and_112, run_rank_drops_1b_protected


def main():
    t0 = time.perf_counter()
    print("=== NM2 DOOR A FINAL ALL-GREEN WITNESS ON 15_95_29_margin ORIGINAL B14 ===", flush=True)
    t = load_table(SRC_106 / "exports/15_95_29_margin.npz", is_continuous_105=False)
    q0 = t["angle_words"].copy()
    e0 = t["tree_edges"].copy()
    w0 = t["W"].copy()
    o0 = t["native_o"].copy()

    base_comp = compile_103_and_112(q0[:, 65:70], q0[:, 70:75], "orig_B14_base")

    r_m8 = run_rank_drops_1b_protected("orig_B14_M8", q0, e0, w0, o0, M_split=8, max_drops=8, gamma_1b=25.0)
    qb8, wb8, ob8 = r_m8.pop("best_state")
    comp_m8 = None
    if r_m8["best_green_drop"] > 0:
        r_val = r_m8["best_green_ranks"]["rank_M8"]
        comp_m8 = compile_103_and_112(qb8[:, 65:70], qb8[:, 70:75], f"orig_B14_M8_r{r_val}")
        out_p = WS_ROOT / f"nm2_orig_B14_M8_r{r_val}_ALLGREEN.npz"
        comp_m8["saved_npz"] = str(out_p.resolve())
        comp_m8["npz_sha256"] = save_physical_npz(out_p, qb8, e0, wb8, ob8)

    r_m16 = run_rank_drops_1b_protected("orig_B14_M16", q0, e0, w0, o0, M_split=16, max_drops=8, gamma_1b=25.0)
    qb16, wb16, ob16 = r_m16.pop("best_state")
    comp_m16 = None
    if r_m16["best_green_drop"] > 0:
        r_val = r_m16["best_green_ranks"]["rank_M16"]
        comp_m16 = compile_103_and_112(qb16[:, 65:70], qb16[:, 70:75], f"orig_B14_M16_r{r_val}")
        out_p = WS_ROOT / f"nm2_orig_B14_M16_r{r_val}_ALLGREEN.npz"
        comp_m16["saved_npz"] = str(out_p.resolve())
        comp_m16["npz_sha256"] = save_physical_npz(out_p, qb16, e0, wb16, ob16)

    pk = check_rss_cap(300.0)
    payload = {
        "seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_bytes": peak_rss_bytes(),
        "baseline_orig_B14": base_comp,
        "orig_B14_M8": {**r_m8, "compiled": comp_m8},
        "orig_B14_M16": {**r_m16, "compiled": comp_m16},
    }
    (WS_ROOT / "results_nm2_allgreen.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved results_nm2_allgreen.json in {payload['seconds']}s, peak RSS = {pk:.1f} MB")


if __name__ == "__main__":
    main()
