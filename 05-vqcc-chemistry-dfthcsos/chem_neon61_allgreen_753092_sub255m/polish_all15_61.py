# SPDX-License-Identifier: Apache-2.0
"""Polish sweep testing lower n_pref_lock (11..14) + multi-seed against the 4,096 CCX/pass baseline."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np

WS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon61_allgreen_753092_sub255m")
sys.path.insert(0, str(WS))
from compiler61 import compile_batch_61, solve_m8_paired_planes_61

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
KEEP_BITS = 10

# Already-verified baseline winners from sweep_all15_61 (total = 4,096 CCX/pass)
BASE_WINNERS = [
    (15, 21, 61, 284),   # k=0
    (14, 21, 61, 270),   # k=1
    (14, 21, 61, 271),   # k=2
    (14, 21, 61, 272),   # k=3
    (14, 21, 61, 275),   # k=4
    (16, 21, 61, 267),   # k=5
    (15, 21, 61, 272),   # k=6
    (15, 21, 161, 275),  # k=7
    (14, 21, 61, 275),   # k=8
    (15, 21, 61, 270),   # k=9
    (15, 21, 61, 272),   # k=10
    (15, 21, 61, 273),   # k=11
    (14, 21, 61, 271),   # k=12
    (14, 21, 61, 274),   # k=13
    (14, 21, 61, 275),   # k=14
]


def main():
    t_all = time.time()
    z = np.load(WS / "prepared61.npz", allow_pickle=False)
    aw = np.asarray(z["angle_words"], dtype=np.int64)
    meta = json.loads((WS / "prepared61_meta.json").read_text())
    G_high = [int(x, 16) for x in meta["G_high_hex"]]
    Z_fin = meta["Z_final"]

    final_winners = []
    total_ccx = 0
    total_hi = 0
    total_min = 0

    for k in range(15):
        tk = time.time()
        next_J = aw[:, k * 5 : (k + 1) * 5].astype(np.int64)
        prev_J = np.zeros_like(next_J) if k == 0 else aw[:, (k - 1) * 5 : k * 5].astype(np.int64)
        D_J = prev_J ^ next_J
        D_act = np.stack([(D_J[:, j] >> b) & 1 for j in range(5) for b in range(6)], axis=1).astype(np.uint8)
        pairs_cached = solve_m8_paired_planes_61(D_act, Z_fin[k], [18], seed=61 + 7919 * k, n_threads=8)

        b_npl, b_ls, b_ss, b_ccx = BASE_WINNERS[k]
        if k == 0:
            grid = [
                (12, 21, 61),
                (13, 21, 61),
                (14, 21, 61),
                (13, 21, 161),
                (14, 21, 161),
            ]
        elif k == 5:
            # k=5 already hit 267 (ovh=+3) at npl=16; check 15..17 with extra seeds!
            grid = [
                (16, 21, 61),
                (15, 22, 61),
                (16, 22, 161),
            ]
        else:
            grid = [
                (12, 21, 61),
                (13, 21, 61),
                (13, 21, 161),
                (14, 21, 161),
            ]
        # Always include baseline if not already in grid
        if (b_npl, b_ls, b_ss) not in grid:
            grid.append((b_npl, b_ls, b_ss))

        best = None
        for npl, ls, ss in grid:
            raw, st = compile_batch_61(
                aw, k, G_high, Z_fin[k],
                d_target_list=[18], seed=61, n_threads=8,
                lock_slack=ls, n_pref_lock_override=npl, sched_seed=ss,
                pairs_cached=pairs_cached, verify=False,
            )
            key = (st["ccx"], st["hmr"], st["n_gates"])
            print(
                f"  k={k:2d} (npl={npl}, ls={ls}, ss={ss:3d}): CCX={st['ccx']:3d} "
                f"(hi={st['hi']:3d} [min={st['hi_min_exact']:3d}, ovh={st['hi_ovh']:+d}, ex185={st['n_extra_185']}]) ({st['elapsed_s']:.1f}s)",
                flush=True,
            )
            if best is None or key < best[0]:
                best = (key, (npl, ls, ss), st)
            if st["hi_ovh"] <= 1:
                break

        npl_w, ls_w, ss_w = best[1]
        raw_w, st_w = compile_batch_61(
            aw, k, G_high, Z_fin[k],
            d_target_list=[18], seed=61, n_threads=8,
            lock_slack=ls_w, n_pref_lock_override=npl_w, sched_seed=ss_w,
            pairs_cached=pairs_cached, verify=True,
        )
        assert st_w["ccx"] == best[2]["ccx"]
        st_w["pair_seed"] = 61
        st_w["n_pref_lock"] = npl_w
        st_w["lock_slack"] = ls_w
        st_w["sched_seed"] = ss_w
        final_winners.append(st_w)
        total_ccx += st_w["ccx"]
        total_hi += st_w["hi"]
        total_min += st_w["hi_min_exact"]
        delta_b = st_w["ccx"] - b_ccx
        print(
            f">>> FINAL k={k:2d}: CCX={st_w['ccx']:3d} (delta={delta_b:+d}, hi={st_w['hi']:3d}, min={st_w['hi_min_exact']:3d}, ovh={st_w['hi_ovh']:+d}, "
            f"npl={npl_w}, ls={ls_w}, ss={ss_w}) nq={st_w['nq']} mut={st_w['mutations_rejected']}/{st_w['mutations_total']} | cum={total_ccx} ({time.time()-tk:.1f}s)\n",
            flush=True,
        )

    sf = SpinFreeData_V1(R=11, B=127, C=37, N=76, chi=KEEP_BITS, beta=7)
    t_non = sf.outer_state_prep() + sf.inner_state_prep() + sf.givens_rotations()
    q_out = sf.outer_state_prep_qubit_cost()
    q_in = sf.inner_state_prep_qubit_cost()
    Q = q_out["persistent"] + q_in["persistent"] + 35 + max(max(q_out["temporary"], q_in["temporary"]), 128 - 11 - 35)
    lam = float(meta["metrics_new"]["lambda_eff"])
    T_walk = t_non + 2 * total_ccx
    score = lam * Q * T_walk
    print("=" * 80)
    print(f"POLISH SWEEP COMPLETE in {time.time()-t_all:.1f}s!")
    print(f"  Total CCX/pass = {total_ccx} (vs #59 4,270 -> {total_ccx - 4270:+d} CCX/pass!)")
    print(f"  Total hi = {total_hi} (exact floor = {total_min}, total ovh = {total_hi - total_min:+d})")
    print(f"  Q = {Q}, T_non = {t_non}, T_walk = {T_walk}, EXACT SCORE = {score:,.0f} ({score/1e6:.2f}M)")
    print(f"  Delta vs #59 (284.67M) = {(score - 284671488)/1e6:+.2f}M")
    print("=" * 80)

    out = {
        "total_ccx": int(total_ccx),
        "total_hi": int(total_hi),
        "total_hi_min_exact": int(total_min),
        "Q": int(Q),
        "T_nonloader": int(t_non),
        "T_walk": int(T_walk),
        "exact_score": float(score),
        "winners": final_winners,
    }
    (WS / "polish_all15_results.json").write_text(json.dumps(out, indent=2))
    print(f"Saved {WS / 'polish_all15_results.json'}")


if __name__ == "__main__":
    main()
