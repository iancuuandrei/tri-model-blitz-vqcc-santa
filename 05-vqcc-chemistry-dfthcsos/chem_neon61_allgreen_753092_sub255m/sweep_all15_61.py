# SPDX-License-Identifier: Apache-2.0
"""Sweep deterministic scheduler parameters across all 15 batches of prepared61.npz
to find the strict minimum-CCX 128-qubit discussion/753092 involution per loader.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np

WS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon61_allgreen_753092_sub255m")
sys.path.insert(0, str(WS))
from compiler61 import compile_batch_61, solve_m8_paired_planes_61

# Exact SpinFreeData_V1 score helper (Target A: Q=405, T_nonloader=6439, lambda_eff=46.9252042469019)
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1


def main():
    t_all = time.time()
    z = np.load(WS / "prepared61.npz", allow_pickle=False)
    aw = np.asarray(z["angle_words"], dtype=np.int64)
    meta = json.loads((WS / "prepared61_meta.json").read_text())
    G_high = [int(x, 16) for x in meta["G_high_hex"]]
    Z_fin = meta["Z_final"]

    winners = []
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

        if k == 0:
            grid = [
                (15, 21, 61),
                (16, 21, 61),
                (17, 21, 61),
                (16, 22, 161),
                (17, 22, 261),
            ]
        else:
            grid = [
                (14, 21, 61),
                (15, 21, 61),
                (16, 21, 61),
                (15, 21, 161),
                (16, 21, 261),
            ]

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
                f"(hi={st['hi']:3d} [min={st['hi_min_exact']:3d}, ovh={st['hi_ovh']:+d}, ex185={st['n_extra_185']}, term={st['n_term']}]) "
                f"hmr={st['hmr']:3d} ({st['elapsed_s']:.1f}s)",
                flush=True,
            )
            if best is None or key < best[0]:
                best = (key, (npl, ls, ss), st)
            # Early stop if we hit absolute algebraic floor (hi_ovh <= 1)!
            if st["hi_ovh"] <= 1:
                break

        # Re-run winner WITH full bidirectional symbolic proof + 21/21 negative mutations!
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
        winners.append(st_w)
        total_ccx += st_w["ccx"]
        total_hi += st_w["hi"]
        total_min += st_w["hi_min_exact"]
        print(
            f">>> WINNER k={k:2d}: CCX={st_w['ccx']:3d} (hi={st_w['hi']:3d}, min={st_w['hi_min_exact']:3d}, ovh={st_w['hi_ovh']:+d}, "
            f"npl={npl_w}, ls={ls_w}, ss={ss_w}) nq={st_w['nq']} mut={st_w['mutations_rejected']}/{st_w['mutations_total']} "
            f"| cum_CCX={total_ccx} ({time.time()-tk:.1f}s)\n",
            flush=True,
        )

    # Exact SpinFreeData_V1 score
    m_new = meta["metrics_new"]
    sfd = SpinFreeData_V1(
        N=76, R=11, B=127, C=37, brot=7, batch_size=5,
        lam=float(m_new["lambda_eff"]),
        T_rot_load=int(total_ccx),
    )
    score = float(sfd.toffolis_total)
    Q = int(sfd.qubits)
    T_walk = int(sfd.toffolis_per_walk_step)
    print("=" * 80)
    print(f"ALL 15 BATCHES COMPLETE in {time.time()-t_all:.1f}s!")
    print(f"  Total CCX/pass = {total_ccx} (vs #59 strict 4,270 -> {total_ccx - 4270:+d} CCX/pass!)")
    print(f"  Total hi = {total_hi} (exact algebraic floor = {total_min}, total ovh = {total_hi - total_min:+d})")
    print(f"  Q = {Q}, T_walk = {T_walk}, EXACT SpinFreeData_V1 SCORE = {score:,.0f} ({score/1e6:.2f}M)")
    print(f"  Delta vs #59 (284.67M) = {(score - 284670000)/1e6:+.2f}M")
    print("=" * 80)

    out = {
        "total_ccx": int(total_ccx),
        "total_hi": int(total_hi),
        "total_hi_min_exact": int(total_min),
        "Q": Q,
        "T_walk": T_walk,
        "exact_score": score,
        "winners": winners,
    }
    (WS / "sweep_all15_results.json").write_text(json.dumps(out, indent=2))
    print(f"Saved {WS / 'sweep_all15_results.json'}")


if __name__ == "__main__":
    main()
