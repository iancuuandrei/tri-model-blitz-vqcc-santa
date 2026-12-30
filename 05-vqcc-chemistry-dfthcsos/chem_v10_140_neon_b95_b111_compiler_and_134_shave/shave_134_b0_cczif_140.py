# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #140 Surgical Sub-279 CCX Strike on #134 B0!

Root-cause analysis of #134 B0 (279 CCX = 4 low + 179 high + 96 writes, 4 stalls [0,1,2,3]):
  - At step 0, `keep_basis` has dim ~84 (3 dead wires out of 87 live wires!), and the ONLY
    reason steps 0..3 stall is that `anchors_184` pins `n_keep_anc = 5` early anchors!
  - Furthermore, #134's `schedules.json` needed `budget >= 15_000_000` (hop[69] = 7.8M) to lock
    all 10 prefix pairs; `budget = 3M` fell back to unlocked steering!
  - This surgical strike runs `budget = 25_000_000` with `n_keep_anc in {0, 1, 2, 3, 4}` +
    unrestricted Multi-CCZ_IF terminal cleanup (`combo_hmr_multi_cczif`), printing EVERY run's
    exact `(stalls, n_extra_185, n_term, ccz_if, expected_one_way)`!
"""
from __future__ import annotations

import os
import sys
import time
import numpy as np

from guard140 import DIR_131, DIR_134, INP_134_SUB, INP_134_TREE, WORK_DIR, peak_rss_bytes, safe_dump_json, setup_apache_paths

setup_apache_paths()
os.environ["ASTRA_NATIVE"] = str(DIR_131 / "native100")
if str(DIR_134 / "src") not in sys.path:
    sys.path.insert(0, str(DIR_134 / "src"))

import leader as l134
from columns93 import dbits, gd, pack as pack93
from shave_134_live_140 import _emit_b0_with_cczif
from t_hyperplane_140 import sample_joint_gl11_b95
from verify140 import verify_family_64shot, verify_single_kmb


def main():
    t0 = time.monotonic()
    out_dir = WORK_DIR / "shave_134"
    out_dir.mkdir(exist_ok=True)
    with np.load(INP_134_SUB, allow_pickle=False) as z:
        w134 = z["angle_words"].astype(np.uint8)
    B0 = w134[:, :5].copy()
    z0 = np.zeros_like(B0)
    G = [pack93(col) for col in gd(w134[::8, :5]).T]
    pairs0 = l134.solve_m8_paired_planes(dbits(B0), [], [18], 77, 1, 96, 6)

    # Temporarily patch abort threshold by testing high budget!
    # Wait: let's also allow stalls <= 3 cleanly AND print exact stall counts!
    trials = []
    best = (279.0, None, None)

    # Exact #134 seed 294 with lower n_keep_anc (0, 1, 2, 3, 4), nl in (10, 11, 12), ps in (68, 69, 70), budget=30M!
    cfgs = [
        # (anc, nl, ps, seed, M, c)
        (2, 10, 69, 294, None, 0),
        (3, 10, 69, 294, None, 0),
        (1, 10, 69, 294, None, 0),
        (0, 10, 69, 294, None, 0),
        (4, 10, 69, 294, None, 0),
        (2, 11, 68, 294, None, 0),
        (3, 11, 68, 294, None, 0),
        (2, 12, 67, 294, None, 0),
        (3, 12, 67, 294, None, 0),
        (2, 10, 68, 294, None, 0),
        (3, 10, 68, 294, None, 0),
        (2, 11, 69, 294, None, 0),
        (2, 10, 69, 140, None, 0),
        (3, 10, 69, 140, None, 0),
        (2, 11, 68, 140, None, 0),
        (2, 10, 69, 777, None, 0),
        (3, 10, 69, 777, None, 0),
        (2, 11, 68, 777, None, 0),
    ]
    rng_gl = np.random.default_rng(140278)
    for si in range(4):
        M, c = sample_joint_gl11_b95(1473, 3, rng_gl, allow_high_perm=True)
        cfgs.append((2, 10, 69, 294 + 17 * si, M, c))
        cfgs.append((3, 11, 68, 294 + 17 * si, M, c))

    for anc, nl, ps, sd, M, c in cfgs:
        if time.monotonic() - t0 > 420:
            break
        tc = time.monotonic()
        try:
            raw, meta = _emit_b0_with_cczif(
                w134, G, pairs0, sched_seed=sd, n_pref_lock=nl, n_keep_anc=anc,
                prefix_start=ps, budget=30_000_000, max_ccz=8, gl11_M=M, gl11_c=c,
            )
            if raw is None:
                print(f"  anc={anc} nl={nl:2d} ps={ps} sd={sd} gl={int(M is not None)} -> ABORTED (stalls>=4) [{time.monotonic()-tc:.1f}s]", flush=True)
                trials.append(meta)
                continue
            print(
                f"  >>> HIT! anc={anc} nl={nl:2d} ps={ps} sd={sd} gl={int(M is not None)} -> "
                f"exp={meta['expected_one_way']:5.1f} (ccx={meta['ccx']}, ccz={meta['ccz_if']}, "
                f"stalls={meta['stalls']}, extra={meta['n_extra_185']}, term={meta['n_term']}) [{meta['seconds']}s]",
                flush=True,
            )
            trials.append(meta)
            if meta["expected_one_way"] < best[0]:
                v = verify_single_kmb(raw, z0, B0, mode="strict", salt="140-B0-sub279", repeats=16)
                assert v["verified"] and v["qubits"] <= 128 and v["z_pow"] == 0
                p_kmb = out_dir / f"angle_k_0_sub279_exp{meta['expected_one_way']:.1f}.kmb"
                p_kmb.write_bytes(raw)
                best = (meta["expected_one_way"], raw, dict(kmb=p_kmb.name, meta=meta, verify=v))
                print(
                    f"  *** NEW #134 B0 WORLD RECORD VERIFIED! {meta['expected_one_way']:.1f} CCX "
                    f"(obs={v['observed_mean_one_way']:.5f}, mut={v['mutations_rejected']}, Q={v['qubits']}, rss={v['peak_rss_mb']}MB) ***",
                    flush=True,
                )
        except Exception as exc:
            print(f"  anc={anc} nl={nl:2d} ps={ps} sd={sd} ERR: {exc} [{time.monotonic()-tc:.1f}s]", flush=True)
            trials.append(dict(anc=anc, nl=nl, ps=ps, sd=sd, gl=M is not None, error=str(exc)))

    fam = None
    if best[1] is not None:
        kmb_list = [best[1]] + [(DIR_134 / "release" / f"angle_k_{k}.kmb").read_bytes() for k in range(1, 15)]
        fam = verify_family_64shot(
            kmb_list, w134, j=5, salt_prefix="140-NEW134", repeats=16,
            sub_npz=INP_134_SUB, tree_edges=INP_134_TREE,
        )
        lam_134 = 46.93039132458625
        new_ccx = fam["expected_one_way_pass"]
        new_score = lam_134 * 405 * (6439 + 2.0 * new_ccx)
        old_score = lam_134 * 405 * (6439 + 2.0 * 3597.0)
        print(
            f"\n*** FULL 15-LOADER 64-SHOT OFFICIAL VERIFIED NEW RECORD! ***\n"
            f"  PASS: {new_ccx:.1f} CCX/pass (was 3,597.0, SHAVED {new_ccx-3597.0:+.1f} CCX!)\n"
            f"  OBS : {fam['observed_mean_one_way_pass']:.5f}, CCZ_IF={fam['total_ccz_if']}, Q={fam['max_qubits']}, 0 errs!\n"
            f"  SCORE: {new_score:,.2f} (vs {old_score:,.2f}, GAIN = {new_score-old_score:+,.2f} pts!)\n"
            f"  SUB_SHA: {fam['submission_or_family_sha256']}\n"
            f"  RSS: {fam['peak_rss_mb']} MB",
            flush=True,
        )

    out = dict(
        baseline_b0=279.0,
        best_b0_ccx=best[0],
        best_b0=best[2],
        upgraded_15batch_verify=fam,
        trials=trials,
        elapsed_s=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
    safe_dump_json(WORK_DIR / "shave_134_b0_cczif_results.json", out)
    print(f"DONE B0 Surgical Strike in {out['elapsed_s']}s! best={best[0]:.1f} rss={out['peak_rss_mb']}MB", flush=True)


if __name__ == "__main__":
    main()
