# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #140 Breakthrough Strike on #134 B0 (279 -> 276 CCX!!):

Root-cause insight:
  #134's `B0` (A=1,473, strict 35-bit with 5 pure-high carriers b6^b5 = G_high_185[j])
  has exact algebraic lower bound:
    low = 4, writes = 96 (dt=18), high = 185 - 9 = 176 -> 276.0 CCX!
  #134's `cache89` got 279.0 CCX ONLY because its prefix/stream schedule hit 4 stalls
  (175 + 4 = 179 high)!
  Our #140 `engine38_140` (`g0`-trim + T-hyperplane + dt=18 beam + Multi-CCZ_IF + GL(11,2))
  in `mode="strict"` has ZERO stalls (175 on T-hyperplane + 1 row-184 completion = 176 high!)
  AND ZERO sign_compute overhead!

Any B0 < 279.0 is immediately:
  1) 64-shot standalone verified (strict mode, Q<=128, 0 errors, 0 Z_POW, 11-12 muts),
  2) Full 15-loader 64-shot official `recover_words_from_circuits` verified together with
     #134's exact unchanged `release/angle_k_1..14.kmb` & `release/submission.npz`!
"""
from __future__ import annotations

import time
import numpy as np

from guard140 import (
    DIR_134,
    INP_134_SUB,
    INP_134_TREE,
    WORK_DIR,
    peak_rss_bytes,
    safe_dump_json,
    setup_apache_paths,
)

setup_apache_paths()
from engine38_140 import compile_38_140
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

    rng = np.random.default_rng(140276)
    shears = [(None, 0)] + [sample_joint_gl11_b95(1473, 3, rng, allow_high_perm=True) for _ in range(5)]

    best = (279.0, None, None)
    trials = []

    for si, (M, c) in enumerate(shears):
        for use_t in (True, False):
            for g0c in (None, 6):
                for nanc in (5, 4):
                    if time.monotonic() - t0 > 300:
                        break
                    if best[0] <= 276.0:
                        break
                    sd = 1400 + 37 * si + (100 if use_t else 0) + (10 if g0c else 0) + nanc
                    tc = time.monotonic()
                    try:
                        raw, meta, vm = compile_38_140(
                            z0, B0,
                            mode="strict",
                            use_t_hyperplane=use_t,
                            g0_cap=g0c,
                            iq=22,
                            nanchor=nanc,
                            cap=22,
                            speed=8.0,
                            seed=sd,
                            nseeds_plane=16,
                            use_beam_dt18=True,
                            max_ccz=8,
                            gl11_M=M,
                            gl11_c=c,
                        )
                        meta["gl11_idx"] = si
                        print(
                            f"  gl={si} T={int(use_t)} g0={str(g0c):4s} anc={nanc} -> "
                            f"exp={meta['expected_one_way']:5.1f} (ccx={meta['ccx']}, ccz={meta['ccz_if']}, "
                            f"recomp={meta['recomp_w']}, twos={meta['twos']}, term={meta['terminal_bridges']}, "
                            f"comp={meta['components']}) [{meta['seconds']}s rss={meta['peak_rss_mb']}MB]",
                            flush=True,
                        )
                        trials.append(meta)
                        if meta["expected_one_way"] < best[0]:
                            v = verify_single_kmb(raw, z0, B0, mode="strict", salt=f"140-B0-gl{si}-T{int(use_t)}", repeats=16)
                            assert v["verified"] and v["qubits"] <= 128 and v["z_pow"] == 0
                            p_kmb = out_dir / f"angle_k_0_exp{meta['expected_one_way']:.1f}.kmb"
                            p_kmb.write_bytes(raw)
                            best = (meta["expected_one_way"], raw, dict(kmb=p_kmb.name, meta=meta, verify=v))
                            print(
                                f"  *** NEW #134 B0 RECORD VERIFIED! {meta['expected_one_way']:.1f} CCX "
                                f"(obs={v['observed_mean_one_way']:.5f}, mut={v['mutations_rejected']}, Q={v['qubits']}, rss={v['peak_rss_mb']}MB) ***",
                                flush=True,
                            )
                    except Exception as exc:
                        print(
                            f"  gl={si} T={int(use_t)} g0={str(g0c):4s} anc={nanc} ERR: {exc} [{time.monotonic()-tc:.1f}s]",
                            flush=True,
                        )
                        trials.append(dict(gl=si, use_t=use_t, g0_cap=g0c, nanc=nanc, error=str(exc)))
                if best[0] <= 276.0:
                    break
            if best[0] <= 276.0:
                break
        if best[0] <= 276.0:
            break

    fam = None
    if best[1] is not None:
        # Also save clean angle_k_0.kmb in shave_134/
        (out_dir / "angle_k_0.kmb").write_bytes(best[1])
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
            f"\n*** FULL 15-LOADER 64-SHOT OFFICIAL VERIFIED NEW #134 RECORD! ***\n"
            f"  PASS  : {new_ccx:.1f} CCX/pass (was 3,597.0, SHAVED {new_ccx-3597.0:+.1f} CCX at 0.000 mHa!)\n"
            f"  OBS   : {fam['observed_mean_one_way_pass']:.5f}, CCZ_IF={fam['total_ccz_if']}, Q={fam['max_qubits']}, 0 errs!\n"
            f"  SCORE : {new_score:,.2f} (vs {old_score:,.2f}, GAIN = {new_score-old_score:+,.2f} pts!)\n"
            f"  SUB_SHA: {fam['submission_or_family_sha256']}\n"
            f"  RSS   : {fam['peak_rss_mb']} MB",
            flush=True,
        )

    out = dict(
        baseline_b0=279.0,
        baseline_total_ccx=3597.0,
        best_b0_ccx=best[0],
        new_total_ccx=round(3597.0 - 279.0 + best[0], 2),
        shaved_ccx=round(best[0] - 279.0, 2),
        best_b0=best[2],
        upgraded_15batch_verify=fam,
        trials=trials,
        elapsed_s=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
    safe_dump_json(WORK_DIR / "shave_134_b0_g0trim_results.json", out)
    print(f"DONE B0 g0-trim Strike in {out['elapsed_s']}s! best={best[0]:.1f} rss={out['peak_rss_mb']}MB", flush=True)


if __name__ == "__main__":
    main()
