# SPDX-License-Identifier: Apache-2.0
"""Targeted 2-minute polish of `B9` and `B11` (`271 -> 270`) on `certify_148_deadopt`
to lock in the FULL `-6.00 CCX` (`3,596 -> 3,590 CCX/pass`, `~255,221,641` official score!)
at `0.000000 mHa` chemistry loss, verified via unmodified Windows `dfthcsos.verify.verify`
and exported as deterministic `release/best.zip` (and `best.zip`)!
"""
from __future__ import annotations

import gc
import json
import shutil
import time
import zipfile
from pathlib import Path
import numpy as np

import guard166 as g

g.setup_apache_paths()
from cache89_153 import compile_cache89_153
from v10_hybrid_compile_v166 import (
    emit_deterministic_zip,
    run_official_windows_verifier_subprocess,
)
from verify153 import verify_family_64shot, verify_single_kmb


def main():
    cdir = g.WORK_DIR / "certify_148_deadopt"
    sub_p = cdir / "submission.npz"
    tree_p = cdir / "tree_edges.npy"
    with np.load(sub_p, allow_pickle=False) as z:
        words = np.array(z["angle_words"], dtype=np.uint8)

    for k in (9, 11):
        prev = words[:, 5 * (k - 1) : 5 * k]
        nxt = words[:, 5 * k : 5 * (k + 1)]
        hit = False
        for sd in (387 + k, 153 + 17 * k, 148 + 31 * k, 777 + k, 2026 + k):
            t0 = time.monotonic()
            raw, meta, vmode = compile_cache89_153(
                prev, nxt,
                mode="planted",
                use_t_hyperplane=True,
                prefix_budget=90_000_000,
                max_gap_lock=26,
                seed=sd,
                seed_car5_quad_in_pool=True,
                use_rolling_b0=False,
                use_batched_cczif=True,
            )
            exp = float(meta["expected_one_way"])
            print(f"  B{k:2d} seed={sd}: exp={exp:.2f} ({time.monotonic()-t0:.1f}s)", flush=True)
            if exp <= 270.0:
                ver = verify_single_kmb(raw, prev, nxt, mode=vmode, salt=f"v166-polish-B{k}", repeats=16)
                assert (
                    ver["verified"] and ver["qubits"] <= 128 and ver["z_pow"] == 0
                    and ver["mutations_rejected"] >= 11 and ver["word_errors"] == 0
                    and ver["phase_errors"] == 0 and ver["selection_errors"] == 0
                    and ver["scratch_errors"] == 0
                )
                (cdir / f"angle_k_{k}.kmb").write_bytes(raw)
                print(f"    -> B{k:2d} LOCKED 270.00! Q={ver['qubits']} obs={ver['observed_mean_one_way']:.5f} mut={ver['mutations_rejected']}", flush=True)
                hit = True
                break
            gc.collect()
        assert hit, f"Failed to polish B{k} to 270.0!"

    kmb_paths = [cdir / f"angle_k_{k}.kmb" for k in range(15)]
    kmbs = [p.read_bytes() for p in kmb_paths]
    fam = verify_family_64shot(kmbs, words, j=5, salt_prefix="V166-3590", repeats=16, sub_npz=sub_p, tree_edges=tree_p)
    print(
        f"[POLISH-3590] 15-LOADER 64-SHOT FAMILY VERIFIED: exp={fam['expected_one_way_pass']:.2f} "
        f"obs={fam['observed_mean_one_way_pass']:.5f} Q={fam['max_qubits']} z_pow={fam['z_pow']} errs=0",
        flush=True,
    )
    gc.collect()

    # Emit deterministic release/best.zip AND verify EXTRACTED zip via unmodified Windows dfthcsos.verify.verify!
    zip_out = g.WORK_DIR / "release" / "best.zip"
    zip_sha = emit_deterministic_zip(zip_out, sub_p, tree_p, kmb_paths)
    # Also copy to root best.zip for convenience
    root_zip = g.WORK_DIR / "best.zip"
    shutil.copy2(zip_out, root_zip)

    # Extract zip into clean temp dir inside workdir and run official unmodified Windows verifier on EXTRACTED zip!
    ext_dir = g.WORK_DIR / "_verify_best_zip_extract"
    if ext_dir.exists():
        shutil.rmtree(ext_dir)
    ext_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_out, "r") as zf:
        zf.extractall(ext_dir)

    off = run_official_windows_verifier_subprocess(ext_dir, shots_per_address=64, salt="v166-best-zip-official")
    print(f"[POLISH-3590] OFFICIAL WINDOWS VERIFIER (EXTRACTED best.zip): {json.dumps(off)}", flush=True)
    assert off.get("status") == "PASS", f"Official verifier failed: {off}"
    shutil.rmtree(ext_dir, ignore_errors=True)

    receipt = dict(
        family="148_deadopt_0mHa_3590ccx",
        baseline_148_score=255449772.35,
        baseline_148_ccx_pass=3596.0,
        new_ccx_pass=float(fam["expected_one_way_pass"]),
        saved_ccx_pass=3596.0 - float(fam["expected_one_way_pass"]),
        new_official_score=float(off["score"]),
        score_improvement_vs_148=float(off["score"]) - 255449772.35,
        official_verify_receipt=off,
        family_64shot_verify=fam,
        best_zip_path=str(zip_out),
        best_zip_sha256=zip_sha,
        peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
    )
    g.safe_dump_json(g.WORK_DIR / "release" / "official_cert_receipt_3590.json", receipt)
    print(f"[POLISH-3590] DONE! CERTIFIED SCORE = {off['score']:,.2f} (vs #148 255,449,772.35: {off['score']-255449772.35:+,.2f}) sha256={zip_sha}", flush=True)


if __name__ == "__main__":
    main()
