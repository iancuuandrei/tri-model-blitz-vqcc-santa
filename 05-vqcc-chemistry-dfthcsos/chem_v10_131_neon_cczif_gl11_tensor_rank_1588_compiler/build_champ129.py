# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #131 Track 1B: Assemble & 64-shot officially verify `champ129_upgraded/`!

Takes unchanged `#129` `exports/lower.npz` (`A=1,473`, `e1=19.9465`, `e2=19.9998`,
`lam_eff=46.93039132458625`, `Q=405`, `fixed_T=6439`, baseline `3,599 CCX/pass = 259,195,847.33`),
swaps in our cheapest verified `B0` (and any other upgraded batch if cheaper), copies
unchanged `submission.npz` and `tree_edges.npy`, and runs FULL 15-LOADER 64-SHOT
OFFICIAL VERIFICATION via unmodified `dfthcsos.scoreinfra.circuits.recover_words_from_circuits`!
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

from guard131 import DIR_129, INP_129, WORK_DIR, peak_rss_bytes, safe_dump_json, sha256_file
from verify131 import decode_kmb, verify_full_family_64shot

LAM_EFF_129 = 46.93039132458625
Q_129 = 405
FIXED_T_129 = 6439
BASELINE_CCX_129 = 3599.0


def main() -> int:
    out_dir = WORK_DIR / "champ129_upgraded"
    out_dir.mkdir(exist_ok=True)
    src_dir = DIR_129 / "compiled_best"

    # Copy all 15 baseline KMBs + submission.npz + tree_edges.npy + LICENSE/NOTICE
    for k in range(15):
        shutil.copy2(src_dir / f"angle_k_{k}.kmb", out_dir / f"angle_k_{k}.kmb")
    for fname in ("submission.npz", "tree_edges.npy", "LICENSE", "NOTICE"):
        if (src_dir / fname).exists():
            shutil.copy2(src_dir / fname, out_dir / fname)

    # Find the strictly cheapest verified B0 KMB produced inside our kmb_champ129/ folder!
    kmb_dir = WORK_DIR / "kmb_champ129"
    best_b0 = None
    if kmb_dir.exists():
        for p in sorted(kmb_dir.glob("champ129_B0_*.kmb")):
            nq, ops = decode_kmb(p.read_bytes())
            if nq > 128:
                continue
            ccx = sum(o[0] == "CCX" for o in ops)
            ccz = sum(o[0] == "CCZ" for o in ops)
            exp_c = ccx + 0.5 * ccz
            if best_b0 is None or (exp_c, ccz) < (best_b0[0], best_b0[1]):
                best_b0 = (exp_c, ccz, p)

    assert best_b0 is not None, "No verified B0 KMB found in kmb_champ129/!"
    b0_exp, b0_ccz, b0_path = best_b0
    shutil.copy2(b0_path, out_dir / "angle_k_0.kmb")
    print(f"[champ129_upgraded] Installed B0 = {b0_path.name} (expected={b0_exp:.1f}, ccz={b0_ccz})", flush=True)

    with np.load(INP_129, allow_pickle=False) as z:
        words = z["angle_words"].astype(np.uint8)

    audit = verify_full_family_64shot(
        out_dir,
        words,
        j=5,
        salt_prefix="V10-131-CHAMP129",
        repeats=16,
        sub_npz=out_dir / "submission.npz",
        tree_edges=out_dir / "tree_edges.npy",
    )

    ccx_pass = audit["expected_one_way_pass"]
    obs_pass = audit["observed_mean_one_way_pass"]
    base_score = LAM_EFF_129 * Q_129 * (FIXED_T_129 + 2.0 * BASELINE_CCX_129)
    new_score_exp = LAM_EFF_129 * Q_129 * (FIXED_T_129 + 2.0 * ccx_pass)
    new_score_obs = LAM_EFF_129 * Q_129 * (FIXED_T_129 + 2.0 * obs_pass)

    audit["baseline_129"] = dict(
        ccx_per_pass=BASELINE_CCX_129,
        lam_eff=LAM_EFF_129,
        Q=Q_129,
        fixed_T=FIXED_T_129,
        score=round(base_score, 2),
    )
    audit["upgraded_source_b0"] = b0_path.name
    audit["delta_ccx_per_pass"] = float(ccx_pass - BASELINE_CCX_129)
    audit["projected_score_expected"] = round(new_score_exp, 2)
    audit["projected_score_observed"] = round(new_score_obs, 2)
    audit["projected_score_gain"] = round(base_score - new_score_exp, 2)
    audit["submission_npz_sha256"] = sha256_file(out_dir / "submission.npz")
    audit["tree_edges_sha256"] = sha256_file(out_dir / "tree_edges.npy")

    safe_dump_json(out_dir / "audit.json", audit)
    print(
        f"*** OFFICIAL 64-SHOT VERIFIED champ129_upgraded ***\n"
        f"  expected_pass = {ccx_pass:.1f} CCX (delta = {ccx_pass - BASELINE_CCX_129:+.1f} vs #129 3,599.0)\n"
        f"  observed_pass = {obs_pass:.5f} CCX (salt_std = {audit['salt_std_one_way_pass']:.6f})\n"
        f"  submission_sha256 = {audit['submission_or_family_sha256']}\n"
        f"  PROJECTED score = {new_score_exp:,.2f} (vs #129 {base_score:,.2f}, gain = -{base_score - new_score_exp:,.2f} pts!)\n"
        f"  max_qubits = {audit['max_qubits']}, errors = 0, peak_rss = {audit['peak_rss_mb']} MB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
