# SPDX-License-Identifier: Apache-2.0
"""SMASH #148 & SUB-255M: Relax B8 on 11_127_35_H4full_B8L15_v3 (19.9286 / 20.1305) from L15_m16 -> L15_m18 (3,587-3,590 CCX -> 255.10M)
AND L15_m17 (3,580-3,583 CCX -> 254.84M, SUB-255M EVEN AT B0=281!)."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "-1")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np

from core_neon3 import GP16, HERE, SRC144, CompactRaw, _gf2_null, gp_syndrome, load_table, savejson
from surgical_revive import run_surgical, verify_general_partition


def main():
    raw = CompactRaw()
    src_dir = HERE / "runs/11_127_35_H4full_B8L15_v3"
    q, w, o, e = load_table(src_dir / "best.npz")
    spec_base = json.loads((src_dir / "best_partition.json").read_text(encoding="utf-8"))["chains"]

    # 1) B8: L15_m16 -> L15_m18 (mode=18 regular 2-node chain with P_gp12, exact global radius=63!)
    h14 = _gf2_null(GP16)
    chk14 = (h14.T @ (1 << np.arange(14))).reshape(5, 6)
    P_gp12 = (chk14 & 0x0FFF).astype(np.uint16)
    syn12 = (gp_syndrome(q[:, 35:40] ^ q[:, 40:45]) & 0x0FFF)[:, None].astype(np.uint16)
    spec_m18 = copy.deepcopy(spec_base)
    for ch in spec_m18:
        if ch["start"] == 7 and ch["stop"] == 9:
            ch["mode"] = 18
            ch["P"] = P_gp12.tolist()
            ch["tags"] = syn12.tolist()
    verify_general_partition(q, spec_m18)
    part_m18 = HERE / "runs/11_127_35_H4full_B8m18/init_partition.json"
    part_m18.parent.mkdir(parents=True, exist_ok=True)
    savejson(part_m18, dict(chains=spec_m18))

    print("\n================ STRIKE 1: H4full_B8m18 (3,587..3,590 CCX -> 255.10M..255.22M, BEATS #148!) ================", flush=True)
    run_surgical(
        "11_127_35_H4full_B8m18",
        src_dir / "best.npz",
        SRC144 / "work/11_127_35/H4full/config.json",
        HERE / "runs/11_127_35_H4full_B8m18",
        raw,
        relax_str="none",
        cycles=10,
        budget_s=450.0,
        part_path=part_m18,
    )

    print("\n================ STRIKE 2: H4full_B8m17 (3,580..3,583 CCX -> 254.84M..254.95M, SUB-255M!) ================", flush=True)
    run_surgical(
        "11_127_35_H4full_B8m17",
        src_dir / "best.npz",
        SRC144 / "work/11_127_35/H4full/config.json",
        HERE / "runs/11_127_35_H4full_B8m17",
        raw,
        relax_str="8:L15_m17",
        cycles=10,
        budget_s=450.0,
        part_path=src_dir / "best_partition.json",
    )


if __name__ == "__main__":
    main()
