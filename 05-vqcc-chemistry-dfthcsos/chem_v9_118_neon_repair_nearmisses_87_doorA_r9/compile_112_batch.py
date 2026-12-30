# SPDX-License-Identifier: Apache-2.0
"""Isolated #112 4|7 compiler subprocess: emits .kmb only (stays <= 110 MB inside #112's 154 MB job cap).
Verification on native Windows kickmix.Simulator runs in compile_verify_batch.py!
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

WS_ROOT = Path(__file__).resolve().parent
SOTA_ROOT = WS_ROOT.parent
SRC_112 = SOTA_ROOT / "chem_v9_112_hybrid_compiler_a1501"
SRC_103 = SOTA_ROOT / "chem_v9_103_dynamic38_compiler"

sys.path.insert(0, str(SRC_112))
sys.path.insert(0, str(SRC_103))

import numpy as np
import follow112 as f112  # type: ignore
import kmb_codec as kmc  # type: ignore


def main():
    inp_npz = Path(sys.argv[1])
    out_json = Path(sys.argv[2])
    out_kmb = Path(sys.argv[3])
    with np.load(inp_npz, allow_pickle=False) as z:
        prev = z["prev"].astype(np.uint8)
        post = z["post"].astype(np.uint8)
    delta = (prev ^ post).astype(np.uint8)
    X, fan, hi, lo, sparse = f112.model(delta)
    winner, costs112 = f112.candidates47(delta, limit=9999, trials=3)
    res = {
        "rank16": int(len(fan)),
        "omitted_9_11_13": bool(sparse),
        "costs112": costs112,
    }
    if winner is not None:
        raw_kmb, meta = winner
        out_kmb.write_bytes(raw_kmb)
        nq, _, ops = kmc.decode_kmb(raw_kmb)
        ccx = sum(1 for op in ops if op[0] == "CCX")
        res.update({
            "ccx": int(ccx),
            "nq": int(nq),
            "engine": meta.get("engine"),
            "kmb_path": str(out_kmb.resolve()),
        })
    out_json.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
