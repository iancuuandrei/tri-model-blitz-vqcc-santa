#!/usr/bin/env python3
# Copyright 2026 Moonshot Research Lab #3 (Arena FeMoCo #4)
# SPDX-License-Identifier: Apache-2.0
"""Price exact 100% Full-XOR CCX/pass of chain-broken cross-slot schedules at H=77 (R=9,B=127,C=48)."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_fullxor_cotrain")
sys.path.insert(0, str(BASE))
import cotrain_femoco_sota as cs  # noqa: E402
import fullxor_compiler as fxc  # noqa: E402


def main() -> None:
    rng = np.random.default_rng(7)
    A = 1219
    lo = np.arange(A) & 15
    hi = np.arange(A) >> 4
    tmp = BASE / "_price_cb_tmp"
    for name in ("cb3_12", "cb3_taper14", "cb3_14", "cb3_15", "cb5_12"):
        lv = cs.get_relation_levels(name, 5)
        sw = rng.integers(-32, 32, size=(A, 75))
        for j, bm in lv:
            for k in sorted(bm):
                for mm in bm[k]:
                    g = rng.integers(0, 2, size=16)
                    h = rng.integers(0, 2, size=77)
                    tgt = g[lo] ^ h[hi]
                    cur = np.zeros(A, np.int64)
                    piv_sl = mm.bit_length() - 1
                    for sl in range(5):
                        if (mm >> sl) & 1:
                            cur ^= (((sw[:, k * 5 + sl] % 128) ^ (sw[:, (k - 1) * 5 + sl] % 128)) >> j) & 1
                    flip = (cur ^ tgt).astype(np.int64)
                    sw[:, k * 5 + piv_sl] = np.where(flip == 1, sw[:, k * 5 + piv_sl] ^ (1 << j), sw[:, k * 5 + piv_sl])
        w = sw % 128
        assert not np.any(((w >> 6) ^ (w >> 5)) & 1)
        rep = fxc.compile_family_fullxor(
            w, tmp / name, J=5, brot=7, tries=4, use_parity=True, use_kills=True,
            try_c4=False, write_kmb=False, seed=2026, verbose=False,
        )
        tot = rep["total_ccx_per_pass"]
        mq = rep["max_qubits"]
        sc45 = 46.862 * (6422 + 2 * tot) * 405
        sc48 = 46.862 * (6658 + 2 * tot) * 405
        pk = [x["ccx"] for x in rep["loaders"]]
        rk = [x["indep_outputs"] for x in rep["loaders"]]
        print(
            f"{name:12s}: ccx/pass={tot:4d} max_Q={mq:3d} | C45={sc45/1e6:.3f}M | C48={sc48/1e6:.3f}M | ranks={rk} | per_k={pk}",
            flush=True,
        )
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
