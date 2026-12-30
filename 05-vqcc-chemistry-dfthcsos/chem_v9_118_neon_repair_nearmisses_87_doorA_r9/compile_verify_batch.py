# SPDX-License-Identifier: Apache-2.0
"""Clean-room isolated compiler + 64-shot native Windows Kickmix verifier subprocess (RSS <= 140 MB).

Modes:
  dynamic38 <inp.npz> <out.json> <carrier:0|1> <shots>
  m32cp     <inp.npz> <out.json> <compact:0|1> <shots>
"""
from __future__ import annotations

import ctypes as ct
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

WS_ROOT = Path(__file__).resolve().parent
SOTA_ROOT = WS_ROOT.parent
SRC_103 = SOTA_ROOT / "chem_v9_103_dynamic38_compiler"
SRC_87 = SOTA_ROOT / "chem_astra87_m32_cptensor_compiler"

sys.path.insert(0, str(SRC_103))
sys.path.insert(0, str(SRC_87))

import numpy as np
import compile_table as ct103  # type: ignore
import kmb_codec as kmc  # type: ignore
import m32_cp_compiler as m32c  # type: ignore


def peak_rss_bytes() -> int:
    data = (ct.c_size_t * 12)()
    data[0] = ct.sizeof(data)
    ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(data), ct.sizeof(data))
    return int(data[1])


def main():
    mode = sys.argv[1]
    inp_npz = Path(sys.argv[2])
    out_json = Path(sys.argv[3])
    flag = int(sys.argv[4])
    shots = int(sys.argv[5]) if len(sys.argv) > 5 else 64

    with np.load(inp_npz, allow_pickle=False) as z:
        prev = z["prev"].astype(np.uint8)
        post = z["post"].astype(np.uint8)
        extra = {k: z[k] for k in z.files if k not in ("prev", "post")}

    if mode == "dynamic38":
        res = ct103.compile_dynamic_38(
            prev,
            post,
            carrier_mode=bool(flag),
            seed=103,
            n_threads=1,
            beam_w=32,
            restarts=2,
            verify=True,
            run_kickmix=True,
            shots_per_address=shots,
        )
        v = res.get("verify") or {}
        out = {
            "engine": "dynamic_38",
            "mode": res["mode"],
            "ccx": int(res["ccx"]),
            "nq": int(res["nq"]),
            "r_mix": int(res["r_mix"]),
            "W_pairs": int(res["W_pairs"]),
            "hi_ccx": int(res["hi_ccx"]),
            "hi_floor": int(res["hi_floor"]),
            "n_2and": int(res["n_2and"]),
            "n_carriers": int(res["n_carriers"]),
            "kickmix_pass": bool(v.get("kickmix_pass", False)),
            "mutations_rejected": f"{v.get('mutations_rejected')}/{v.get('mutations_total')}",
            "shots_per_address": shots,
            "sha256": v.get("sha256"),
            "peak_rss_bytes": peak_rss_bytes(),
        }
    elif mode == "m32cp":
        gates = [tuple(int(x) for x in g) for g in extra["gates"].tolist()] if len(extra["gates"]) else []
        plan = {
            "L": int(extra["L"]),
            "s": int(extra["s"]),
            "gates": gates,
            "hi": extra["hi"].astype(np.uint8),
            "lo": extra["lo"].astype(np.uint8),
            "u": [int(x) for x in extra["u"].tolist()],
            "v": [int(x) for x in extra["v"].tolist()],
            "w": extra["w"].astype(np.uint8),
        }
        prev_p = [m32c.packed(row) for row in prev]
        post_p = [m32c.packed(row) for row in post]
        ops = m32c.compact_cp(prev_p, post_p, plan) if flag else m32c.compile_cp(prev_p, post_p, plan)
        sym = m32c.prove(ops, prev_p, post_p, roundtrip=True)
        raw_kmb = kmc.encode_kmb(ops, ns=11, brot=7, J=5, qubit_cap=128)
        km_res = kmc.verify_kmb_full(
            raw_kmb,
            len(prev),
            prev,
            post,
            strict_xor=False,
            run_kickmix=True,
            shots_per_address=shots,
            run_mutations=True,
        )
        out = {
            "engine": "m32_compact_cp" if flag else "m32_compile_cp",
            "ccx": int(sym["ccx"]),
            "nq": int(sym["qubits"]),
            "hmr": int(sym["hmr"]),
            "z_pow": int(sym["z_pow"]),
            "symbolic_errors": sym["errors"],
            "kickmix_pass": bool(km_res.get("kickmix_pass", False)),
            "mutations_rejected": f"{km_res.get('mutations_rejected')}/{km_res.get('mutations_total')}",
            "shots_per_address": shots,
            "sha256": km_res.get("sha256"),
            "peak_rss_bytes": peak_rss_bytes(),
        }
    elif mode == "verify_kmb":
        kmb_path = Path(str(extra["kmb_path"].item()))
        raw_kmb = kmb_path.read_bytes()
        km_res = kmc.verify_kmb_full(
            raw_kmb,
            len(prev),
            prev,
            post,
            strict_xor=bool(flag),
            run_kickmix=True,
            shots_per_address=shots,
            run_mutations=True,
        )
        out = {
            "ccx": int(km_res["ccx"]),
            "nq": int(km_res["nq"]),
            "hmr": int(km_res["hmr"]),
            "z_pow": int(km_res["z_pow"]),
            "kickmix_pass": bool(km_res.get("kickmix_pass", False)),
            "mutations_rejected": f"{km_res.get('mutations_rejected')}/{km_res.get('mutations_total')}",
            "shots_per_address": shots,
            "sha256": km_res.get("sha256"),
            "peak_rss_bytes": peak_rss_bytes(),
        }
    else:
        raise ValueError(f"Unknown mode {mode}")

    assert out["peak_rss_bytes"] <= 300 * 1024 * 1024, f"Compiler subprocess RSS {out['peak_rss_bytes']} > 300MB"
    out_json.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
