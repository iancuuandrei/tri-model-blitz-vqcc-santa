# SPDX-License-Identifier: Apache-2.0
"""Official unmodified raw-FCIDUMP evaluator wrapper (CPU-only, <=300 MB RSS).

Uses exact SHA-pinned FCIDUMP, fixed shifts, and dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes as ct
import hashlib
import json
import math
import pathlib
import sys
import numpy as np

R135 = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_135_rtx5050_v9lock_sin2_24x63_sub244m")
sys.path.insert(0, str(R135))
from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref, costs_prepare as cp


def peak_rss_mb() -> float:
    data = (ct.c_size_t * 10)()
    ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), data, ct.sizeof(data))
    return data[1] / (1024.0 * 1024.0)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_files(paths: list[str], out_json: pathlib.Path | None = None):
    pins = json.loads((R135 / "raw_replay.json").read_text())
    for key, pth in dict(
        FCIDUMP=ref.PACKAGED_FCIDUMP,
        shifts=ref.PACKAGED_FIXED_SHIFTS,
        checker=dm.__file__,
        parser=ref.__file__,
        costs=cp.__file__,
    ).items():
        assert sha256_file(pathlib.Path(pth)) == pins["inputs"][key], f"SHA mismatch on {key}"

    raw = ref.load_reference(ref.check_fcidump())
    f = ref.load_fixed_shifts()
    s = dm.symmetric_from_lower(f["Hsym_lower"], 76).astype(float)
    beta = float(f["H1_I"].item()) - 0.5 * np.trace(s)

    results = []
    for p_str in paths:
        p = pathlib.Path(p_str)
        with np.load(p, allow_pickle=False) as z:
            w = z["W"].astype(np.float64)
            bits = int(z["brot"])
            q = z["angle_words"]
            edges = z["tree_edges"]
            h2i = z["H2_I"].astype(np.float64)
            m = dm.evaluate_dfthc_angle_words(
                q, w, h2i - w.sum(1), s, beta, raw,
                brot=bits, tree_edges=edges, energy_upper=ref.UPPER_ENERGY
            )
            # Check zero-carrier parity: bit 6 == bit 5 for all entries
            carrier_violations = int(np.sum((((q >> 6) ^ (q >> 5)) & 1) != 0))
        r, b, c = w.shape
        g = cp.SpinFreeData_V1(N=76, R=r, B=b, C=c, chi=10, beta=bits)
        pr = [g.outer_state_prep_qubit_cost(), g.inner_state_prep_qubit_cost()]
        Q = 5 * bits + sum(int(x["persistent"]) for x in pr) + max(
            128 - 5 * bits - (75 + r * b).bit_length(), *(int(x["temporary"]) for x in pr)
        )
        T_nl = int(g.outer_state_prep() + g.inner_state_prep() + g.givens_rotations())
        passed = bool(
            m["gap_in_domain"]
            and max(m["error_1"], m["error_2"]) <= 0.020
            and m["Lambda"] > 49.0
            and m["E_gap"] > 3.914898
        )
        rec = dict(
            path=str(p),
            name=p.name,
            sha256=sha256_file(p),
            shape=[r, b, c],
            Q=Q,
            T_nl=T_nl,
            carrier_violations=carrier_violations,
            chemistry_pass=passed,
            e1_mHa=round(1000.0 * float(m["error_1"]), 6),
            e2_mHa=round(1000.0 * float(m["error_2"]), 6),
            E_gap=round(float(m["E_gap"]), 10),
            Lambda=round(float(m["Lambda"]), 6),
            lambda_eff=round(float(m["lambda_eff"]), 8),
            gap_in_domain=bool(m["gap_in_domain"]),
            peak_rss_mb=round(peak_rss_mb(), 2),
        )
        results.append(rec)
        print(
            f"[VERIFIED] {p.name:34s} e1={rec['e1_mHa']:9.4f} mHa  e2={rec['e2_mHa']:9.4f} mHa  "
            f"lam_eff={rec['lambda_eff']:.6f}  gap={rec['E_gap']:.7f}  pass={passed}  car_err={carrier_violations}  RSS={rec['peak_rss_mb']:.1f}MB",
            flush=True,
        )
    if out_json is not None:
        out_json.write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    verify_files(sys.argv[1:])
