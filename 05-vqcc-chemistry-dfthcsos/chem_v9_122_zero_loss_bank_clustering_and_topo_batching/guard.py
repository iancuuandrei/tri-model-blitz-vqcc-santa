# SPDX-License-Identifier: Apache-2.0
"""Local CPU-only execution context, before importing any numeric library."""

import os, sys, ctypes as ct, hashlib, json
from pathlib import Path

D = Path(__file__).resolve().parent
assert Path.cwd().resolve() == D and __debug__ and sys.platform == "win32"
sys.dont_write_bytecode = True
os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    TEMP=str(D),
    TMP=str(D),
)
K = ct.WinDLL("kernel32", use_last_error=True)
handle = ct.c_void_p(-1)
CAP = int(os.getenv("RSS122", "120000000"))
assert CAP <= 264000000
if not K.SetProcessWorkingSetSizeEx(handle, ct.c_size_t(1024**2), ct.c_size_t(CAP), 4):
    raise ct.WinError(ct.get_last_error())
a, b, flags = ct.c_size_t(), ct.c_size_t(), ct.c_ulong()
assert (
    K.GetProcessWorkingSetSizeEx(handle, ct.byref(a), ct.byref(b), ct.byref(flags))
    and b.value <= CAP + 4096
    and flags.value & 4
)
import psutil

proc = psutil.Process()


def peak():
    val = proc.memory_info().peak_wset
    assert val < 300000000, val
    return val


def peak_commit():
    return proc.memory_info().peak_pagefile


S = D.parent
ROOT = S / "chem_v9_112_hybrid_compiler_a1501"
AST = S / "chem_astra100_certify_gpu98_260m_allgreen"
M = S / "chem_v9_106_gpu_v9_locking_strike"
F = S / "chem_v9_111_gpu_15x95_deepfollowers_and_24x63" / "exports"
VER = S.parent / "data/official/verifiers"
KM = S.parents[1] / "00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/_km"
sys.path.extend(map(str, [ROOT, VER, KM]))
FILES = {
    "champ": AST / "release/submission.npz",
    "margin": M / "exports/15_95_29_margin.npz",
    "F03": F / "15_95_29_F03_target_retag_three181_1.npz",
    "F07": F / "15_95_29_F07_L12_dual7_close_0.npz",
    "b24": M / "checks/b2joint_3.npz",
}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, obj):
    path = Path(path).resolve()
    assert path.is_relative_to(D)
    tmp = path.with_suffix(".partial")
    tmp.write_text(
        json.dumps(obj, indent=2, allow_nan=False, default=lambda v: v.tolist()) + "\n",
        encoding="utf8",
    )
    tmp.replace(path)


def family(n):
    dest = D / "families" / n
    assert dest.resolve().is_relative_to(D)
    dest.mkdir(parents=True, exist_ok=True)
    return dest


import numpy as np

if __name__ == "__main__":
    for name, p in FILES.items():
        with np.load(p) as z:
            q = z["angle_words"]
            e = z["tree_edges"]
            i = np.arange(len(q))
            g = (q >> 6) ^ ((q >> 5) & 1)
            print(name, z.files, q.shape, q.dtype, z["W"].shape, sha(p))
            print(
                "pure",
                np.all(g == g[i // 16 * 16], axis=0).sum(),
                "shared",
                np.all(g == g[:, np.arange(75) % 5]),
                "unique",
                np.unique(g[:, :5], axis=0).shape,
            )
            print("tree", e.tolist() if name in ("champ", "margin") else e[:6].tolist())
    print(peak())
