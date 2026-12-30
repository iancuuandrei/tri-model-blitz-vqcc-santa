# SPDX-License-Identifier: Apache-2.0
"""Seat 1 (#125) Clean-Room CPU-only guard, RSS cap <= 255 MB, and verified input paths."""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_v] = "1"

sys.dont_write_bytecode = True

WORK_DIR = Path(__file__).resolve().parent
os.environ["TEMP"] = str(WORK_DIR)
os.environ["TMP"] = str(WORK_DIR)

# Enforce hard Windows working-set ceiling <= 255 MB (strictly <= 260 MB rule).
_CAP_BYTES = int(os.environ.get("RSS125", "255000000"))
assert _CAP_BYTES <= 258_000_000, f"Requested RSS cap {_CAP_BYTES} exceeds 258 MB safety limit"

_K32 = ct.WinDLL("kernel32", use_last_error=True)
_HPROC = ct.c_void_p(-1)
if not _K32.SetProcessWorkingSetSizeEx(
    _HPROC, ct.c_size_t(1024 * 1024), ct.c_size_t(_CAP_BYTES), ct.c_ulong(4)
):
    raise ct.WinError(ct.get_last_error())

SOTA_DIR = WORK_DIR.parent
REPO_DIR = SOTA_DIR.parent
DIR_100 = SOTA_DIR / "chem_astra100_certify_gpu98_260m_allgreen"
DIR_103 = SOTA_DIR / "chem_v9_103_dynamic38_compiler"
DIR_105 = SOTA_DIR / "chem_v9_105_gpu_lm_shape_strike"
DIR_106 = SOTA_DIR / "chem_v9_106_gpu_v9_locking_strike"
DIR_108 = SOTA_DIR / "chem_v9_108_sub185_nonlinear_compiler"
DIR_112 = SOTA_DIR / "chem_v9_112_hybrid_compiler_a1501"
DIR_114 = SOTA_DIR / "chem_v9_114_sub200m_manifold_feasibility"
DIR_115 = SOTA_DIR / "chem_v9_115_j4_and_steered_cache_compiler"
DIR_121 = SOTA_DIR / "chem_v9_121_global_minrank_steered_cczif_compiler"
DIR_122 = SOTA_DIR / "chem_v9_122_zero_loss_bank_clustering_and_topo_batching"
VERIFIER_DIR = REPO_DIR / "data" / "official" / "verifiers"
KICKMIX_DIR = REPO_DIR.parent / "00-alphaevolve-arena" / "council_invsqrt_v2" / "scripts_astra" / "_km"

INP_100 = DIR_100 / "release" / "submission.npz"
INP_15_MARGIN = DIR_106 / "exports" / "15_95_29_margin.npz"
INP_24_CONT = DIR_105 / "checkpoints" / "24_63_24.npz"
INP_24_7B = DIR_106 / "checks" / "b2joint_3.npz"
INP_1219 = DIR_121 / "1219.npy"


def peak_rss_bytes() -> int:
    """Return process peak working set in bytes, asserting hard cap <= 260 MB."""
    v = (ct.c_size_t * 11)()
    assert ct.windll.psapi.GetProcessMemoryInfo(_HPROC, v, ct.sizeof(v))
    val = int(v[1])
    assert val <= 260_000_000, f"Peak RSS {val} exceeded 260 MB hard limit!"
    return val


def sha256_file(path: str | Path) -> str:
    with open(path, "rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_dump_json(path: str | Path, obj) -> None:
    p = Path(path).resolve()
    assert p.is_relative_to(WORK_DIR), f"Refusing to write outside workspace: {p}"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n",
        encoding="utf-8",
    )
    tmp.replace(p)
