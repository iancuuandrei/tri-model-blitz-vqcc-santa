# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #136 Clean-Room CPU-only guard, strict <= 250 MB RSS cap, and Apache-2.0 paths."""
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
_PID_TMP = WORK_DIR / "_tmp" / f"p{os.getpid()}"
_PID_TMP.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(_PID_TMP)
os.environ["TMP"] = str(_PID_TMP)
import atexit as _atexit, shutil as _shutil
_atexit.register(lambda p=_PID_TMP: _shutil.rmtree(p, ignore_errors=True))

# Enforce strict <= 250 MB working set cap per worker process
_CAP_BYTES = int(os.environ.get("RSS136", "248000000"))
assert _CAP_BYTES <= 250_000_000, f"Requested RSS cap {_CAP_BYTES} exceeds 250 MB limit"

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
DIR_106 = SOTA_DIR / "chem_v9_106_gpu_v9_locking_strike"
DIR_108 = SOTA_DIR / "chem_v9_108_sub185_nonlinear_compiler"
DIR_111 = SOTA_DIR / "chem_v9_111_gpu_15x95_deepfollowers_and_24x63"
DIR_112 = SOTA_DIR / "chem_v9_112_hybrid_compiler_a1501"
DIR_120 = SOTA_DIR / "chem_v9_120_nonxor_modshift_compiler"
DIR_121 = SOTA_DIR / "chem_v9_121_global_minrank_steered_cczif_compiler"
DIR_124 = SOTA_DIR / "chem_v10_124_j4_j5_47_streaming_a1588_compiler"
DIR_125 = SOTA_DIR / "chem_v10_125_neon_gl11_orthogonal_l12"
DIR_129 = SOTA_DIR / "chem_v10_129_rtx5050_sub244m_h2i_follower_strike"
DIR_131 = SOTA_DIR / "chem_v10_131_neon_cczif_gl11_tensor_rank_1588_compiler"
DIR_134 = SOTA_DIR / "chem_v10_134_certify_3597ccx_259m12_allgreen"
VERIFIER_DIR = REPO_DIR / "data" / "official" / "verifiers"
KICKMIX_DIR = REPO_DIR.parent / "00-alphaevolve-arena" / "council_invsqrt_v2" / "scripts_astra" / "_km"

INP_129 = DIR_129 / "exports" / "lower.npz"
INP_15_COMP = DIR_106 / "exports" / "15_95_29_compressed.npz"
INP_15_F02 = DIR_111 / "exports" / "15_95_29_F02_L12_fit_one20_2_1.npz"
INP_24_DIAG = DIR_106 / "checks" / "b2joint_3.npz"


def ensure_clean_path(path: str | Path) -> Path:
    p = Path(path).resolve()
    if p.name.lower() == "guarded.npz":
        raise ValueError("Clean-room policy forbids inspecting guarded.npz")
    return p


def peak_rss_bytes() -> int:
    v = (ct.c_size_t * 11)()
    assert ct.windll.psapi.GetProcessMemoryInfo(_HPROC, v, ct.sizeof(v))
    val = int(v[1])
    assert val <= 250_000_000, f"Peak RSS {val} exceeded 250 MB hard limit!"
    return val


def sha256_file(path: str | Path) -> str:
    with open(ensure_clean_path(path), "rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_dump_json(path: str | Path, obj) -> None:
    p = Path(path).resolve()
    assert p.is_relative_to(WORK_DIR), f"Refusing to write outside workspace: {p}"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            obj,
            indent=2,
            allow_nan=False,
            default=lambda x: x.tolist() if hasattr(x, "tolist") else int(x),
        )
        + "\n",
        encoding="utf-8",
    )
    tmp.replace(p)


def setup_apache_paths() -> None:
    """Expose unmodified official verifier, native Windows Kickmix, and sibling Apache-2.0 libraries."""
    import types

    if "guard" not in sys.modules:
        gmod = types.ModuleType("guard")
        gmod.ROOT = DIR_112
        gmod.peak = peak_rss_bytes
        gmod.peak_commit = peak_rss_bytes
        sys.modules["guard"] = gmod
    for p in (DIR_131, DIR_124, DIR_112, DIR_103, DIR_108, VERIFIER_DIR, KICKMIX_DIR):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)
