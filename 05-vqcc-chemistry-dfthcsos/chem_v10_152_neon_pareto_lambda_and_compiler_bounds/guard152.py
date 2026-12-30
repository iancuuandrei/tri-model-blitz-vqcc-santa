# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #152 Clean-Room CPU-only guard, strict <= 240 MB RSS cap, and Apache-2.0 paths."""
from __future__ import annotations

import atexit
import ctypes as ct
import hashlib
import json
import os
import shutil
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
atexit.register(lambda p=_PID_TMP: shutil.rmtree(p, ignore_errors=True))

_CAP_BYTES = int(os.environ.get("RSS152", "238000000"))
assert _CAP_BYTES <= 240_000_000, f"Requested RSS cap {_CAP_BYTES} exceeds 240 MB limit"

_K32 = ct.WinDLL("kernel32", use_last_error=True)
_HPROC = ct.c_void_p(-1)
if not _K32.SetProcessWorkingSetSizeEx(
    _HPROC, ct.c_size_t(1024 * 1024), ct.c_size_t(_CAP_BYTES), ct.c_ulong(4)
):
    raise ct.WinError(ct.get_last_error())

SOTA_DIR = WORK_DIR.parent
REPO_DIR = SOTA_DIR.parent
VERIFIER_DIR = REPO_DIR / "data" / "official" / "verifiers"
KICKMIX_DIR = REPO_DIR.parent / "00-alphaevolve-arena" / "council_invsqrt_v2" / "scripts_astra" / "_km"
DIR_143 = SOTA_DIR / "chem_v10_143_neon_car5quad_cache89_priority66_compiler"
DIR_148 = SOTA_DIR / "chem_v10_148_certify_144_255m_allgreen"
DIR_A100 = SOTA_DIR / "chem_v10_a100_overnight"


def ensure_clean_path(path: str | Path) -> Path:
    p = Path(path).resolve()
    if p.name.lower() == "guarded.npz":
        raise ValueError("Clean-room policy forbids inspecting guarded.npz")
    return p


def peak_rss_bytes() -> int:
    v = (ct.c_size_t * 11)()
    assert ct.windll.psapi.GetProcessMemoryInfo(_HPROC, v, ct.sizeof(v))
    val = int(v[1])
    assert val <= 240_000_000, f"Peak RSS {val} exceeded 240 MB hard limit!"
    return val


def sha256_file(path: str | Path) -> str:
    with open(ensure_clean_path(path), "rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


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


def setup_paths() -> None:
    for p in (VERIFIER_DIR, KICKMIX_DIR):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)
