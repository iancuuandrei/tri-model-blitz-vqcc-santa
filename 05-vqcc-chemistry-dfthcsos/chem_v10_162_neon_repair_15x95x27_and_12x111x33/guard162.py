# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #162 Clean-Room CPU-Only Guard (`<= 220 MB` Working Set / `<= 240 MB` Peak RSS).

Enforces:
  - 100% CPU-only (`CUDA_VISIBLE_DEVICES=""`, single-threaded BLAS/OMP, ZERO `torch`/CUDA).
  - Hard working-set cap `<= 220 MB` via `SetProcessWorkingSetSizeEx`, explicitly verified via
    `GetProcessWorkingSetSizeEx`, and logged to `logs/peak.jsonl` on exit.
  - Exclusive writes inside `#162` workdir; read-only access to unmodified official verifier
    and `#159` packed cache (`M_packed.npy`, `context_159.npz`).
"""
from __future__ import annotations

import atexit
import ctypes as ct
import hashlib
import json
import os
import shutil
import sys
import time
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
INPUTS_DIR = WORK_DIR / "inputs"
OUTPUTS_DIR = WORK_DIR / "outputs"
LOGS_DIR = WORK_DIR / "logs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

_PID_TMP = WORK_DIR / "_tmp" / f"p{os.getpid()}"
_PID_TMP.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(_PID_TMP)
os.environ["TMP"] = str(_PID_TMP)

# Enforce strict <= 220 MB hard working-set cap (QUOTA_LIMITS_HARDWS_MAX_ENABLE = 4)
_CAP_BYTES = int(os.environ.get("RSS162", "220000000"))
assert _CAP_BYTES <= 220_000_000, f"Requested working-set cap {_CAP_BYTES} exceeds 220 MB limit"

_K32 = ct.WinDLL("kernel32", use_last_error=True)
_HPROC = ct.c_void_p(-1)
_HARD_MAX_FLAG = 4  # QUOTA_LIMITS_HARDWS_MAX_ENABLE

if not _K32.SetProcessWorkingSetSizeEx(
    _HPROC, ct.c_size_t(1024 * 1024), ct.c_size_t(_CAP_BYTES), ct.c_ulong(_HARD_MAX_FLAG)
):
    raise ct.WinError(ct.get_last_error())

# Verify effective working-set limit via GetProcessWorkingSetSizeEx
_eff_min = ct.c_size_t(0)
_eff_max = ct.c_size_t(0)
_eff_flags = ct.c_ulong(0)
if not _K32.GetProcessWorkingSetSizeEx(
    _HPROC, ct.byref(_eff_min), ct.byref(_eff_max), ct.byref(_eff_flags)
):
    raise ct.WinError(ct.get_last_error())

EFFECTIVE_WS_MIN_BYTES = int(_eff_min.value)
EFFECTIVE_WS_MAX_BYTES = int(_eff_max.value)
EFFECTIVE_WS_FLAGS = int(_eff_flags.value)
assert EFFECTIVE_WS_MAX_BYTES <= 220_000_000, (
    f"Effective max WS {EFFECTIVE_WS_MAX_BYTES} > 220 MB"
)
assert (EFFECTIVE_WS_FLAGS & _HARD_MAX_FLAG) != 0, (
    f"Hard WS max flag not active: flags={EFFECTIVE_WS_FLAGS}"
)

SOTA_DIR = WORK_DIR.parent
REPO_DIR = SOTA_DIR.parent
DIR_131 = SOTA_DIR / "chem_v10_131_neon_cczif_gl11_tensor_rank_1588_compiler"
DIR_159 = SOTA_DIR / "chem_v10_159_neon_hybrid_compiler_and_a1219_a1360_repair"
NATIVE_100 = DIR_131 / "native100"
VERIFIER_DIR = REPO_DIR / "data" / "official" / "verifiers"
KICKMIX_DIR = REPO_DIR.parent / "00-alphaevolve-arena" / "council_invsqrt_v2" / "scripts_astra" / "_km"
PACKED_CACHE_DIR = DIR_159 / "repair_9_127_48"


def assert_cpu_only() -> None:
    bad = [
        n
        for n in sys.modules
        if n == "torch" or n.startswith(("torch.", "cuda.", "cupy."))
    ]
    assert not bad, f"CPU-ONLY violation! Forbidden GPU modules imported: {bad}"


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


def ws_limit_info() -> dict:
    return dict(
        requested_ws_cap_bytes=_CAP_BYTES,
        effective_ws_min_bytes=EFFECTIVE_WS_MIN_BYTES,
        effective_ws_max_bytes=EFFECTIVE_WS_MAX_BYTES,
        effective_ws_max_mb=round(EFFECTIVE_WS_MAX_BYTES / 1e6, 3),
        effective_ws_flags=EFFECTIVE_WS_FLAGS,
        hard_max_enabled=bool(EFFECTIVE_WS_FLAGS & _HARD_MAX_FLAG),
    )


def _atexit_cleanup() -> None:
    try:
        assert_cpu_only()
        pk = peak_rss_bytes()
        rec = dict(
            ts_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            pid=os.getpid(),
            argv=sys.argv,
            ws_cap_bytes=_CAP_BYTES,
            effective_ws_max_bytes=EFFECTIVE_WS_MAX_BYTES,
            effective_ws_flags=EFFECTIVE_WS_FLAGS,
            peak_rss_bytes=pk,
            peak_rss_mb=round(pk / 1e6, 3),
        )
        with open(LOGS_DIR / "peak.jsonl", "a", encoding="utf-8") as fp:
            fp.write(json.dumps(rec, allow_nan=False) + "\n")
    finally:
        shutil.rmtree(_PID_TMP, ignore_errors=True)


atexit.register(_atexit_cleanup)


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


def setup_verifier_path() -> None:
    assert_cpu_only()
    os.environ["ASTRA_NATIVE"] = str(NATIVE_100)
    for p in (VERIFIER_DIR, KICKMIX_DIR):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)
