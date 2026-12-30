# SPDX-License-Identifier: Apache-2.0
"""Guarded CPU-only runner enforcing single-thread BLAS and <= 300 MB peak RSS."""
from __future__ import annotations

import ctypes
import os
import runpy
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parent
os.chdir(WORK)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ[_var] = "1"
for _tmp in ("TMP", "TEMP", "TMPDIR"):
    os.environ[_tmp] = str(WORK)
sys.dont_write_bytecode = True

HARD_CAP_BYTES = 290_000_000  # strict <= 300 MB safety ceiling

if os.name == "nt":
    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    # QUOTA_LIMITS_HARDWS_MAX_ENABLE = 4
    _ok = _kernel.SetProcessWorkingSetSizeEx(
        ctypes.c_void_p(-1),
        ctypes.c_size_t(1_048_576),
        ctypes.c_size_t(HARD_CAP_BYTES),
        4,
    )
    if not _ok:
        raise ctypes.WinError(ctypes.get_last_error())

    def peak() -> int:
        counters = (ctypes.c_size_t * 10)()
        assert ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), counters, ctypes.sizeof(counters)
        )
        return int(counters[1])  # PeakWorkingSetSize
else:
    import resource

    def peak() -> int:
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


sys.modules["guard"] = sys.modules[__name__]

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -B guard.py <script.py> [args...]")
    sys.argv = sys.argv[1:]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        pk = peak()
        print(f"peak_bytes {pk} ({pk / 1e6:.2f} MB)", flush=True)
        with (WORK / "rss.log").open("a", encoding="utf-8") as fh:
            print(pk, *sys.argv, file=fh)
        assert pk < 300_000_000, f"Peak RSS {pk} exceeded 300 MB safety limit!"
