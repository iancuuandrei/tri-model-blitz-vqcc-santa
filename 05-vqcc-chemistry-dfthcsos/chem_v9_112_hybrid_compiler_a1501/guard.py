# SPDX-License-Identifier: Apache-2.0
"""Before numerical imports, cap this Windows job's private commit and working set."""

import ctypes as C, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    TEMP=str(ROOT),
    TMP=str(ROOT),
)
sys.dont_write_bytecode = True
if not __debug__:
    raise SystemExit("Run with assertions enabled")
standalone = Path(sys.argv[0]).name == "replay112.py"
K = C.WinDLL("kernel32", use_last_error=True)
K.CreateJobObjectW.restype = C.c_void_p
job = C.c_void_p(K.CreateJobObjectW(None, None))


def check(v):
    if not v:
        raise C.WinError(C.get_last_error())


# Win64 JOBOBJECT_EXTENDED_LIMIT_INFORMATION. Fields below are byte offsets.
assert C.sizeof(C.c_void_p) == 8
info = C.create_string_buffer(144)
C.c_uint32.from_buffer(info, 16).value = 0x200 | 0x100
C.c_size_t.from_buffer(info, 24).value = 0
C.c_size_t.from_buffer(info, 32).value = 0
C.c_size_t.from_buffer(info, 112).value = (
    260000000 if standalone else 220000000 if __name__ == "__main__" else 154000000
)
C.c_size_t.from_buffer(info, 120).value = (
    275000000 if standalone else 245000000 if __name__ == "__main__" else 162000000
)
check(K.SetInformationJobObject(job, 9, info, 144))
check(K.AssignProcessToJobObject(job, C.c_void_p(-1)))
check(
    K.SetProcessWorkingSetSizeEx(
        C.c_void_p(-1),
        C.c_size_t(1024**2),
        C.c_size_t(282000000 if standalone else 148000000),
        4,
    )
)


def peak_commit():
    check(K.QueryInformationJobObject(job, 9, info, 144, None))
    return C.c_size_t.from_buffer(info, 136).value


import psutil


def peak():
    w = psutil.Process().memory_info().peak_wset
    assert w < 300000000
    return w


if __name__ == "__main__":
    import runpy

    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
    print("peak", peak(), peak_commit())
