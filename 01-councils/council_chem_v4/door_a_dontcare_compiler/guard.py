# SPDX-License-Identifier: Apache-2.0
"""Cap and serialize independent Windows CPU experiments in Chemistry Council 2."""
from pathlib import Path
import os
import sys
import runpy
import ctypes as C
import time
from ctypes import wintypes as W

assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("", "-1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
assert all(
    os.environ.get(key) == "1"
    for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]
)
base = Path(__file__).resolve().parent
script = Path(sys.argv[1]).resolve(strict=True)
assert script.is_relative_to(base) and script.suffix == ".py" and (script.parent != base or script.name == "check.py")
os.chdir(script.parent)
os.environ["TMP"] = os.environ["TEMP"] = str(script.parent)
job = runpy.run_path(str(base / "limit.py"))["limit_this_process"](850_000_000)

k = C.WinDLL("kernel32", use_last_error=True)
# Door A: cap the working set, including mapped FCIDUMP pages, below 650 MB.
k.SetProcessWorkingSetSizeEx.argtypes = [W.HANDLE, C.c_size_t, C.c_size_t, W.DWORD]
k.GetCurrentProcess.restype = W.HANDLE
if not k.SetProcessWorkingSetSizeEx(k.GetCurrentProcess(), 512*1024, 620_000_000, 4):
    raise C.WinError(C.get_last_error())
k.CreateMutexW.argtypes = [C.c_void_p, W.BOOL, W.LPCWSTR]
k.CreateMutexW.restype = W.HANDLE
k.WaitForSingleObject.argtypes = [W.HANDLE, W.DWORD]
k.WaitForSingleObject.restype = W.DWORD
k.ReleaseMutex.argtypes = [W.HANDLE]

chair = script.parent.name == "chair"
lock = k.CreateMutexW(None, False, "Local\\VQCC_CHEM_council_02_" + ("chair" if chair else "members"))
if not lock:
    raise C.WinError(C.get_last_error())
status = k.WaitForSingleObject(lock, 0xFFFFFFFF)
if status not in (0, 128):
    raise C.WinError(C.get_last_error())
try:
    import psutil

    ps = psutil.Process()
    ps.cpu_affinity([24] if 24 in ps.cpu_affinity() else ps.cpu_affinity()[:1])
    start = time.monotonic()
    sys.argv = sys.argv[1:]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")
    peak = ps.memory_info().peak_wset
    print("GUARD peak_RSS_bytes", peak, "time_s", round(time.monotonic() - start, 3), file=sys.stderr)
    assert peak < 650_000_000
finally:
    k.ReleaseMutex(lock)

