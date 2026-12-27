# SPDX-License-Identifier: Apache-2.0
"""Process guard: CPU only, bounded RAM and threads, low priority, pinned official inputs.

Import this module before numpy or torch.
"""
import ctypes
import hashlib
import os
import sys
from pathlib import Path

THREADS = int(os.environ.get("BASIN_THREADS", "6"))
MEM_GIB = float(os.environ.get("BASIN_MEM_GIB", "2.4"))
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")  # do not spin on a shared machine
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = str(THREADS)

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
LOGS = ROOT / "logs"
OFFICIAL = Path(
    os.environ.get("DFTHCSOS", ROOT.parents[1] / "data" / "official" / "verifiers" / "dfthcsos")
)

# SHA-256 of the task files this study relies on. A mismatch stops the run.
PINS = {
    "verify.py": "0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d",
    "scoreinfra/costs_prepare.py": "7f1e190c42fc5325f3e6689fbbef51f95b0cb12f1c828cda92b6c088e72206da",
    "scoreinfra/dfthc_math.py": "ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8",
    "scoreinfra/reference.py": "a2d5a63191d655729e29f0fde1e85fe4630bf896a91a63bb894d8d7daf71ed39",
}


def cap_memory(gib: float) -> bool:
    """Put this process in a job object with a hard per-process commit limit."""
    if os.name != "nt":
        import resource

        lim = int(gib * 2**30)
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
        return True
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class Io(ctypes.Structure):
        _fields_ = [(f"c{k}", ctypes.c_uint64) for k in range(6)]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("Basic", Basic),
            ("IoInfo", Io),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    if os.environ.get("BASIN_PRIORITY") != "normal":
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)  # BELOW_NORMAL
    job = k32.CreateJobObjectW(None, None)
    info = Extended()
    info.Basic.LimitFlags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    info.ProcessMemoryLimit = int(gib * 2**30)
    ok = k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
    ok = ok and k32.AssignProcessToJobObject(job, k32.GetCurrentProcess())
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())
    cap_memory.handle = job  # keep the handle alive
    return True


def peak_gib() -> float:
    """Peak committed bytes of this process, in GiB."""
    if os.name != "nt":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t)
            for n in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
            )
        ]

    c = Counters()
    c.cb = ctypes.sizeof(c)
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    peak_gib.resident = c.PeakWorkingSetSize / 2**30  # the part that was in RAM
    return c.PeakPagefileUsage / 2**30


def check_official() -> dict:
    seen = {}
    for name, want in PINS.items():
        got = hashlib.sha256((OFFICIAL / name).read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"official file changed: {name} {got}")
        seen[name] = got
    return seen


cap_memory(MEM_GIB)
OFFICIAL_SHA = check_official()
if str(OFFICIAL.parent) not in sys.path:
    sys.path.insert(0, str(OFFICIAL.parent))
sys.dont_write_bytecode = True
WORK.mkdir(exist_ok=True)
LOGS.mkdir(exist_ok=True)
