# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the Chair-3 (Fable) Round-1 diagnostics.

CPU only, single thread, no multiprocessing, no circuit files.  Every script calls
`finish()` at exit, which prints the peak working set and fails if it exceeds 200 MB.
GF(2^12) = F_2[x]/(0x1053) with primitive element 2 (the official km.GF2Field(12)).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import ctypes
import json
import sys
import time

RAM_CAP_BYTES = 200 * 1024 * 1024
_T0 = time.time()


def peak_rss_bytes():
    """Peak working set of this process (Windows) or ru_maxrss (POSIX)."""
    if os.name == "nt":
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return -1
        return int(pmc.PeakWorkingSetSize)
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def finish(results=None, name=None):
    """Write the JSON receipt (if any), print resource use, enforce the RAM cap."""
    peak = peak_rss_bytes()
    wall = time.time() - _T0
    if results is not None and name:
        results = dict(results)
        results["_resources"] = dict(peak_rss_bytes=peak, wall_seconds=round(wall, 2), threads=1)
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "receipts")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, name), "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=1, sort_keys=True)
    print(f"[resources] peak RSS {peak / 2**20:.1f} MiB, wall {wall:.1f} s, single thread")
    if peak > RAM_CAP_BYTES:
        print("RAM CAP EXCEEDED", file=sys.stderr)
        sys.exit(3)


# ---------------------------------------------------------------- GF(2^12)
MOD = 0x1053
Q = 4096
ORDER = Q - 1
EXP = [0] * (2 * ORDER)
LOG = [-1] * Q
_x = 1
for _i in range(ORDER):
    EXP[_i] = _x
    LOG[_x] = _i
    _x <<= 1
    if _x & Q:
        _x ^= MOD
EXP[ORDER:] = EXP[:ORDER]
assert len(set(EXP[:ORDER])) == ORDER, "2 is not primitive modulo 0x1053"


def mul(a, b):
    return EXP[LOG[a] + LOG[b]] if a and b else 0


def inv(a):
    if not a:
        raise ZeroDivisionError("GF inverse of zero")
    return EXP[ORDER - LOG[a]]


def div(a, b):
    return mul(a, inv(b))


def gpow(a, e):
    if a == 0:
        return 0 if e else 1
    return EXP[(LOG[a] * e) % ORDER]


def sqrt(a):
    return EXP[(LOG[a] * 2048) % ORDER] if a else 0


def trace(a):
    v = 0
    for _ in range(12):
        v ^= a
        a = mul(a, a)
    assert v in (0, 1)
    return v


# ---------------------------------------------------------------- polynomials over GF(2^12), low degree first
def trim(p):
    p = list(p)
    while p and p[-1] == 0:
        p.pop()
    return p


def padd(a, b):
    n = max(len(a), len(b))
    return trim([(a[i] if i < len(a) else 0) ^ (b[i] if i < len(b) else 0) for i in range(n)])


def pmul(a, b):
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            lx = LOG[x]
            for j, y in enumerate(b):
                if y:
                    out[i + j] ^= EXP[lx + LOG[y]]
    return trim(out)


def pscale(a, c):
    return trim([mul(x, c) for x in a])


def pdivmod(a, b):
    a, b = trim(a), trim(b)
    if not b:
        raise ZeroDivisionError("polynomial division by zero")
    q = [0] * max(0, len(a) - len(b) + 1)
    lead = inv(b[-1])
    while len(a) >= len(b):
        s = len(a) - len(b)
        f = mul(a[-1], lead)
        q[s] = f
        for i, x in enumerate(b):
            a[i + s] ^= mul(f, x)
        a = trim(a)
    return trim(q), a


def pmod(a, b):
    return pdivmod(a, b)[1]


def peval(p, x):
    v = 0
    for c in reversed(p):
        v = mul(v, x) ^ c
    return v


def pderiv(p):
    """Formal derivative in characteristic two: only odd-degree terms survive."""
    return trim([p[i] if i % 2 == 1 else 0 for i in range(1, len(p))])


def pgcdex(a, b):
    """Returns (g, u, v) with u*a + v*b = g (g not normalised)."""
    r0, r1 = trim(a), trim(b)
    u0, u1, v0, v1 = [1], [], [], [1]
    while r1:
        q, r = pdivmod(r0, r1)
        r0, r1 = r1, r
        u0, u1 = u1, padd(u0, pmul(q, u1))
        v0, v1 = v1, padd(v0, pmul(q, v1))
    return r0, u0, v0


def from_roots(roots):
    p = [1]
    for r in roots:
        p = pmul(p, [r, 1])
    return p
