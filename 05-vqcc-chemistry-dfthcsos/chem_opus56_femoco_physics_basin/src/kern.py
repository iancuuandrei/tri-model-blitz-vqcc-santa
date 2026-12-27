# SPDX-License-Identifier: Apache-2.0
"""ctypes front end for kern.cc (compiled on first use, keyed by source hash)."""
import guard

import ctypes
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

SRC = guard.ROOT / "src" / "kern.cc"
_tag = hashlib.sha256(SRC.read_bytes()).hexdigest()[:12]
DLL = guard.WORK / f"kern-{_tag}.dll"
if not DLL.exists():
    subprocess.run(["g++", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-std=c++17", "-shared",
                    str(SRC), "-o", str(DLL)], check=True)
os.add_dll_directory(str(Path(shutil.which("g++")).resolve().parent))  # libgomp, libstdc++
_lib = ctypes.CDLL(str(DLL))
N = 76
D = N * (N + 1) // 2


def _call(name, x, *args):
    getattr(_lib, f"{name}_{'f4' if x.dtype == np.float32 else 'f8'}")(*args)


def _p(a):
    return None if a is None else a.ctypes.data_as(ctypes.c_void_p)


def _c(a, dtype=None):
    return np.ascontiguousarray(a, dtype)


def frames(theta, edges, tangents=True):
    theta = _c(theta)
    e = _c(edges, np.int32)
    r = len(theta)
    u = np.empty((r, N), theta.dtype)
    t = np.empty((r, N - 1, N), theta.dtype) if tangents else None
    _call("frames", theta, _p(theta), _p(e), ctypes.c_int64(r), N, _p(u), _p(t))
    return u, t


def project(u):
    u = _c(u)
    out = np.empty((len(u), D), u.dtype)
    _call("project", u, _p(u), ctypes.c_int64(len(u)), N, _p(out))
    return out


def dproject(u, v):
    u, v = _c(u), _c(v, u.dtype)
    out = np.empty((len(u), D), u.dtype)
    _call("dproject", u, _p(u), _p(v), ctypes.c_int64(len(u)), N, _p(out))
    return out


def pull(u, z):
    u, z = _c(u), _c(z, u.dtype)
    out = np.empty((len(u), N), u.dtype)
    _call("pull", u, _p(u), _p(z), ctypes.c_int64(len(u)), N, _p(out))
    return out


def tangent(t, d):
    t, d = _c(t), _c(d, t.dtype)
    out = np.empty((len(t), N), t.dtype)
    _call("tangent", t, _p(t), _p(d), ctypes.c_int64(len(t)), N, _p(out))
    return out


def cotangent(t, g):
    t, g = _c(t), _c(g, t.dtype)
    out = np.empty((len(t), N - 1), t.dtype)
    _call("cotangent", t, _p(t), _p(g), ctypes.c_int64(len(t)), N, _p(out))
    return out
