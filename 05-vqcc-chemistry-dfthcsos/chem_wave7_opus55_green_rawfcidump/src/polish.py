# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""Python driver for the exact two-body word polish (polish2b.cc) + GPU weight refits."""
from __future__ import annotations

import ctypes
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from common import N, P, PAIR, SCALE
from core import factor_index
from fit import e2sq, refit_weights

HERE = Path(__file__).resolve().parent


def build_lib(force=False) -> Path:
    dll = HERE / "polish2b.dll"
    src = HERE / "polish2b.cc"
    if force or not dll.exists() or dll.stat().st_mtime < src.stat().st_mtime:
        gxx = os.environ.get("CXX", "g++")
        subprocess.check_call([gxx, "-O3", "-march=native", "-ffast-math", "-fno-finite-math-only",
                               "-shared", "-static-libgcc", "-static-libstdc++", "-o", str(dll), str(src)])
    return dll


_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        _LIB = ctypes.CDLL(str(build_lib()))
        f = _LIB.polish_sweep
        f.restype = ctypes.c_int
        dp = ctypes.POINTER(ctypes.c_double)
        ip = ctypes.POINTER(ctypes.c_int)
        f.argtypes = [ctypes.c_int] * 7 + [dp, dp, dp, dp, ip, ip, ip, dp, ctypes.c_int, ctypes.c_int,
                                           ctypes.c_double, ip, ctypes.c_int, ctypes.c_void_p, dp]
    return _LIB


def _p(a, t=ctypes.c_double):
    return a.ctypes.data_as(ctypes.POINTER(t))


class TwoBodyState:
    def __init__(self, core, words, w, brot=7):
        self.core = core
        self.brot = brot
        self.R, self.B, self.C = w.shape
        self.words = np.ascontiguousarray(words, dtype=np.int32)
        self.theta = np.ascontiguousarray(np.pi * self.words / (1 << (brot - 1)), dtype=np.float64)
        self.w = np.ascontiguousarray(w, dtype=np.float64)
        self.fidx = np.ascontiguousarray(factor_index(core.edges), dtype=np.int32)
        self.pair = np.ascontiguousarray(PAIR, dtype=np.int32)
        self.scale = np.ascontiguousarray(SCALE, dtype=np.float64)
        self.recompute()

    def X_gpu(self, dtype=torch.float64):
        th = torch.as_tensor(self.theta, device=self.core.dev, dtype=dtype)
        Pk = self.core.pack(self.core.decode(th))
        return Pk, self.core.xmat(Pk, torch.as_tensor(self.w, device=self.core.dev, dtype=dtype))

    def recompute(self):
        with torch.no_grad():
            Pk, X = self.X_gpu()
            D = X @ X.T - self.core.G64
            self.e2 = float(torch.linalg.norm(D))
            self.D = np.ascontiguousarray(D.cpu().numpy())
            self.X = np.ascontiguousarray(X.T.cpu().numpy())  # (R*C, P)

    def refit(self, iters=300, nonneg=True, log=None):
        Pk, _ = self.X_gpu(torch.float32)
        w0 = torch.as_tensor(self.w, device=self.core.dev, dtype=torch.float32)
        w, e = refit_weights(self.core, Pk, w0, iters=iters, nonneg=nonneg, log=log)
        self.w = np.ascontiguousarray(w.double().cpu().numpy())
        self.recompute()
        return self.e2

    def sweep(self, radius=2, tol=1e-14, order=None, frozen=None):
        L = lib()
        R, B, C = self.R, self.B, self.C
        if order is None:
            order = np.arange(R * B, dtype=np.int32)
        order = np.ascontiguousarray(order, dtype=np.int32)
        stats = np.zeros(2)
        fz = None if frozen is None else np.ascontiguousarray(frozen, dtype=np.uint8)
        n = L.polish_sweep(R, B, C, N, N - 1, self.fidx.shape[1], P,
                           _p(self.D), _p(self.X), _p(self.w), _p(self.theta),
                           _p(self.words, ctypes.c_int), _p(self.fidx, ctypes.c_int),
                           _p(self.pair, ctypes.c_int), _p(self.scale),
                           self.brot, radius, tol, _p(order, ctypes.c_int), len(order),
                           None if fz is None else fz.ctypes.data_as(ctypes.c_void_p), _p(stats))
        pred = float(stats[0])
        old = self.e2
        self.recompute()  # exact re-anchor (also guards drift)
        return n, old, self.e2, pred


def polish_two_body(core, words, w, sweeps=10, radius=2, refit_iters=300, nonneg=True, log=print, seed=0):
    st = TwoBodyState(core, words, w)
    rng = np.random.default_rng(seed)
    log(f"[polish2b] start e2 {1e3*st.e2:.4f} mHa")
    for s in range(sweeps):
        t0 = time.time()
        order = rng.permutation(st.R * st.B).astype(np.int32)
        n, old, new, pred = st.sweep(radius=radius, order=order)
        e_ref = st.refit(iters=refit_iters, nonneg=nonneg)
        log(f"[polish2b] sweep {s}: moves {n} e2 {1e3*old:.4f} -> {1e3*new:.4f} (pred d(e2^2) {pred:.3e})"
            f" -> refit {1e3*e_ref:.4f} mHa ({time.time()-t0:.1f}s)")
        if n == 0:
            break
    return st
