# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""Python driver for the two-body simulated annealing engine (sa2b.cc)."""
from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from common import N, P, PAIR, SCALE
from core import factor_index
from fit import E2Loss, refit_weights

HERE = Path(__file__).resolve().parent
_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        dll, src = HERE / "sa2b.dll", HERE / "sa2b.cc"
        if not dll.exists() or dll.stat().st_mtime < src.stat().st_mtime:
            subprocess.check_call([os.environ.get("CXX", "g++"), "-O3", "-march=native", "-ffast-math",
                                   "-fno-finite-math-only", "-shared", "-static", "-o", str(dll), str(src)])
        _LIB = ctypes.CDLL(str(dll))
        f = _LIB.sa_twobody
        f.restype = ctypes.c_double
        dp = ctypes.POINTER(ctypes.c_double)
        ip = ctypes.POINTER(ctypes.c_int)
        f.argtypes = [ctypes.c_int] * 8 + [dp, dp, dp, dp, ctypes.c_double, dp, ip, ip, ip, dp, ctypes.c_longlong, ctypes.c_double,
                                           ctypes.c_double, ctypes.c_int, ctypes.c_ulonglong, ctypes.c_double, dp, ip,
                                           ctypes.c_double, ctypes.POINTER(ctypes.c_longlong)]
    return _LIB


class SA2:
    def __init__(self, core, words, w, brot=7):
        self.core = core
        self.brot = brot
        self.h = np.pi / (1 << (brot - 1))
        self.words = np.ascontiguousarray(np.asarray(words), dtype=np.int32)
        self.R, self.B, self.T = self.words.shape
        self.w = np.ascontiguousarray(np.asarray(w, dtype=np.float64))
        self.C = self.w.shape[2]
        self.G = np.ascontiguousarray(core.G64.cpu().numpy())
        self.fidx = np.ascontiguousarray(factor_index(core.edges), dtype=np.int32)
        self.pair = np.ascontiguousarray(PAIR, dtype=np.int32)
        self.scale = np.ascontiguousarray(SCALE, dtype=np.float64)
        self.recompute()

    def recompute(self):
        with torch.no_grad():
            th = torch.as_tensor(self.words, device=self.core.dev, dtype=torch.float64) * self.h
            Pk = self.core.pack(self.core.decode(th))
            X = torch.matmul(torch.as_tensor(self.w, device=self.core.dev).transpose(1, 2), Pk).reshape(-1, P)
            self.e2 = float(torch.sqrt(E2Loss.apply(X.T.contiguous(), self.core.G64)))
            self.X = np.ascontiguousarray(X.cpu().numpy())
            self.K = np.ascontiguousarray((X @ X.T).cpu().numpy())
            self.GX = np.ascontiguousarray((X @ self.core.G64).cpu().numpy())
        return self.e2

    def refit(self, iters=200, nonneg=True):
        with torch.no_grad():
            th = torch.as_tensor(self.words, device=self.core.dev, dtype=torch.float32) * self.h
            Pk = self.core.pack(self.core.decode(th))
        w, e = refit_weights(self.core, Pk, torch.as_tensor(self.w, device=self.core.dev, dtype=torch.float32),
                             iters=iters, nonneg=nonneg)
        self.w = np.ascontiguousarray(w.double().cpu().numpy())
        return self.recompute()

    def anneal(self, nsteps, T0, T1, max_step=2, seed=1, amp_thr=1e-7, trunc=1e-9):
        L = lib()
        dp = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        ip = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        best_words = np.zeros_like(self.words)
        best = np.zeros(1)
        stats = np.zeros(2, dtype=np.int64)
        L.sa_twobody(self.R, self.B, self.C, N, self.T, self.fidx.shape[1], P, self.brot,
                     dp(self.G), dp(self.X), dp(self.K), dp(self.GX), trunc, dp(self.w), ip(self.words), ip(self.fidx), ip(self.pair),
                     dp(self.scale), int(nsteps), T0, T1, max_step, seed, float(self.e2 ** 2), dp(best),
                     ip(best_words), amp_thr, stats.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)))
        self.words = best_words
        pred = float(np.sqrt(max(best[0], 0)))
        e = self.recompute()
        return e, pred, int(stats[0]), int(stats[1])
