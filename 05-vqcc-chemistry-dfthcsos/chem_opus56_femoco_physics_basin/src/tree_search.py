# SPDX-License-Identifier: Apache-2.0
"""Front end for tree_search.cc: trees minimizing log2(H + floor) + lin * H, or the saturating cost H / (1 + H / sat)."""
import femoco as f
import guard
import trees

import ctypes
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

SRC = guard.ROOT / "src" / "tree_search.cc"
DLL = guard.WORK / f"tree-{hashlib.sha256(SRC.read_bytes()).hexdigest()[:12]}.dll"
if not DLL.exists():
    subprocess.run(["g++", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-std=c++17", "-shared", str(SRC), "-o", str(DLL)], check=True)
os.add_dll_directory(str(Path(shutil.which("g++")).resolve().parent))
_lib = ctypes.CDLL(str(DLL))
_lib.regraft.restype = ctypes.c_double


def search(u, s, lin=0.0, floor=trees.FLOOR, sat=0.0, start=None, kicks=0, strength=4, seed=0):
    k = (4.0 * s**2)[:, None]
    mass = np.ascontiguousarray(u**2 * k, np.float32)
    t = trees.Tree.from_edges(trees.starter() if start is None else start)
    ids = {x: i for i, x in enumerate(sorted(t.kids))}
    kids = np.zeros((75, 2), np.int32)
    for x, i in ids.items():
        kids[i] = [c if c < 76 else 76 + ids[c] for c in t.kids[x]]
    root = ctypes.c_int32(76 + ids[t.root])
    c = _lib.regraft(mass.ctypes.data_as(ctypes.c_void_p), len(u), ctypes.c_float(lin), ctypes.c_float(floor), ctypes.c_float(sat),
                     kids.ctypes.data_as(ctypes.c_void_p), ctypes.byref(root), kicks, strength, ctypes.c_uint32(seed))
    out = trees.Tree({76 + i: [int(a), int(b)] for i, (a, b) in enumerate(kids)}, int(root.value))
    return out.edges(), c / u.shape[0] / 75
