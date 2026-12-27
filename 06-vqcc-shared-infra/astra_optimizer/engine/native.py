"""Checked adapter for the optional 2048-lane C++ simulator."""
import ctypes as ct
from pathlib import Path
import os
import subprocess
import struct
import numpy as np

from . import DirtyWire

ROOT = Path(__file__).resolve().parent
LIB = ROOT / ("replay.dll" if os.name == "nt" else "replay.so")


def build():
    tmp = ROOT.parent/".temp"
    tmp.mkdir(exist_ok=True)
    env = dict(os.environ, TEMP=str(tmp), TMP=str(tmp), TMPDIR=str(tmp))
    args = ["g++", "-std=c++20", "-O3", "-march=native", "-shared",
            "-static" if os.name == "nt" else "-fPIC",
            str(ROOT/"replay.cpp"), "-o", str(LIB)]
    subprocess.run(args, check=True, env=env)


class Replay:
    def __init__(self, width, gates):
        if not 0 < width < 64:
            raise ValueError("width")
        self.lib = ct.CDLL(str(LIB))
        self.run = self.lib.astra_run
        self.run.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                             ct.c_void_p, ct.c_int, ct.c_void_p]
        self.run.restype = ct.c_int
        self.width = width
        live, pending = set(range(width)), set()
        self.nq, self.nb = width, 0
        data = bytearray()

        def put(code, a=0, b=0, t=0, angle=0):
            data.extend(struct.pack("<iiiiQ", code, a, b, t, angle % (1 << 64)))

        def require(*wires):
            if len(set(wires)) != len(wires) or any(t not in live for t in wires):
                raise ValueError("invalid wire")

        for g in gates:
            op, t = g[:2]
            if op == "ALLOC":
                if t in live or not width <= t < 100000:
                    raise ValueError("allocation")
                self.nq = max(self.nq, t+1)
                live.add(t)
                put(0, t=t)
            elif op == "FREE":
                require(t)
                if t < width:
                    raise ValueError("free input")
                live.remove(t)
                put(0, t=t)
            elif op == "HMR":
                require(t)
                if g[2] in pending or not 0 <= g[2] < 100000:
                    raise ValueError("invalid feedback slot")
                pending.add(g[2])
                self.nb = max(self.nb, g[2]+1)
                put(6, a=t, t=g[2])
            elif op == "CZ_IF":
                require(t, g[2])
                if g[3] not in pending:
                    raise ValueError("missing feedback bit")
                put(7, t, g[2], g[3])
            elif op == "CHECK":
                pending.remove(t)
                put(8, t=t)
            elif op == "PG":
                require(*g[1:])
                for j, r in enumerate(g[1:]):
                    put(9, t=r, angle=1 << (65-len(g)+j))
            elif op in ("RZ", "T", "TDG"):
                require(t)
                put(9, t=t, angle=g[2] if op == "RZ" else (1 if op == "T" else -1) << 61)
            else:
                require(*g[1:])
                if op == "X":
                    put(1, t=t)
                elif op == "CX":
                    put(2, a=t, t=g[2])
                else:
                    put({"CCX": 3, "AND": 4, "AND_DAG": 5}[op], *g[1:])
        if pending or live != set(range(width)):
            raise ValueError("unbalanced circuit")
        self.program = bytes(data)

    def __call__(self, inputs):
        x = np.require(inputs, dtype=np.uint64, requirements=["C", "A"])
        if x.ndim != 1 or not 0 < x.size < 2**30 or np.any(x >= 1 << self.width):
            raise ValueError("inputs")
        out = np.empty_like(x)
        err = self.run(self.program, len(self.program)//24, self.width, self.nq, self.nb,
                       x.ctypes.data, x.size, out.ctypes.data)
        if err:
            raise DirtyWire(f"replay failure at instruction {err}" if err > 0 else
                            f"input q{-err-1} changed")
        return out


if __name__ == "__main__":
    build()
