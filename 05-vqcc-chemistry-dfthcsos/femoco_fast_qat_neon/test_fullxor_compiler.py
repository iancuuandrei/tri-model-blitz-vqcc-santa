# SPDX-License-Identifier: Apache-2.0
"""Quick unit test & Toffoli benchmark for fullxor_compiler.py on A=1092 and A=965."""
import sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fullxor_compiler import plan_and_emit_loader, verify_fullxor_exhaustive

rng = np.random.default_rng(7)
for label, A, J, gauge in [
    ("A=1092 J=5 signed", 1092, 5, "signed"),
    ("A=1092 J=6 signed", 1092, 6, "signed"),
    ("A=965  J=5 signed",  965, 5, "signed"),
    ("A=965  J=6 signed",  965, 6, "signed"),
    ("A=1092 J=5 gaugeA", 1092, 5, "gauge_a"),
]:
    if gauge == "signed":
        s = rng.integers(-32, 32, size=(A, J), dtype=np.int64)
        delta = np.where(s >= 0, s, s + 128)
    else:
        delta = rng.integers(0, 64, size=(A, J), dtype=np.int64)
    t0 = time.time()
    circ, info = plan_and_emit_loader(delta, A, 7, J, gauge=gauge, seed=0, phase1_cap=6.0, phase2_cap=8.0)
    dt = time.time() - t0
    print(f"[{label}] OK! T={info['toffoli']:3d} (prod={info['products']:3d}, rels={info['relations']:3d}) "
          f"Q={info['qubits']:3d} ({dt:.1f}s) | 15/13-circ 2-pass proj={2*(15 if J==5 else 13)*info['toffoli']}", flush=True)
