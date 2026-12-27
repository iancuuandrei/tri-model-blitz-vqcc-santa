# SPDX-License-Identifier: Apache-2.0
"""Fast stage-by-stage static Toffoli & peak-qubit profiler for Apache-2.0 pro_q2_897."""
import importlib.util
import json
import sys
import time
from pathlib import Path

KIT = Path("/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/acceleratorer-vqcc/src/dqi/pro_q2_897")
import kickmix as km
sys.modules["circ"] = km

t0 = time.time()
spec = importlib.util.spec_from_file_location("decoder_under_test", KIT / "final_decoder" / "decode.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["decoder_under_test"] = mod
spec.loader.exec_module(mod)

class StageMeter:
    def __init__(self, inner):
        self._b = inner
        self.stack = []
        self.stages = {}
        self.order = []
        self.t_count = 0
        self.max_q = 0
        self.cur_q = 0

    def _note_q(self):
        q = self._b.num_allocated_qubits
        if q > self.max_q:
            self.max_q = q
        for name in self.stack:
            st = self.stages[name]
            if q > st["peak_q"]:
                st["peak_q"] = q

    def mark(self, name):
        meter = self
        class _Ctx:
            def __enter__(self_c):
                if name not in meter.stages:
                    meter.stages[name] = dict(t=0, peak_q=meter._b.num_allocated_qubits, entry_q=meter._b.num_allocated_qubits, calls=0)
                    meter.order.append(name)
                meter.stages[name]["calls"] += 1
                meter.stack.append(name)
                self_c._start_t = meter.t_count
                return self_c
            def __exit__(self_c, *a):
                dt = meter.t_count - self_c._start_t
                meter.stages[name]["t"] += dt
                meter.stages[name]["exit_q"] = meter._b.num_allocated_qubits
                meter.stack.pop()
        return _Ctx()

    def alloc_qubits(self, n):
        r = self._b.alloc_qubits(n)
        self._note_q()
        return r

    def free(self, x):
        return self._b.free(x)

    def _charge(self, fn_name, *args, **kw):
        # Count quantum Toffoli-like ops (CCX, CCZ, CSWAP, init_and, del_and)
        fn = getattr(self._b, fn_name)
        r = fn(*args, **kw)
        if fn_name in ("ccx", "cswap", "init_and", "ccz"):
            # Only charge if all controls/targets are quantum (not classical bits)
            # In kickmix, ccz(q, q, cbit) or ccx(cbit, q, q) is Clifford!
            # Rough check: count every ccx/cswap/init_and/ccz where >= 3 qubit operands
            q_ops = 0
            for a in args:
                if isinstance(a, km.q):
                    q_ops += 1
                elif isinstance(a, (list, tuple, km.array)) and len(a) and isinstance(a[0], km.q):
                    q_ops += 1
            if fn_name == "cswap":
                # cswap(ctrl, a, b) where a, b are arrays or qubits
                w = len(args[1]) if hasattr(args[1], "__len__") else 1
                self.t_count += w
            elif fn_name == "init_and":
                self.t_count += 1
            elif fn_name in ("ccx", "ccz"):
                if q_ops == 3:
                    # Could be broadcasted over arrays
                    lens = [len(a) for a in args if hasattr(a, "__len__")]
                    w = max(lens) if lens else 1
                    self.t_count += w
        return r

    def ccx(self, *a, **k): return self._charge("ccx", *a, **k)
    def ccz(self, *a, **k): return self._charge("ccz", *a, **k)
    def cswap(self, *a, **k): return self._charge("cswap", *a, **k)
    def init_and(self, *a, **k): return self._charge("init_and", *a, **k)

    def __getattr__(self, name):
        return getattr(self._b, name)

b = StageMeter(km.CircuitBuilder())
S = [b.alloc_qubits(12) for _ in range(70)]
E = [b.alloc_bits(12) for _ in range(4095)]
mod.decode(b, S, E)
c = b._b.finish_circuit()
st = c.operation_statistics()
print(f"BUILT pro_q2_897 in {time.time()-t0:.1f}s: Q={c.num_qubits}, static_T={st.num_toffoli_like:,}, ops={len(c):,}", flush=True)
top_stages = ["mask_projection", "initial", "extract", "synthesis", "convert", "scan", "unconvert", "unsynthesis", "unextract", "uninitial", "restore_masks"]
tot_top = 0
for s in top_stages:
    if s in b.stages:
        d = b.stages[s]
        tot_top += d["t"]
        print(f"  {s:18s}: est_T={d['t']:7,d}  entryQ={d['entry_q']:3d}  peakQ={d['peak_q']:3d}  exitQ={d['exit_q']:3d}")
print(f"  {'SUM(top)':18s}: est_T={tot_top:7,d} (exact kickmix static_T={st.num_toffoli_like:,})")
# Estimate 0-error score: 1.191260 * Q^2 * T
est_score = 1.191260 * (c.num_qubits ** 2) * st.num_toffoli_like / 1e9
print(f"  Raw 0-err score @ Q={c.num_qubits}: {est_score:.3f}B (before retain_5778!)")
