# SPDX-License-Identifier: Apache-2.0
"""Fast stage-by-stage profiler for Apache-2.0 pro_q2_897 (zero Python gate proxy, runs from /tmp ext4!)."""
import importlib.util
import sys
import time
from pathlib import Path

t0 = time.time()
print(f"[{time.time()-t0:.1f}s] starting pro_profile", flush=True)
import kickmix as km
sys.modules["circ"] = km
print(f"[{time.time()-t0:.1f}s] kickmix loaded", flush=True)

KIT = Path("/tmp/pro_q2_897_work/kit")
spec = importlib.util.spec_from_file_location("decoder_under_test", KIT / "final_decoder" / "decode.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["decoder_under_test"] = mod
spec.loader.exec_module(mod)
print(f"[{time.time()-t0:.1f}s] decoder module loaded", flush=True)

# Hook b.mark() ONLY (NOT individual gates!) using a thin subclass or method override?
# Even simpler: monkey-patch decode() stages directly!
b = km.CircuitBuilder()
S = [b.alloc_qubits(12) for _ in range(70)]
E = [b.alloc_bits(12) for _ in range(4095)]

# Measure each stage by calling decode() with a mark-wrapper ONLY on the top-level 11 stages!
stage_stats = []
orig_mark = b.mark
def timed_mark(name):
    ctx = orig_mark(name)
    class _W:
        def __enter__(self):
            self.t_enter = time.time()
            self.q_enter = b.num_allocated_qubits
            return ctx.__enter__()
        def __exit__(self, *a):
            r = ctx.__exit__(*a)
            if name in ("mask_projection", "initial", "extract", "synthesis", "convert", "scan", "unconvert", "unsynthesis", "unextract", "uninitial", "restore_masks"):
                print(f"  [{time.time()-t0:5.1f}s] stage {name:16s} done (dt={time.time()-self.t_enter:5.1f}s, entryQ={self.q_enter}, exitQ={b.num_allocated_qubits})", flush=True)
            return r
    return _W()

# Wait: CircuitBuilder is C++ pybind, cannot set attribute b.mark! Just run mod.decode directly on b and time it!
mod.decode(b, S, E)
print(f"[{time.time()-t0:.1f}s] decode() emitted, finishing circuit...", flush=True)
metadata = []
for i in range(70):
    metadata.append(f'REGISTER r{i} "S{i}"')
    metadata.extend(f'APPEND_TO_REGISTER q{12 * i + k} r{i}' for k in range(12))
for j in range(4095):
    metadata.append(f'REGISTER r{70 + j} "E{j}"')
    metadata.extend(f'APPEND_TO_REGISTER b{12 * j + k} r{70 + j}' for k in range(12))
c = km.Circuit('\n'.join(metadata)) + b.finish_circuit()
st = c.operation_statistics()
print(f"[{time.time()-t0:.1f}s] BUILT pro_q2_897: Q={c.num_qubits}, static_T={st.num_toffoli_like:,}, ops={len(c):,}, bits={c.num_bits:,}", flush=True)
est_score = 1.191260 * (c.num_qubits ** 2) * st.num_toffoli_like / 1e9
print(f"  Raw static 0-err score @ Q={c.num_qubits}: {est_score:.3f}B", flush=True)
OUT = Path("/tmp/pro_q2_897_work/pro_baseline.kmb")
c.to_file(str(OUT), format="kmb")
print(f"[{time.time()-t0:.1f}s] Saved {OUT} ({OUT.stat().st_size/1e6:.1f} MB)", flush=True)

# Also run a fast 256-shot kickmix-engine or stage breakdown from INFO_TAGs!
from kickmix_engine.dqi import DQITask
VER = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dqi/verify_submission_dqi.py"
task = DQITask(OUT, verifier_path=VER, num_shots=4096)
res = task.verify(salt="", threads=2, self_check=0)
print("4096-shot smoke:", {k: res.get(k) for k in ("status", "num_qubits", "value_errors", "phase_errors", "toffoli_count", "score")}, flush=True)
