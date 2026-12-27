# SPDX-License-Identifier: Apache-2.0
"""5-second exact benchmark of pro_q2_897's final_decoder/conversion.py (convert_safe fwd+rev):
Measures exact Q, static_T, mean_T (256 shots), WITH and WITHOUT hankel, AND breaks down
pre / post / hankel / q_post / border!
"""
import importlib.util
import sys
import time
from pathlib import Path
import numpy as np

t0 = time.time()
import kickmix as km
sys.modules["circ"] = km

KIT = Path("/tmp/pro_q2_897_work/kit")
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(KIT / "exp/convert"))
sys.path.insert(0, str(KIT / "exp/decoder"))

from final_decoder.conversion import convert_safe, short
from exp.convert.kernels import hankel

def bench_convert(skip_hankel=False):
    b = km.CircuitBuilder()
    A = [b.alloc_qubits(12) for _ in range(35)]
    B = [b.alloc_qubits(12) for _ in range(35)]
    # Pad to 865 qubits to match QV2 live bank!
    pad = b.alloc_qubits(865 - 70 * 12)
    orig_h = short["old"].hankel
    if skip_hankel:
        short["old"].hankel = lambda *a, **k: None
    try:
        tok = convert_safe(b, A, B, False, monic_root=True)
        c_fwd = None
        convert_safe(b, A, B, True, phase_token=tok)
    finally:
        short["old"].hankel = orig_h
    c = b.finish_circuit()
    st = c.operation_statistics()
    # Run 64 random valid shots to get exact mean T!
    sim = km.Simulator(batch_size=64, seed=42, counting_operations=True)
    sim.use_same_registers_as(c)
    rng = np.random.default_rng(12345)
    for r in A + B:
        vals = rng.integers(0, 2, (12, 64), dtype=bool)
        sim.write_across_shots(r, vals)
    sim.do(c)
    mt = sim.operation_statistics().num_toffoli_like / 64.0
    print(f"[skip_hankel={str(skip_hankel):5s}] peak_Q={c.num_qubits} (extra={c.num_qubits-865}) static_T={st.num_toffoli_like:,} mean_T={mt:,.1f} ops={len(c):,}", flush=True)

# Also measure hankel alone!
bh = km.CircuitBuilder()
Ah = [bh.alloc_qubits(12) for _ in range(34)]
Bh = [bh.alloc_qubits(12) for _ in range(34)]
hankel(bh, Bh, Ah)
ch = bh.finish_circuit()
print(f"[hankel alone (1 dir)] extra_Q={ch.num_qubits - 68*12} static_T={ch.operation_statistics().num_toffoli_like:,}", flush=True)

bench_convert(skip_hankel=False)
bench_convert(skip_hankel=True)
print(f"Done in {time.time()-t0:.1f}s", flush=True)
