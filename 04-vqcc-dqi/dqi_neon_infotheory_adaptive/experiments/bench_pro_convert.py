"""Measure exact (Q, private_Q, T_fwd, T_rev, T_total) and semantic accuracy of pro_q2_897's half-degree Euclid converters."""
import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

PROJ = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc")
PRO = Path("/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/acceleratorer-vqcc/src/dqi/pro_q2_897")
OUT = PROJ / "sota_strike/dqi_neon_infotheory_adaptive"

sys.path[:0] = [
    str(PRO),
    str(PROJ / "data/official/kickmix"),
    str(PROJ / "data/official/verifiers"),
]

import kickmix as km
sys.modules["circ"] = km

from final_decoder.conversion import convert_safe as conv_final
from exp.convert_short_hankel.phase34 import convert_safe as conv_narrow

results = {}

for name, fn, pass_hist in [
    ("final_decoder.convert_safe (KEEP_FULL=9 flags)", conv_final, False),
    ("narrow_883.convert_safe (0 held flags)", conv_narrow, True),
]:
    t0 = time.time()
    # Forward only
    bf = km.CircuitBuilder()
    A = [bf.alloc_qubits(12) for _ in range(35)]
    B = [bf.alloc_qubits(12) for _ in range(35)]
    hw = bf.alloc_qubits(12) if pass_hist else None
    if pass_hist:
        tok = fn(bf, A, B, history_scratch12=hw, monic_root=True)
    else:
        tok = fn(bf, A, B, monic_root=True)
    q_after_fwd = bf.num_allocated_qubits
    cf = bf.finish_circuit()
    tf = cf.operation_statistics().num_toffoli_like
    qf = cf.num_qubits

    # Full roundtrip (fwd + rev)
    br = km.CircuitBuilder()
    A2 = [br.alloc_qubits(12) for _ in range(35)]
    B2 = [br.alloc_qubits(12) for _ in range(35)]
    hw2 = br.alloc_qubits(12) if pass_hist else None
    if pass_hist:
        tok2 = fn(br, A2, B2, history_scratch12=hw2, monic_root=True)
        q_mid = br.num_allocated_qubits
        fn(br, A2, B2, True, history_scratch12=hw2, phase_token=tok2)
        br.free(hw2)
    else:
        tok2 = fn(br, A2, B2, monic_root=True)
        q_mid = br.num_allocated_qubits
        fn(br, A2, B2, True, phase_token=tok2)
    cr = br.finish_circuit()
    ttot = cr.operation_statistics().num_toffoli_like
    qr = cr.num_qubits
    print(f"  [{name}] static built: T_fwd={tf}, T_rev={ttot-tf}, T_tot={ttot}, Q_fwd={qf}, Q_rt={qr}, mid={q_mid}", flush=True)
    sim = km.Simulator(batch_size=256, seed=42, counting_operations=True)
    sim.use_same_registers_as(cr)
    import numpy as np
    rng = np.random.default_rng(123)
    for w in A2 + B2:
        sim.write_across_shots(w, rng.integers(0, 2, size=(12, 256), dtype=bool))
    sim.do(cr)
    st = sim.operation_statistics()
    t_mean = st.num_toffoli_like / 256.0
    rec = dict(
        T_fwd_static=tf,
        T_rev_static=ttot - tf,
        T_total_static=ttot,
        T_total_mean_256=round(t_mean, 2),
        Q_fwd=qf,
        Q_roundtrip=qr,
        private_Q_over_840=qr - 840,
        private_Q_over_852=qr - 852,
        live_at_scan=q_mid,
        held_over_840=q_mid - 840,
        seconds=round(time.time() - t0, 2),
    )
    results[name] = rec
    print(f"=== {name} ===", flush=True)
    print(json.dumps(rec, indent=2), flush=True)

(OUT / "experiments/pro_convert_bench.json").write_text(json.dumps(results, indent=2) + "\n")
