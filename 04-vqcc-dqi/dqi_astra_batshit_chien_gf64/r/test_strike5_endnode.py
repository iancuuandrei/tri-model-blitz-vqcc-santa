# SPDX-License-Identifier: Apache-2.0
"""Standalone Kickmix unit test for Strike 5 (SeqEnd.forward + fused sg/Ui SeqEnd.reverse)."""
import os, sys
from pathlib import Path
import numpy as np
import kickmix as km

ROOT = Path(__file__).resolve().parent
src = ROOT / 'stack/conf_build/dqi_source/src'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(src / 'controller_work/after_v3/integration_v7'))
os.chdir(src)
import v7_pipeline as V7
V7.configure()
sys.path.insert(0, str(ROOT / 'stack/fixed_input/runs/20261119T020000Z-dqi-peak'))
sys.path.insert(0, str(ROOT / 'stack/code'))

import compact_inverse22 as ci
import neon_kernels as neon
import endnode as EN
import confluent_ext as CE
from quantum_reciprocal import bit_matrix

ci.compact_inverse_twelve = neon.compact_inverse_twelve_61

# Build full SeqEnd.forward + SeqEnd.reverse round-trip at EXACT entryQ = 865!
b = km.CircuitBuilder()
b.set_max_qubits(889)
heads = [b.create_quantum_register(24, f'H{i}') for i in range(33)]
S66, S67, S68, S69, lam = [b.create_quantum_register(12, k) for k in ('S66', 'S67', 'S68', 'S69', 'lam')]
pad = b.create_quantum_register(865 - 33 * 24 - 60, 'pad')
assert b.num_allocated_qubits == 865

seq = EN.SeqEnd(CE.SLOT_NODE, V7.P.Tail)
N, D, R = seq.forward(b, heads, S66, S67, S68, S69, lam)
seq.reverse(b, heads, N, D, R)
c = b.finish_circuit()
st = c.operation_statistics()
print(f"SeqEnd fwd+rev: Q={c.num_qubits}, static_T={st.num_toffoli_like}", flush=True)
assert c.num_qubits <= 889

rng = np.random.default_rng(310005)
shots = 1024
h_vals = rng.integers(0, 1 << 24, (33, shots), dtype=np.int64)
s_vals = rng.integers(0, 1 << 12, (5, shots), dtype=np.int64)
# Inject singular edge cases covering lam==0, S66==0, all-S==0, all-H==0!
s_vals[4, :32] = 0
s_vals[0, 32:64] = 0
s_vals[:, 64:96] = 0
h_vals[:, 96:128] = 0
p_vals = rng.integers(0, 2, (len(pad), shots), dtype=bool)
sig = km.array([*(q for h in heads for q in h), *S66, *S67, *S68, *S69, *lam, *pad])
ins = np.concatenate([*(bit_matrix(h_vals[i], 24) for i in range(33)),
                      *(bit_matrix(s_vals[i], 12) for i in range(5)), p_vals])
anc = [km.q(i) for i in range(865, c.num_qubits)]

for seed in (3, 17):
    sim = km.Simulator(batch_size=shots, seed=seed, counting_operations=True)
    sim.use_same_registers_as(c)
    sim.write_across_shots(sig, ins)
    sim.do(c)
    ve = int(np.any(sim.read_across_shots(sig) ^ ins, axis=0).sum())
    se = int(np.any(sim.read_across_shots(anc), axis=0).sum())
    pe = int(sim.read_phase_flipped_across_shots().sum())
    mean_t = sim.operation_statistics().num_toffoli_like / shots
    print(f"  seed={seed}: ve={ve} se={se} pe={pe} mean_T={mean_t:.2f}", flush=True)
    assert ve == 0 and se == 0 and pe == 0
print("[PASS] Strike 5 SeqEnd.forward + fused sg/Ui SeqEnd.reverse PASSED 100% (1024 shots x 2 seeds)!", flush=True)
