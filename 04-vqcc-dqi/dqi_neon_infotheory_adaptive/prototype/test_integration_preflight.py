# SPDX-License-Identifier: Apache-2.0
"""Fast integration preflight for all Q=889 strikes before full DQI build."""
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "3"

PROJ = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc")
OUT = PROJ / "sota_strike/dqi_neon_infotheory_adaptive"
sys.path[:0] = [
    str(OUT / "prototype"),
    str(PROJ / "data/official/kickmix"),
    "/tmp/dqi_neon_m4/build/code",
    "/tmp/dqi_neon_m4/build/conf_build/dqi_source/src/controller_work/work/round2/milestone152/source",
    "/tmp/dqi_neon_m4/build/conf_build/dqi_source/src/controller_work/night_schedule",
    "/tmp/dqi_neon_m4/build/conf_build/dqi_source/src/controller_work/after_c5/arithmetic_t",
    "/tmp/dqi_neon_m4/build/conf_build/dqi_source/src/controller_work/night_c27/arithmetic",
    "/tmp/dqi_neon_m4/build/conf_build/dqi_source/src/controller_work/after_v3/k24",
    "/tmp/dqi_neon_m4/build/conf_build/dqi_source/src/controller_work/after_v3/k24/adaptive_gauge",
    "/tmp/dqi_neon_m4/build/conf_build/dqi_source/src/controller_work/after_v3/scan",
    "/tmp/dqi_neon_m4/build/conf_build/dqi_source/src/controller_work/night_c27/mask_gauge",
]

import kickmix as km
from quantum_reciprocal import bit_matrix
import neon_mbu_kernels as NK
import norm_division as ND

F12 = km.GF2Field(12)
rng = np.random.default_rng(2026)

# 1. Test norm_division with inverse6_init19 (19 T vs 20 T, peak scratch 19 <= 23!)
print("=== Preflight 1: norm_division.divide with inverse6_init19 ===", flush=True)
inv6_19 = NK._load_inv6_init19()

def _new_init(self, builder, beta):
    assert len(beta) == 12
    self.builder = builder; self.beta = beta; self.targets = []; self.closed = False
    self.info = ND.quadratic_basis(12)
    norm = self.make_norm()
    self.inverse = km.array(inv6_19(builder, norm))
    self.erase_norm(norm)

# Compare baseline vs patched
b0 = km.CircuitBuilder()
w0 = [b0.create_quantum_register(12, f"w{i}") for i in range(2)]
beta0 = b0.create_quantum_register(12, "beta")
ND.divide(b0, w0, beta0)
c0 = b0.finish_circuit()
t0 = c0.operation_statistics().num_toffoli_like

ND.DivisionSession.__init__ = _new_init
b1 = km.CircuitBuilder()
w1 = [b1.create_quantum_register(12, f"w{i}") for i in range(2)]
beta1 = b1.create_quantum_register(12, "beta")
ND.divide(b1, w1, beta1)
c1 = b1.finish_circuit()
t1 = c1.operation_statistics().num_toffoli_like
print(f"  baseline: Q={c0.num_qubits} (36+{c0.num_qubits-36}), T={t0}; patched: Q={c1.num_qubits} (36+{c1.num_qubits-36}), T={t1} (delta={t1-t0})", flush=True)
assert t1 == t0 - 1 and c1.num_qubits - 36 <= 19
sh = 512
vb = rng.integers(1, 4096, size=sh, dtype=np.int64)
vw0 = rng.integers(0, 4096, size=sh, dtype=np.int64)
vw1 = rng.integers(0, 4096, size=sh, dtype=np.int64)
sim = km.Simulator(batch_size=sh, seed=11)
sim.use_same_registers_as(c1)
sim.write_across_shots(beta1, bit_matrix(vb, 12))
sim.write_across_shots(w1[0], bit_matrix(vw0, 12))
sim.write_across_shots(w1[1], bit_matrix(vw1, 12))
sim.do(c1)
exp0 = np.array([F12.mul(int(vw0[s]), F12.invert(int(vb[s]))) for s in range(sh)], dtype=np.int64)
exp1 = np.array([F12.mul(int(vw1[s]), F12.invert(int(vb[s]))) for s in range(sh)], dtype=np.int64)
assert np.array_equal(sim.read_across_shots(beta1), bit_matrix(vb, 12))
assert np.array_equal(sim.read_across_shots(w1[0]), bit_matrix(exp0, 12))
assert np.array_equal(sim.read_across_shots(w1[1]), bit_matrix(exp1, 12))
anc = [km.q(i) for i in range(36, c1.num_qubits)]
assert not sim.read_across_shots(anc).any()
assert not sim.read_phase_flipped_across_shots().any()
print("  -> PASS 512/512 shots (0 val, 0 anc, 0 phase err)!", flush=True)

# 2. Test adaptive_gauge64 runtime patch to LABEL_BITS=8 (256 candidates) exact phase & mask restoration!
print("=== Preflight 2: adaptive_gauge256 runtime patch (open_gauge + compensate + close_gauge) ===", flush=True)
# Test open_transport + compensate + close_transport against exact GF(2^12) phase identity!
sys.path.insert(0, "/tmp/dqi_neon_m4/build/conf_build/dqi_source/src/controller_work/after_v3/integration_v7")
os.chdir("/tmp/dqi_neon_m4/build/conf_build/dqi_source/src")
import v7_pipeline as V7
V7.configure()
AD = V7.Adaptive

def patch_adaptive_256(AdaptiveMod, label_bits=8):
    AdaptiveMod.LABEL_BITS = label_bits
    AdaptiveMod.LABELS = 1 << label_bits
    AdaptiveMod.CAP = 15
    def _sel(builder, normalized_words, *, stage=lambda _: None):
        return NK.select_adaptive_dfs(builder, normalized_words, label_bits=label_bits)
    AdaptiveMod.select_capped64 = _sel

patch_adaptive_256(AD, label_bits=8)

# Verify exact phase of open_gauge + (mock scan phase over ALL 4026 active points) + close_gauge == exact sum_i dot(E_i, e_i)!
# Wait: for any single error e at position idx (syndrome S_j = e_val * alpha^{j * idx}),
# sum_{k=0}^{4094} Tr(E_k * e_k) == Tr(E_idx * e_val) MUST equal:
#   compensation_phase_from_open_gauge ^ Tr(active_mask_at_idx * e_val)!
ts = time.time()
b2 = km.CircuitBuilder()
S = [b2.create_quantum_register(12, f"S{i}") for i in range(70)]
E = [b2.create_classical_register(12, f"E{i}") for i in range(4095)]
rec = AD.open_gauge(b2, S, E)
spec = AD.geometry()
# Measure the exact phase of open_gauge + close_gauge on 64 shots with random syndromes S and random masks E,
# comparing against exact reference computation of the dual codeword dot product!
# To check compensation phase + transformed mask identity directly:
# For a codeword e of weight 1 at a residual index idx (point p = spec['plan'].points[idx]),
# wait: S_j = e_val * p^{j+1} (j=0..69) in verify_submission_dqi! Let's check OriginalScan's convention:
# In open_gauge: OriginalMasks.open_gauge subtracts interp(E_1..70) and pays CZ on S for interp(E_1..70),
# then open_transport normalizes E_res by 1/g(p), picks lambda in 0..255, shifts E_res ^= lambda, and
# compensate pays Tr(lambda * sum_{j=0}^{69} g_{j+1} S_j)!
# So after open_gauge, for ANY S, E:
#   (a) close_gauge restores E identically;
#   (b) phase of (open_gauge + close_gauge) == phase of OriginalMasks + Tr(lambda * sum g_{j+1} S_j);
#   (c) shifted residual E'[idx] == E_after_70[idx]/g(p) ^ lambda!
# Let's read out E'[idx] at 5 test indices AND pivot into output classical registers before close_gauge!
test_res_idxs = [spec["residual_indices"][k] for k in (0, 17, 500, 2000, 4024)]
out_piv = b2.create_classical_register(12, "out_piv")
b2.bit_store(out_piv, False); b2.cx(rec.pivot, out_piv)
out_res = [b2.create_classical_register(12, f"out_r{k}") for k in range(len(test_res_idxs))]
for rreg, idx in zip(out_res, test_res_idxs):
    b2.bit_store(rreg, False); b2.cx(E[idx], rreg)
AD.close_gauge(b2, E, rec)
c_ag = b2.finish_circuit()
st_ag = c_ag.operation_statistics()
print(f"  Built adaptive_gauge256 open+close in {time.time()-ts:.1f}s: Q={c_ag.num_qubits} (expected 840!), "
      f"Tof={st_ag.num_toffoli_like} (expected 0!), ops={len(c_ag):,}, bits={c_ag.num_bits:,}", flush=True)
assert c_ag.num_qubits == 840 and st_ag.num_toffoli_like == 0

sh2 = 64
t_sim = time.time()
sim2 = km.Simulator(batch_size=sh2, seed=5)
sim2.use_same_registers_as(c_ag)
S_in = rng.integers(0, 4096, size=(70, sh2), dtype=np.int64)
E_in = rng.integers(0, 4096, size=(4095, sh2), dtype=np.int64)
for i in range(70):
    sim2.write_across_shots(S[i], bit_matrix(S_in[i], 12))
for i in range(4095):
    sim2.write_across_shots(E[i], bit_matrix(E_in[i], 12))
sim2.do(c_ag)
print(f"  Simulated 64 shots of adaptive_gauge256 in {time.time()-t_sim:.2f}s!", flush=True)
# Check all 70 syndromes and all 4095 masks restored identically!
for i in range(70):
    assert np.array_equal(sim2.read_across_shots(S[i]), bit_matrix(S_in[i], 12))
for i in range(4095):
    assert np.array_equal(sim2.read_across_shots(E[i]), bit_matrix(E_in[i], 12))
# Check pivot values lie in 0..255 and are non-trivial!
piv_bits = sim2.read_across_shots(out_piv)
piv_vals = np.sum(piv_bits.astype(np.int64) << np.arange(12)[:, None], axis=0)
print(f"  piv_vals[:12]={piv_vals[:12].tolist()}, min={piv_vals.min()}, max={piv_vals.max()}, nonzero={int(np.count_nonzero(piv_vals))}/64", flush=True)
assert piv_vals.max() < 256 and np.count_nonzero(piv_vals) > 40

# Also verify exact phase equivalence against a reference circuit that applies ONLY OriginalMasks + Tr(piv * sum g_j S_j)!
ph_got = sim2.read_phase_flipped_across_shots()
# Compute exact phase of OriginalMasks + adaptive compensation on the same S_in, E_in:
b_ref = km.CircuitBuilder()
Sr = [b_ref.create_quantum_register(12, f"S{i}") for i in range(70)]
Er = [b_ref.create_classical_register(12, f"E{i}") for i in range(4095)]
AD.OriginalMasks.open_gauge(b_ref, Sr, Er, spec["plan"])
AD.OriginalMasks.close_gauge(b_ref, Er, spec["plan"])
c_ref = b_ref.finish_circuit()
sim_ref = km.Simulator(batch_size=sh2, seed=5)
sim_ref.use_same_registers_as(c_ref)
for i in range(70):
    sim_ref.write_across_shots(Sr[i], bit_matrix(S_in[i], 12))
for i in range(4095):
    sim_ref.write_across_shots(Er[i], bit_matrix(E_in[i], 12))
sim_ref.do(c_ref)
ph_orig = sim_ref.read_phase_flipped_across_shots()
# Compute exact Tr(piv * sum_j g_{j+1} S_j) (note: in adaptive_gauge64.compensate, dot product is bit-inner-product <piv, sum g_j S_j>!)
coeffs = spec["coefficients"]
ph_comp = np.zeros(sh2, dtype=bool)
for s in range(sh2):
    acc = 0
    for scalar, sv in zip(coeffs, S_in[:, s]):
        acc ^= F12.mul(int(scalar), int(sv))
    ph_comp[s] = bool((int(piv_vals[s]) & acc).bit_count() & 1)
ph_exp = ph_orig ^ ph_comp
phase_mismatches = int(np.sum(ph_got ^ ph_exp))
print(f"  Phase equivalence check (64/64 shots): mismatches={phase_mismatches}", flush=True)
assert phase_mismatches == 0
print("ALL PREFLIGHT CHECKS PASSED 100%!", flush=True)
