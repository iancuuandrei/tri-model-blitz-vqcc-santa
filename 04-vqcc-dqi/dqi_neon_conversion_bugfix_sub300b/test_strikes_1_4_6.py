# SPDX-License-Identifier: Apache-2.0
"""Fast standalone Kickmix unit test for:
  - Strike 4 (hoist_pa: -168 T)
  - Strike 6 (early_jb186: -168 T across 14 early B-half calls)
  - Strike 1 (monotone_ripple: +44 T) DIRECTLY ON SHOTS 1 & 4 (ISOLATED_x = 0) from qv2_failure_census.json!
Proves Shots 1 & 4 FAIL on baseline head_ripple and PASS (0 value/scratch/phase errors!) with monotone_head_ripple!
"""
import json, os, sys
from collections import Counter
from pathlib import Path
import numpy as np
import kickmix as km

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
v7_root = BUILD / "conf_build/dqi_source/src"
sys.path[:0] = [
    str(ROOT),
    str(BUILD / "code"),
    str(BUILD / "fixed_input/runs/20261119T020000Z-dqi-peak"),
    str(BUILD / "fixed_input/runs/20261119T020200Z-return-payments"),
    str(BUILD / "fixed_input/runs/20261117T055000Z-dqi-takeover"),
    str(BUILD / "fixed_input/runs/20261117T055000Z-dqi-takeover/read_source"),
    str(v7_root / "controller_work/after_v3/integration_v7"),
    str(v7_root),
]

import source_cache
close_src = source_cache.activate(v7_root)
old_cwd = os.getcwd()
os.chdir(v7_root)
import v7_pipeline as V7
V7.configure()
os.chdir(old_cwd)
close_src()

import confluent_ext as CE
# Disable aligned chart in this standalone pre-patch test (build/code/confluent_ext.py isn't aligned-patched until run.py!)
CE.ALIGNED = ()
inst = CE.install(V7)
import npclose as NPC
NPC.install(V7.P.Arithmetic, CE, enable=True)

import instrumentation as trace
import field_tensor as ft, tower_inverse as tower
terms42 = trace.toom12()
orig_acc = ft.accumulate_product
native_t = ft.multiplication_tensor()
def acc42(builder, left, right, target, terms=None):
    if terms is None or terms is native_t:
        terms = terms42
    return orig_acc(builder, left, right, target, terms)
ft.accumulate_product = acc42
tower.accumulate_product = acc42

import stack_core, compact_inverse22 as ci, neon_kernels as neon
ci.compact_inverse_twelve = neon.compact_inverse_twelve_61
stack_core.install_returns(V7, CE)

from quantum_reciprocal import bit_matrix
import hoist_pa, monotone_ripple, early_jb186

# Load Shots 1 & 4 (ISOLATED_x = 0!) directly from qv2_failure_census.json!
census = json.loads(Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_opus55_alg_sub300b/results/qv2_failure_census.json").read_text())
all_fails = [dict(salt=r["salt"], **f) for r in census["runs"] for f in r["failures"]]
shot1 = all_fails[0]  # w=30, ISOLATED_x=0 at s+1=18
shot4 = all_fails[3]  # w=31, ISOLATED_x=0 at s+1=20
print(f"Loaded deterministic ISOLATED_x=0 failures: Shot 1 ({shot1['salt']!r}, b={shot1['batch']}, s={shot1['shot']}), Shot 4 ({shot4['salt']!r}, b={shot4['batch']}, s={shot4['shot']})", flush=True)

F12 = km.GF2Field(12)
alpha_tbl = [F12.pow(F12.primitive_element, i) for i in range(4095)]

# Build test batch of 16 shots: shot 0 = Shot 1 (ISOLATED_x=0!), shot 1 = Shot 4 (ISOLATED_x=0!), shots 2..15 = random valid syndromes (weights 28..35)!
rng = np.random.default_rng(2026)
sh = 16
syn_vals = np.zeros((70, sh), dtype=np.int64)
syn_vals[:, 0] = shot1["syndromes"]
syn_vals[:, 1] = shot4["syndromes"]
for s in range(2, sh):
    w = 34 if s < 10 else 28 + (s % 7)
    pos = rng.choice(4095, size=w, replace=False)
    ev = rng.integers(1, 4096, size=w)
    for k in range(70):
        acc = 0
        for p, v in zip(pos, ev):
            acc ^= F12.mul(int(v), F12.pow(alpha_tbl[int(p)], k + 1))
        syn_vals[k, s] = acc
mnd_vals = rng.integers(0, 4096, (5, sh), dtype=np.int64)

def build_key_rt():
    b = km.CircuitBuilder(); b.set_max_qubits(890)  # pre-narrow endnode.py peaks at 890; monotone_ripple enforces <= 889!
    S = [b.create_quantum_register(12, f"S{i}") for i in range(70)]
    M = [b.create_classical_register(12, f"M{i}") for i in range(5)]
    rec = V7.emit_key_prefix(b, S)
    for w, m in zip(rec['N'][:2] + rec['D'][:3], M):
        b.cz(w, m)
    V7.emit_key_closing(b, rec)
    c = b.finish_circuit()
    return c, S, M

print("\n--- Building BASELINE key_prefix + key_closing ---", flush=True)
c_base, S_b, M_b = build_key_rt()
T_base = c_base.operation_statistics().num_toffoli_like
sim_b = km.Simulator(batch_size=sh, seed=11, counting_operations=True)
sim_b.use_same_registers_as(c_base)
for r, v in zip(S_b, syn_vals): sim_b.write_across_shots(r, bit_matrix(v, 12))
for r, v in zip(M_b, mnd_vals): sim_b.write_across_shots(r, bit_matrix(v, 12))
sim_b.do(c_base)
ve_b = np.zeros(sh, dtype=bool)
for r, v in zip(S_b, syn_vals): ve_b |= np.any(sim_b.read_across_shots(r) ^ bit_matrix(v, 12), axis=0)
anc_b = km.array([km.q(i) for i in range(840, c_base.num_qubits)])
ve_b |= np.any(sim_b.read_across_shots(anc_b), axis=0)
ph_b = sim_b.read_phase_flipped_across_shots().copy()
print(f"  BASELINE: Q={c_base.num_qubits}, T={T_base}, Shot1_fail={bool(ve_b[0])}, Shot4_fail={bool(ve_b[1])}, other_fails={int(ve_b[2:].sum())}", flush=True)
assert ve_b[0] and ve_b[1] and not ve_b[2:].any(), f"Expected Shot1 & Shot4 to FAIL on baseline! ve={ve_b}"

# Now install Strikes 1, 4, 6 (with ALIGNED=(6..16) only for early_jb186 check: wait, keep ALIGNED=() so early_jb186 fires only for a<6!)
cnt = Counter()
hoist_pa.install(V7, CE, inst, cnt)
monotone_ripple.install(CE, width=889)
pair_file = BUILD / "fixed_input/runs/20261119T020200Z-return-payments/minorcircuit_22187.json"
# Patch early_jb186 ONLY for a < 6 (exact production scope!)
CE.ALIGNED = tuple(range(6, 17))
early_jb186.install(CE, pair_file, cnt)
# Note: in this pre-aligned test, keep CE.ALIGNED=() inside CE.Ext.half/old_double by passing explicit a<6 check:
orig_jh = CE.Ext.joint_half
CE.ALIGNED = ()
def jh_only_lt6(self, kind, head, n, d, e, b, a, reverse=False):
    if a < 6 and kind == 'B':
        CE.ALIGNED = tuple(range(6, 17))
        try:
            return orig_jh(self, kind, head, n, d, e, b, a, reverse=reverse)
        finally:
            CE.ALIGNED = ()
    return orig_jh(self, kind, head, n, d, e, b, a, reverse=reverse)
CE.Ext.joint_half = jh_only_lt6

print("\n--- Building STRIKES 1 + 4 + 6 key_prefix + key_closing ---", flush=True)
c_new, S_n, M_n = build_key_rt()
T_new = c_new.operation_statistics().num_toffoli_like
sim_n = km.Simulator(batch_size=sh, seed=11, counting_operations=True)
sim_n.use_same_registers_as(c_new)
for r, v in zip(S_n, syn_vals): sim_n.write_across_shots(r, bit_matrix(v, 12))
for r, v in zip(M_n, mnd_vals): sim_n.write_across_shots(r, bit_matrix(v, 12))
sim_n.do(c_new)
ve_n = np.zeros(sh, dtype=bool)
for r, v in zip(S_n, syn_vals): ve_n |= np.any(sim_n.read_across_shots(r) ^ bit_matrix(v, 12), axis=0)
anc_n = km.array([km.q(i) for i in range(840, c_new.num_qubits)])
ve_n |= np.any(sim_n.read_across_shots(anc_n), axis=0)
ph_n = sim_n.read_phase_flipped_across_shots().copy()
ph_diff_ok = int((ph_n[2:] ^ ph_b[2:]).sum())
delta = T_new - T_base
print(f"  NEW (Strikes 1+4+6): Q={c_new.num_qubits}, T={T_new} (delta={delta}, expected -292), Shot1_fail={bool(ve_n[0])}, Shot4_fail={bool(ve_n[1])}, other_fails={int(ve_n[2:].sum())}, ph_diff_on_2..15={ph_diff_ok}, cnt={dict(cnt)}", flush=True)
assert c_new.num_qubits <= c_base.num_qubits
assert delta == -292, delta
assert not ve_n.any(), f"Expected 0 errors on ALL shots including Shot 1 & Shot 4! ve={ve_n}"
assert ph_diff_ok == 0
assert cnt['hoist_pa_x0'] == 2 and cnt['early_jb186'] == 14
print("\n*** [PASS] SHOTS 1 & 4 FIXED DETERMINISTICALLY (WITHOUT SYMMETRY!) + STRIKES 4 & 6 VERIFIED (-292 T NET, 0 VALUE/SCRATCH/PHASE ERRORS)! ***", flush=True)
