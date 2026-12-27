# SPDX-License-Identifier: Apache-2.0
"""Binary-search exact stage where Shots 1 & 4 (ISOLATED_x = 0) fail without symmetry.py."""
import json, os, sys
from pathlib import Path
import numpy as np, kickmix as km

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"; CODE = BUILD / "code"; V7_ROOT = BUILD / "conf_build/dqi_source/src"
sys.path[:0] = [
    str(ROOT), str(CODE),
    "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dqi",
    str(BUILD / "fixed_input/runs/20261119T020200Z-return-payments"),
    str(BUILD / "fixed_input/runs/20261119T020000Z-dqi-peak"),
    str(BUILD / "fixed_input/runs/20261117T055000Z-dqi-takeover"),
    str(BUILD / "fixed_input/runs/20261117T055000Z-dqi-takeover/read_source"),
    str(V7_ROOT / "controller_work/after_v3/integration_v7"),
    str(V7_ROOT),
]
import verify_submission_dqi as official, source_cache
cl = source_cache.activate(V7_ROOT); os.chdir(V7_ROOT); import v7_pipeline as V7; V7.configure(); cl()
from rank_one_endpoint import install as _ipb; _ipb()
import confluent_ext as CE; inst = CE.install(V7)
import npclose as NPC; NPC.install(V7.P.Arithmetic, CE, enable=True)
import stack_core, compact_inverse22 as ci, neon_kernels as neon
ci.compact_inverse_twelve = neon.compact_inverse_twelve_61
stack_core.install_returns(V7, CE)
import monotone_ripple; monotone_ripple.install(CE, width=889)

census = json.loads(Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_opus55_alg_sub300b/results/qv2_failure_census.json").read_text())
fails = [dict(salt=r["salt"], **f) for r in census["runs"] for f in r["failures"]]
syn = np.array([fails[0]["syndromes"], fails[3]["syndromes"]], dtype=np.int64)
bits = official.to_bits(syn, 12)

# Check 1: ext.prefix + ext.closing ONLY
b = km.CircuitBuilder(); b.set_max_qubits(889)
S = [b.create_quantum_register(12, f"S{i}") for i in range(70)]
Public = inst["Public"]; Public.emit(b, S)
heads = [km.array([*S[2*i], *S[2*i+1]]) for i in range(33)]
carry = b.alloc_qubits(24); b.x(carry[0])
ex = inst["ext"].prefix(b, heads, carry)
inst["ext"].closing(b, heads, carry, ex)
b.x(carry[0]); b.free(carry); Public.emit(b, S, True)
c = b.finish_circuit()
sim = km.Simulator(batch_size=2, seed=0); sim.use_same_registers_as(c)
arr = km.array([q for r in S for q in r]); sim.write_across_shots(arr, bits); sim.do(c)
diff = sim.read_across_shots(arr) ^ bits
junk = sim.read_across_shots(km.array([km.q(i) for i in range(840, c.num_qubits)]))
print("1) EXT_ONLY:      val_err=", (diff.any(axis=0)|junk.any(axis=0)).tolist(), "ph_err=", sim.read_phase_flipped_across_shots().tolist(), flush=True)

# Check 2: ext + terminal ONLY (no synthesis, no head_ripple!)
import endnode as EN
SE = EN.SeqEnd(CE.SLOT_NODE, V7.P.Tail)
b2 = km.CircuitBuilder(); b2.set_max_qubits(889)
S2 = [b2.create_quantum_register(12, f"S{i}") for i in range(70)]
Public.emit(b2, S2)
heads2 = [km.array([*S2[2*i], *S2[2*i+1]]) for i in range(33)]
carry2 = b2.alloc_qubits(24); b2.x(carry2[0])
ex2 = inst["ext"].prefix(b2, heads2, carry2)
mE31 = inst["ext"].hmr_flag(ex2.pop("E"))
gauge2 = V7.P.Tail.gauge_prefix(b2, carry2)
N2, D2, endrec2 = SE.forward(b2, heads2, *S2[66:70], carry2[:12])
(_, lam2, _), (Ep2, mz2) = SE.reverse(b2, heads2, list(N2), list(D2), endrec2, ext=inst["ext"], mE31=mE31, ripple=None)
V7.P.Tail.gauge_return(b2, carry2, gauge2)
ex2["E"] = Ep2; ex2["mz"] = mz2
inst["ext"].closing(b2, heads2, carry2, ex2)
b2.x(carry2[0]); b2.free(carry2); Public.emit(b2, S2, True)
c2 = b2.finish_circuit()
sim2 = km.Simulator(batch_size=2, seed=0); sim2.use_same_registers_as(c2)
arr2 = km.array([q for r in S2 for q in r]); sim2.write_across_shots(arr2, bits); sim2.do(c2)
diff2 = sim2.read_across_shots(arr2) ^ bits
junk2 = sim2.read_across_shots(km.array([km.q(i) for i in range(840, c2.num_qubits)]))
print("2) EXT+TERMINAL:  val_err=", (diff2.any(axis=0)|junk2.any(axis=0)).tolist(), "ph_err=", sim2.read_phase_flipped_across_shots().tolist(), flush=True)

# Check 3: What are the head values BEFORE and AFTER synthesis + synthesis_return?
b3 = km.CircuitBuilder(); b3.set_max_qubits(889)
S3 = [b3.create_quantum_register(12, f"S{i}") for i in range(70)]
rec3 = V7.emit_key_prefix(b3, S3)
# Read N, D, and compare heads after synthesis_return!
for old_N, old_D, old_P, srec in reversed(rec3["synthesis"]):
    V7.P.Synthesis.emit_closing(b3, old_N, old_D, old_P, srec)
c3 = b3.finish_circuit()
sim3 = km.Simulator(batch_size=2, seed=0); sim3.use_same_registers_as(c3)
arr3 = km.array([q for r in S3 for q in r]); sim3.write_across_shots(arr3, bits); sim3.do(c3)
# Compare against prefix BEFORE synthesis!
b3p = km.CircuitBuilder(); b3p.set_max_qubits(889)
S3p = [b3p.create_quantum_register(12, f"S{i}") for i in range(70)]
Public.emit(b3p, S3p)
heads3p = [km.array([*S3p[2*i], *S3p[2*i+1]]) for i in range(33)]
carry3p = b3p.alloc_qubits(24); b3p.x(carry3p[0])
ex3p = inst["ext"].prefix(b3p, heads3p, carry3p)
mE31p = inst["ext"].hmr_flag(ex3p.pop("E"))
gauge3p = V7.P.Tail.gauge_prefix(b3p, carry3p)
N3p, D3p, endrec3p = SE.forward(b3p, heads3p, *S3p[66:70], carry3p[:12])
c3p = b3p.finish_circuit()
sim3p = km.Simulator(batch_size=2, seed=0); sim3p.use_same_registers_as(c3p)
arr3p = km.array([q for r in S3p for q in r]); sim3p.write_across_shots(arr3p, bits); sim3p.do(c3p)
for idx_s, name in [(0, "Shot1"), (1, "Shot4")]:
    diffs = []
    for h_i in range(33):
        v_after = sim3.read_across_shots(rec3["heads"][h_i])[:, idx_s]
        v_before = sim3p.read_across_shots(heads3p[h_i])[:, idx_s]
        if np.any(v_after ^ v_before):
            diffs.append(h_i)
    print(f"3) SYNTH_RT head diffs for {name}: {diffs}", flush=True)
