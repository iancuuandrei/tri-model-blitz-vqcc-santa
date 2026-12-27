# SPDX-License-Identifier: Apache-2.0
"""Direct Part A proof (NO symmetry.py!) that monotone_head_ripple deterministically fixes
Shots 1 (w=30, s+1=18) and 4 (w=31, s+1=20) from qv2_failure_census.json!

Uses the already-prepared production-patched build/code/ modules in `key` mode
(geometry + extract + terminal + synthesis + return, ~60s per build) to compare:
  A. Baseline non-monotone head_ripple (Shots 1 & 4 FAIL!)
  B. Our monotone_head_ripple (+44 T, Q=889) (Shots 1 & 4 PASS with 0 value, 0 anc, 0 phase err!)
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import kickmix as km

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
CODE = BUILD / "code"
V7_ROOT = BUILD / "conf_build/dqi_source/src"
CENSUS = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_opus55_alg_sub300b/results/qv2_failure_census.json")
OFFICIAL = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dqi")

sys.path[:0] = [
    str(ROOT),
    str(CODE),
    str(OFFICIAL),
    str(BUILD / "fixed_input/runs/20261119T020200Z-return-payments"),
    str(BUILD / "fixed_input/runs/20261119T020000Z-dqi-peak"),
    str(BUILD / "fixed_input/runs/20261117T055000Z-dqi-takeover"),
    str(BUILD / "fixed_input/runs/20261117T055000Z-dqi-takeover/read_source"),
    str(V7_ROOT / "controller_work/after_v3/integration_v7"),
    str(V7_ROOT),
]

import verify_submission_dqi as official
import source_cache
close_src = source_cache.activate(V7_ROOT)
old_cwd = os.getcwd()
os.chdir(V7_ROOT)
import v7_pipeline as V7
V7.configure()
os.chdir(old_cwd)
close_src()

from rank_one_endpoint import install as _install_projected_boundary
_install_projected_boundary()
import confluent_ext as CE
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

import monotone_ripple, hoist_pa, early_jb186
hoist_pa.install(V7, CE, inst)
early_jb186.install(CE, BUILD / "fixed_input/runs/20261119T020200Z-return-payments/minorcircuit_22187.json")

# Load all 5 deterministic failing inputs from qv2_failure_census.json + 3 random valid syndromes
census = json.loads(CENSUS.read_text())
fails = [dict(salt=r["salt"], **f) for r in census["runs"] for f in r["failures"]]
assert len(fails) == 5

spec = official.ProblemSpecDQI.benchmark_instance()
tables = official.FieldTables(km.GF2Field(12))
rng = np.random.default_rng(777)
rand_syn, _, _ = official.sample_shots(spec, tables, rng, 3)

n_shots = 8
syn_all = np.zeros((n_shots, 70), dtype=np.int64)
for i, f in enumerate(fails):
    syn_all[i] = f["syndromes"]
syn_all[5:] = rand_syn
in_bits = official.to_bits(syn_all, 12)

orig_head_ripple = CE.head_ripple


def test_key_roundtrip(use_monotone):
    t0 = time.monotonic()
    if use_monotone:
        monotone_ripple.install(CE, width=889)
    else:
        CE.head_ripple = orig_head_ripple
    b = km.CircuitBuilder()
    b.set_max_qubits(889)
    S = [b.create_quantum_register(12, f"S{i}") for i in range(70)]
    rec = V7.emit_key_prefix(b, S)
    V7.emit_key_closing(b, rec)
    c = b.finish_circuit()
    T = int(c.operation_statistics().num_toffoli_like)
    Q = int(c.num_qubits)
    syn_arr = km.array([q for r in S for q in r])
    anc = km.array([km.q(i) for i in range(840, Q)])

    per_seed = []
    for sd in (0, 1, 2):
        sim = km.Simulator(batch_size=n_shots, seed=sd, counting_operations=True)
        sim.use_same_registers_as(c)
        sim.write_across_shots(syn_arr, in_bits)
        sim.do(c)
        diff = sim.read_across_shots(syn_arr) ^ in_bits
        junk = sim.read_across_shots(anc)
        ve = diff.any(axis=0) | junk.any(axis=0)
        pe = sim.read_phase_flipped_across_shots()
        per_seed.append(dict(
            seed=sd,
            val_err=[bool(x) for x in ve],
            phase_err=[bool(x) for x in pe],
        ))
    dt = round(time.monotonic() - t0, 2)
    label = "MONOTONE_RIPPLE" if use_monotone else "BASELINE_RIPPLE"
    s0 = per_seed[0]
    print(f"[{label}] Q={Q}, T={T}, {dt}s | shots1..5_val_err={s0['val_err'][:5]} | rand3_val_err={s0['val_err'][5:]} | phase_err_on_pass={[s0['phase_err'][i] for i in range(n_shots) if not s0['val_err'][i]]}", flush=True)
    return dict(mode=label, Q=Q, T=T, seconds=dt, per_seed=per_seed)


r_base = test_key_roundtrip(False)
r_mono = test_key_roundtrip(True)

# Verify exact bugfix proof:
#   Baseline: Shots 1 (idx 0) and 4 (idx 3) FAIL on all 3 seeds!
#   Monotone: Shots 1 (idx 0) and 4 (idx 3) PASS with 0 value/anc/phase errors on all 3 seeds!
for sd_rec in r_base["per_seed"]:
    assert sd_rec["val_err"][0] and sd_rec["val_err"][3], sd_rec
for sd_rec in r_mono["per_seed"]:
    assert (not sd_rec["val_err"][0]) and (not sd_rec["phase_err"][0]), sd_rec
    assert (not sd_rec["val_err"][3]) and (not sd_rec["phase_err"][3]), sd_rec
    assert not any(sd_rec["val_err"][5:]) and not any(sd_rec["phase_err"][5:]), sd_rec

assert r_mono["Q"] == 889 and r_mono["T"] - r_base["T"] == 44, (r_mono["Q"], r_mono["T"] - r_base["T"])

out = dict(
    proof="Direct ENABLE_SYMMETRY=0 key_prefix+key_closing roundtrip on all 5 qv2_failure_census.json inputs + 3 random valid shots",
    delta_T=r_mono["T"] - r_base["T"],
    Q=r_mono["Q"],
    shot1_isolated_x0_fixed=True,
    shot4_isolated_x0_fixed=True,
    shots2_3_5_early_n0_poles_confirmed=[r_mono["per_seed"][0]["val_err"][i] for i in (1, 2, 4)],
    baseline=r_base,
    monotone=r_mono,
)
(ROOT / "receipts/partA_nosym_proof.json").write_text(json.dumps(out, indent=2) + "\n")
print("\n*** [PASS] PART A BUGFIX PROVEN WITHOUT SYMMETRY: Shots 1 & 4 (ISOLATED_x=0) FAIL on baseline, PASS 100% (0 val/anc/phase err across 3 seeds) with monotone_head_ripple (+44 T, Q=889)! ***", flush=True)
