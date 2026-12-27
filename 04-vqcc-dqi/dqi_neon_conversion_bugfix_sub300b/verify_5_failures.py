# SPDX-License-Identifier: Apache-2.0
"""Explicitly replay all 5 deterministic failing inputs from qv2_failure_census.json
against a compiled DQI .kmb circuit using official verify_submission_dqi helpers!
Verifies exact syndrome restoration, zero scratch ancillas, and exact phase bit
for all 5 historical failing inputs across 3 independent simulator seeds.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import kickmix as km

OFFICIAL = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dqi")
sys.path.insert(0, str(OFFICIAL))
import verify_submission_dqi as official

CENSUS = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_opus55_alg_sub300b/results/qv2_failure_census.json")


def replay(kmb_path, out_json=None, seeds=(0, 1, 2)):
    t0 = time.monotonic()
    kmb_path = Path(kmb_path)
    census = json.loads(CENSUS.read_text())
    fails = [dict(salt=r["salt"], **f) for r in census["runs"] for f in r["failures"]]
    assert len(fails) == 5, len(fails)

    circuit = km.Circuit.from_file(str(kmb_path), format="kmb")
    stats = circuit.operation_statistics()
    spec = official.ProblemSpecDQI.benchmark_instance()
    syndrome_qubits, mbuc_bits, ancilla_qubits = official.validate_registers(circuit, spec)
    syndrome_array, mbuc_array = km.array(syndrome_qubits), km.array(mbuc_bits)
    tables = official.FieldTables(km.GF2Field(spec.degree))
    print(f"Loaded {kmb_path.name}: Q={circuit.num_qubits}, static_T={stats.num_toffoli_like}, ops={len(circuit)}", flush=True)

    n_shots = len(fails)
    syndromes = np.zeros((n_shots, spec.n), dtype=np.int64)
    rng_mask = np.random.default_rng(20261225)
    mbuc = rng_mask.integers(0, 4096, size=(n_shots, spec.m), dtype=np.int64)
    phases = np.zeros(n_shots, dtype=bool)
    rows_exp = np.arange(1, spec.n + 1, dtype=np.int64)[:, None]

    for idx, f in enumerate(fails):
        pos = np.array(f["positions"], dtype=np.int64)
        vals = np.array(f["values"], dtype=np.int64)
        exps = (tables.log[vals][None, :] + rows_exp * pos[None, :]) % tables.order
        syn_check = np.bitwise_xor.reduce(tables.antilog[exps], axis=1)
        assert syn_check.tolist() == f["syndromes"], f"Syndrome mismatch on fail {idx+1}"
        syndromes[idx] = syn_check
        phases[idx] = (sum(int(x).bit_count() for x in vals & mbuc[idx, pos]) & 1) == 1

    input_syndromes = official.to_bits(syndromes, spec.degree)
    input_mbuc = official.to_bits(mbuc, spec.degree)

    per_shot_pass = [True] * n_shots
    seed_reports = []
    for sd in seeds:
        sim = km.Simulator(batch_size=n_shots, debug_print=False, counting_operations=True, seed=sd)
        sim.use_same_registers_as(circuit)
        sim.write_across_shots(syndrome_array, input_syndromes)
        sim.write_across_shots(mbuc_array, input_mbuc)
        sim.do(circuit)

        reg_diff = sim.read_across_shots(syndrome_array) ^ input_syndromes
        junk = sim.read_across_shots(ancilla_qubits) if len(ancilla_qubits) else np.zeros((0, n_shots), dtype=bool)
        val_err = reg_diff.any(axis=0) | junk.any(axis=0)
        ph_err = (sim.read_phase_flipped_across_shots() ^ phases)

        rows = []
        for idx, f in enumerate(fails):
            ok = (not bool(val_err[idx])) and (not bool(ph_err[idx]))
            if not ok:
                per_shot_pass[idx] = False
            rows.append(dict(
                shot_num=idx + 1,
                salt=f["salt"], batch=f["batch"], shot=f["shot"], weight=f["weight"],
                value_err=bool(val_err[idx]), anc_err=bool(junk[:, idx].any()), phase_err=bool(ph_err[idx]),
                passed=ok,
            ))
        seed_reports.append(dict(seed=sd, value_errors=int(val_err.sum()), phase_errors=int(ph_err.sum()), shots=rows))
        print(f"  seed={sd}: val_err={int(val_err.sum())}/5, ph_err={int(ph_err.sum())}/5 | per-shot pass={[r['passed'] for r in rows]}", flush=True)

    rep = dict(
        circuit=str(kmb_path),
        Q=int(circuit.num_qubits),
        static_T=int(stats.num_toffoli_like),
        seeds=list(seeds),
        all_5_passed_all_seeds=all(per_shot_pass),
        per_shot_passed=per_shot_pass,
        seed_reports=seed_reports,
        seconds=round(time.monotonic() - t0, 2),
    )
    if out_json:
        Path(out_json).write_text(json.dumps(rep, indent=2) + "\n")
    print(f"Replay done in {rep['seconds']}s: all_5_passed_all_seeds={rep['all_5_passed_all_seeds']}", flush=True)
    return rep


if __name__ == "__main__":
    kmb = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else None
    rep = replay(kmb, out)
    sys.exit(0 if rep["all_5_passed_all_seeds"] else 1)
