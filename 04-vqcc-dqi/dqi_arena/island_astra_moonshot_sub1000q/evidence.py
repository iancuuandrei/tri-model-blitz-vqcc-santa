# SPDX-License-Identifier: Apache-2.0
"""Distribution, score arithmetic and fixed edge probes. No verifier modifications."""
import io
import hashlib
import json
from pathlib import Path
import numpy as np
import kickmix as km
import dqi.verify_submission_dqi as official
from build import BASE


def economics():
    spec = official.ProblemSpecDQI.benchmark_instance()
    assert spec.num_shots == 102400
    manifest = json.loads(Path(BASE+'.build.json').read_text())
    w = official.optimal_dqi_weights(4095, 35, 12, 2016)
    p = w**2
    assert abs(p.sum()-1) < 1e-14
    q, t = manifest['qubits'], manifest['toffoli']
    cases = []
    for errors in (0, 1, 5, 10, 25, 50, 100, 200, 300, 400, 500, 1000):
        eps = official.clopper_pearson_upper_bound(errors, spec.num_shots)
        r = official.repetition_overhead(eps)
        cases.append(dict(errors=errors, epsilon_plus=eps, repetition_factor=r,
                          fixed_cost_score=r*q*q*t, allowable_t_for_500B=5e11/(r*q*q)))
    # If k exceeds a cap and one outputs a fixed phase on that event, the
    # expected phase failure is half the discarded mass for uniform masks.
    truncation = []
    for cap in range(28, 36):
        tail = float(p[cap+1:].sum())
        errors = round(0.5*tail*spec.num_shots)
        eps = official.clopper_pearson_upper_bound(errors, spec.num_shots)
        r = official.repetition_overhead(eps) if eps < 1/16 else None
        truncation.append(dict(cap=cap, omitted_probability=tail,
                               rounded_expected_phase_errors=errors,
                               illustrative_epsilon_plus=eps, illustrative_R=r))
    points = sum(manifest['stages'].get(key, 0) for key in ('root tests', 'denominator', 'inverse phase'))
    out = dict(m=4095, n=70, r=2016, degree=12, weights=w.tolist(), probabilities=p.tolist(),
               mean=float(np.arange(36)@p), mode=int(np.argmax(p)), truncation_model=truncation,
               confidence_curve=cases, zero_failure_score=cases[0]['fixed_cost_score'],
               search_toffoli=points, non_search_toffoli=t-points,
               zero_failure_score_with_60000_search=cases[0]['repetition_factor']*(q**2)*(t-points+60000))
    if Path('results_dqi_moonshot.json').exists() and Path('results_dqi_moonshot.json').stat().st_size:
        receipt = json.loads(Path('results_dqi_moonshot.json').read_text())
        assert receipt['status'] == 'PASS'
        assert receipt['circuit_sha256'] == manifest['sha256']
        assert receipt['verified_shots'] == spec.num_shots
        errors = receipt['value_errors']+receipt['phase_errors']
        eps = official.clopper_pearson_upper_bound(errors, spec.num_shots)
        r = official.repetition_overhead(eps)
        assert r*(q**2)*t == receipt['score']
        out['measured'] = dict(errors=errors, eps_plus=eps, R=r, qubits=q, toffoli=t,
                               score=receipt['score'], multiple_vs_supplied_2_44e13=2.44e13/receipt['score'])
    Path('economics.json').write_text(json.dumps(out, indent=2)+'\n')
    print('Mean weight', out['mean'], 'mode', out['mode'], 'zero-failure score', out['zero_failure_score'])
    if 'measured' in out:
        print(out['measured'])


def probes(circuit):
    """Probe all weights, 420 bits at weight 35, and forced leading zero moments."""
    spec = official.ProblemSpecDQI.benchmark_instance()
    sq, records, ancillas = official.validate_registers(circuit, spec)
    gf = km.GF2Field(spec.degree)
    tables = official.FieldTables(gf)
    rng = np.random.default_rng(12607)
    all_weights = []
    for k in range(36):
        loc = rng.choice(4095, k, replace=False)
        val = rng.integers(1, 4096, k)
        all_weights.append(dict(zip(loc.tolist(), val.tolist())))
    groups = []
    def mask_basis(name, err, extra=()):
        groups.append((name, [(err, (j, b)) for j in [*err, *extra] for b in range(12)]))
    groups.append(('all_weights', [(e, None) for e in all_weights]))
    extra = next(j for j in range(4095) if j not in all_weights[-1])
    mask_basis('one_hot_weight_35_and_one_empty_position', all_weights[-1], [extra])
    mask_basis('one_zero_pivot', {0: 4046, 1: 2023})
    mask_basis('two_zero_pivots', {0: 1657, 1: 1718, 2: 3832})
    out = {}
    for name, cases in groups:
        size = len(cases)
        s = np.zeros((size, 70), dtype=np.int64)
        m = np.zeros((size, 4095), dtype=np.int64)
        expected = np.zeros(size, dtype=bool)
        for i, (err, test) in enumerate(cases):
            if test is None:
                m[i] = rng.integers(0, 4096, 4095)
            else:
                j, b = test
                m[i, j] = 1 << b
            for j, v in err.items():
                s[i] ^= tables.antilog[(tables.log[v] + np.arange(1, 71)*j) % 4095]
                expected[i] ^= (v & int(m[i, j])).bit_count() & 1 == 1
        if name == 'one_zero_pivot':
            assert not s[0, 0] and s[0, 1]
        if name == 'two_zero_pivots':
            assert not s[0, 0] and not s[0, 1] and s[0, 2]
        sim = km.Simulator(batch_size=size, debug_print=False, seed=830711)
        sim.use_same_registers_as(circuit)
        sb = official.to_bits(s, 12)
        mb = official.to_bits(m, 12)
        sim.write_across_shots(km.array(sq), sb)
        sim.write_across_shots(km.array(records), mb)
        sim.do(circuit)
        masks = dict(syndrome=(sim.read_across_shots(km.array(sq)) ^ sb).any(axis=0),
                     ancilla=sim.read_across_shots(ancillas).any(axis=0),
                     record=(sim.read_across_shots(km.array(records)) ^ mb).any(axis=0),
                     phase=sim.read_phase_flipped_across_shots() ^ expected)
        out[name] = dict(shots=size, **{k:int(a.sum()) for k, a in masks.items()},
                         failures={k:np.flatnonzero(a).tolist() for k,a in masks.items()})
        print(name, out[name])
    Path('structured.json').write_text(json.dumps(out, indent=2)+'\n')
    return out


if __name__ == '__main__':
    economics()
    stream = io.BytesIO(Path(BASE+'.kmb').read_bytes())
    assert hashlib.sha256(stream.getbuffer()).hexdigest() == json.loads(Path(BASE+'.build.json').read_text())['sha256']
    circuit = km.Circuit.from_file(stream, format='kmb')
    del stream
    probes(circuit)
