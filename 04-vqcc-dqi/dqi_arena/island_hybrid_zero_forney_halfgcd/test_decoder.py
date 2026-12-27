# SPDX-License-Identifier: Apache-2.0
"""Regression tests. No imported circuits or reproduction of official seeds."""
from io import StringIO
import hashlib
import json
from pathlib import Path
from random import Random
import unittest

from build import STEM, Tight
from double_drop import TwoDrops
from field import EXP, PUBLIC, INTERNAL, apply, inv, mul, polynomial_mul, total
from theory import check as verify_polynomials


def make_weights(positions,prefix):
    """Solve a small Vandermonde system to force two separated zero pivots."""
    n = len(positions)
    rows = [[EXP[((j+1)*i)%4095] for i in positions]+[v] for j,v in enumerate(prefix)]
    for i in range(n):
        k = next(k for k in range(i,n) if rows[k][i])
        rows[k],rows[i] = rows[i],rows[k]
        factor = inv(rows[i][i])
        rows[i] = [mul(factor,x) for x in rows[i]]
        for k in range(n):
            if k!=i:
                r = rows[k][i]
                rows[k] = [x^mul(r,y) for x,y in zip(rows[k],rows[i])]
    return [r[-1] for r in rows]


def cases(m,t,count):
    rng = Random(85231)
    for i in range(count):
        positions = rng.sample(range(m),i%(t+1))
        weights = [rng.randint(1,4095) for _ in positions]
        if len(positions)>=6 and i%3==0:
            positions = positions[:6]
            weights = make_weights(positions,[0,1,0,0,0,1])
        elif len(positions)>=2 and i%5==1:
            weights[0] = total(mul(w,EXP[(p-positions[0])%4095])
                               for p,w in zip(positions[1:],weights[1:]))
        values = {p:w for p,w in zip(positions,weights) if w}
        h = [total(mul(w,EXP[((j+1)*p)%4095]) for p,w in values.items()) for j in range(2*t)]
        masks = [rng.randrange(4096) for _ in range(m)]
        phase = sum((apply(PUBLIC,w)&masks[p]).bit_count() for p,w in values.items())%2
        yield [apply(PUBLIC,x) for x in h],masks,phase


def compiled_example(t,m,count,engine=Tight):
    import numpy as np
    import kickmix as km
    from dqi.verify_submission_dqi import ProblemSpecDQI,to_bits,validate_registers
    buf = StringIO()
    d = engine(buf.write,m)
    d.run(t)
    circuit = km.Circuit(buf.getvalue())
    stats = circuit.operation_statistics()
    assert stats.num_toffoli_like == sum(d.t.values()) and 'Z_POW' not in stats
    assert d.t['Chien']==m*11
    spec = ProblemSpecDQI.benchmark_instance(n=2*t,m=m,num_shots=count)
    inputs,controls,junk = validate_registers(circuit,spec)
    h,M,phases = zip(*cases(m,t,count))
    s = to_bits(np.array(h),12)
    masks = to_bits(np.array(M),12)
    sim = km.Simulator(batch_size=count,seed=122)
    sim.use_same_registers_as(circuit)
    sim.clear_for_shot()
    sim.write_across_shots(km.array(inputs),s)
    sim.write_across_shots(km.array(controls),masks)
    sim.do(circuit)
    bad = [np.flatnonzero(diff).tolist() for diff in (
        (sim.read_across_shots(km.array(inputs))^s).any(axis=0),
        (sim.read_across_shots(km.array(controls))^masks).any(axis=0),
        sim.read_across_shots(junk).any(axis=0),
        sim.read_phase_flipped_across_shots()^np.array(phases,dtype=bool))]
    return bad


class Algebra(unittest.TestCase):
    def test_field(self):
        for x in range(4096):
            self.assertEqual(apply(PUBLIC,apply(INTERNAL,x)),x)
            self.assertEqual(mul(x,inv(x)),int(x!=0))

    def test_degree_drops(self):
        verify_polynomials(4000)

    def test_budget(self):
        c = Tight(None,4095)
        c.run()
        self.assertEqual(c.peak,1388)
        self.assertEqual(c.t['Chien'],45045)
        self.assertEqual(sum(c.t.values()),399906)


class Native(unittest.TestCase):
    def test_interpolator(self):
        import check_lagrange
        from residual import Residual
        old = check_lagrange.Lagrange
        try:
            check_lagrange.Lagrange = Residual
            check_lagrange.check(35,1024)
        finally:
            check_lagrange.Lagrange = old

    def test_structured(self):
        errors = compiled_example(7,63,1024)
        print('Quadratic structured error counts',[len(x) for x in errors])
        self.assertEqual(errors[:3],[[],[],[]])
        import itertools
        # A nonzero third moment after two zeros needs a degree-three quotient.
        # Keep every counterexample visible and check its actual prefix.
        failed = set(errors[3])
        for i,(h,masks,phase) in enumerate(cases(63,7,1024)):
            if i in failed:
                self.assertEqual(h[:2],[0,0])
                self.assertNotEqual(h[2],0)
        self.assertEqual(failed,{851})
        full = compiled_example(7,63,1024,TwoDrops)
        print('Cubic structured error counts',[len(x) for x in full])
        self.assertEqual([len(x) for x in full],[0,0,0,0])


class Receipt(unittest.TestCase):
    def test_official(self):
        result = json.loads(Path('results_'+STEM+'.json').read_text())
        stats = json.loads(Path(STEM+'.build.json').read_text())
        with Path(STEM+'.kmb').open('rb') as binary:
            digest = hashlib.file_digest(binary,'sha256').hexdigest()
        self.assertEqual(result['circuit_sha256'],digest)
        self.assertEqual(stats['sha256'],digest)
        self.assertEqual(stats['registers'],4165)
        self.assertNotIn('Z_POW',stats['gates'])
        self.assertEqual(result['num_qubits'],stats['qubits'])
        self.assertEqual(result['toffoli_count'],stats['toffoli'])
        self.assertEqual((result['status'],result['verified_shots']),('PASS',102400))
        self.assertEqual((result['value_errors'],result['phase_errors']),(0,0))
        self.assertAlmostEqual(result['score']/(result['num_qubits']**2*result['toffoli_count']),
                               result['repetition_factor'])


if __name__ == '__main__':
    unittest.main()

