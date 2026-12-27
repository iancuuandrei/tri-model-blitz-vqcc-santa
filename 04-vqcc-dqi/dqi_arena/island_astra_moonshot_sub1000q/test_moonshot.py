# SPDX-License-Identifier: Apache-2.0
"""Run the small tests anywhere with Python. WSL also checks the actual binary."""
import hashlib
import io
import json
import random
from pathlib import Path
import unittest

import field as f
from build import BASE, DEFAULT
from check import TestMachine, read_words, small
from decode import Decoder
from reversed_decoder import TransposedDecoder
from synth import Circuit

try:
    import kickmix as km
except ImportError:
    km = None


def load_words(machine, words, values):
    for i, row in enumerate(values):
        for word, v in zip(words, row, strict=True):
            machine.put([f'q{q}' for q in word], i, v)


class Algebra(unittest.TestCase):
    def test_compactor(self):
        from slots import exhaustive_positions
        self.assertEqual(exhaustive_positions(), 1941)

    def test_crt_mac(self):
        # Bilinearity reduces all field products to the 144 basis pairs.
        cases = [(a, b, (93*a+197*b) % 4096) for a in f.unit(12) for b in f.unit(12)]
        sim = TestMachine(len(cases))
        d = Circuit(sim)
        x, y, z = (d.alloc() for _ in range(3))
        load_words(sim, [x, y, z], cases)
        d.product(x, y, z)
        self.assertEqual(sum(d.cost.values()), 42)
        for i, (a, b, c) in enumerate(cases):
            expected = f.raw(f.apply(f.public, a), f.apply(f.public, b))
            self.assertEqual(read_words(sim, [x, y, z], i), [a, b, c ^ f.apply(f.internal, expected)])

    def test_inverse_exhaustive(self):
        sim = TestMachine(4096)
        d = Circuit(sim)
        x, out = d.alloc(), d.alloc()
        load_words(sim, [x], [[a] for a in range(4096)])
        with d.reciprocal(x) as inv:
            d.xor(inv, out)
        self.assertEqual(sum(d.cost.values()), 66)
        self.assertEqual(d.peak, 54)
        for i in range(4096):
            self.assertEqual(read_words(sim, [x, out], i), [i, f.inv(i)])
        self.assertEqual(sim.phase, 0)
        self.assertTrue(all(sim.bits[f'q{q}'] == 0 for q in d.free))

    def test_reciprocal_tail(self):
        self.check_tail(Decoder, (2, 3, 5, 6, 9, 12, 14, 21, 28))

    def test_quintic_reciprocal(self):
        self.check_tail(TransposedDecoder, (2,3,4,8,12,13,14,15,16,17,18,19,20,21,24,28,30,44,58))

    def check_tail(self, cls, sizes):
        rng = random.Random(22602)
        for n in sizes:
            cases = [[rng.randrange(1, 4096)] + [rng.randrange(4096) for _ in range(n-1)] for _ in range(48)]
            sim = TestMachine(len(cases))
            d = cls(sim)
            data = [d.alloc() for _ in range(n)]
            load_words(sim, data, cases)
            d.invert_series(data)
            for i, s in enumerate(cases):
                r = read_words(sim, data, i)
                prod = [f.fold(f.mul(s[k], r[j-k]) for k in range(j+1)) for j in range(n)]
                self.assertEqual(prod, [1]+[0]*(n-1))
            self.assertEqual(sim.phase, 0)

    def test_terminal_weights(self):
        for chunks in ([1], [3, 2], [4, 2], [5, 4], [7, 5]):
            self.assertEqual(small(chunks, 15, 256), (0, 0))
            self.assertEqual(small(chunks, 15, 256, decoder=TransposedDecoder), (0, 0))

    def test_peak(self):
        d = Decoder(None)
        d.run(DEFAULT)
        self.assertLessEqual(d.peak, 980)
        self.assertEqual(d.cost['root tests'], 4095*11)
        self.assertEqual(d.cost['denominator'], 4095*42)
        self.assertEqual(d.cost['inverse phase'], 4095*39)
        self.assertEqual(sum(d.cost.values()), 1074486)

    def test_transposed_peak(self):
        d = TransposedDecoder(None)
        d.run([7, 7, 7, 5, 4, 5])
        self.assertEqual(d.peak, 978)
        self.assertEqual(d.cost['root tests'], 4095*11)
        self.assertEqual(d.cost['inverse phase'], 4095*69)
        self.assertEqual(sum(d.cost.values()), 966886)

    def test_coset_chien(self):
        # Coset transform vs direct evaluations, with inverse and wire order tested too.
        rng = random.Random(202612)
        for degrees in (range(0, 36, 2), range(1, 36, 2), range(35)):
            sim = TestMachine(32)
            d = Decoder(sim)
            words = [d.alloc() for _ in degrees]
            vals = [[rng.randrange(4096) for _ in degrees] for _ in range(32)]
            load_words(sim, words, vals)
            with d.transform9(zip(degrees, words)) as images:
                for i, row in enumerate(vals):
                    expect = [f.fold(f.mul(a, f.antilog[(455*j*k) % 4095]) for k, a in zip(degrees, row))
                              for j in range(9)]
                    self.assertEqual(read_words(sim, images, i), expect)
            for i, row in enumerate(vals):
                self.assertEqual(read_words(sim, words, i), row)


@unittest.skipUnless(km is not None, 'Requires the official Linux Kickmix extension')
class Native(unittest.TestCase):
    def test_official_layout_and_receipt(self):
        from dqi.verify_submission_dqi import ProblemSpecDQI, validate_registers
        path = Path(BASE+'.kmb')
        circuit = km.Circuit.from_file(str(path), format='kmb')
        manifest = json.loads(Path(BASE+'.build.json').read_text())
        stats = circuit.operation_statistics()
        self.assertEqual(circuit.num_registers, 4165)
        self.assertEqual(circuit.num_qubits, manifest['qubits'])
        self.assertEqual(stats.num_toffoli_like, manifest['toffoli'])
        self.assertNotIn('Z_POW', stats)
        *_, ancillas = validate_registers(circuit, ProblemSpecDQI.benchmark_instance())
        self.assertEqual(len(ancillas), 138)
        stream = io.BytesIO()
        circuit.to_file(stream, format='kmb')
        self.assertEqual(hashlib.sha256(stream.getbuffer()).hexdigest(), manifest['sha256'])
        receipt = json.loads(Path('results_dqi_moonshot.json').read_text())
        self.assertEqual(receipt['status'], 'PASS')
        self.assertEqual(receipt['circuit_sha256'], manifest['sha256'])
        self.assertEqual(receipt['verified_shots'], 102400)
        self.assertEqual(receipt['toffoli_count'], stats.num_toffoli_like)
        self.assertEqual(receipt['num_qubits'], circuit.num_qubits)

    def test_native_miniature(self):
        from dqi.verify_submission_dqi import verify, ProblemSpecDQI
        buf = io.StringIO()
        d = TransposedDecoder(buf.write, n=10, m=15)
        d.run([3, 2])
        result = verify(km.Circuit(buf.getvalue()), ProblemSpecDQI(15, 10, 12, 2016, 4096),
                        max_workers=1, seed=52)
        self.assertEqual(result['status'], 'PASS')
        self.assertLess(result['effective_error_rate'], 1/16)


if __name__ == '__main__':
    unittest.main()
