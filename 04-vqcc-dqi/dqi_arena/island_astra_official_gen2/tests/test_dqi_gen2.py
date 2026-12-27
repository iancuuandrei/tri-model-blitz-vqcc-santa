# SPDX-License-Identifier: Apache-2.0
"""Run from the island directory with python -m unittest discover -s tests -v.

The unsalted official CLI certificate for the cubic binary records Q=1345,
T=538306, k=0/102400, eps_plus=0.0008660587301657926, S=1160060175855.8875
and a score ratio of 21.067410201924737 against Google. The tests recompute
the bound, scores and ratio from the two raw reports in the manifest.
"""

import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import unittest

import kickmix as km
import numpy as np
from dqi import verify_submission_dqi as official

from decoder import Decoder
from field import Field, basis, lin, xor
from filters import factors
from gates import Gates
from stress import simulate, syndromes


BASE = Path(__file__).resolve().parents[1]
NAME = "dqi_official_gen2"


class PrimitiveTests(unittest.TestCase):
    def test_tensor(self):
        f = Field()
        self.assertEqual(len(f.tensor[12]), 42)
        gf = km.GF2Field(12)
        self.assertEqual((gf.modulus, gf.primitive_element), (0x1053, 2))
        for x, y in itertools.product(basis(12), repeat=2):
            z = xor(c for a, b, c in f.tensor[12] if a & x and b & y)
            self.assertEqual(lin(f.to_public, z), gf.mul(lin(f.to_public, x), lin(f.to_public, y)))
        gates = []
        g = Gates(f, gates.append)
        a, b, c = g.alloc(), g.alloc(), g.alloc()
        g.product(a, b, c)
        circuit = km.Circuit("".join(gates))
        self.assertEqual(
            (circuit.num_qubits, circuit.operation_statistics().num_toffoli_like), (36, 42)
        )

    def test_inverse(self):
        out = []
        g = Gates(Field(), out.append)
        a, b = g.alloc(), g.alloc()
        with g.reciprocal(a) as inv:
            g.add(inv, b)
        self.assertEqual(g.peak - len(g.free), 24)
        c = km.Circuit("".join(out))
        self.assertEqual(c.operation_statistics().num_toffoli_like, 66)
        gf = km.GF2Field(12)
        words = np.arange(4096, dtype=np.int64)
        expected = np.array(
            [
                lin(g.F.to_internal, gf.invert(lin(g.F.to_public, x))) if x else 0
                for x in range(4096)
            ],
            dtype=np.int64,
        )
        sim = km.Simulator(4096, seed=337)
        sim.write_across_shots(km.array([km.q(i) for i in a]), official.to_bits(words[:, None], 12))
        sim.do(c)
        actual = sim.read_across_shots(km.array([km.q(i) for i in b]))
        np.testing.assert_array_equal(actual, official.to_bits(expected[:, None], 12))
        self.assertFalse(
            sim.read_across_shots(km.array([km.q(i) for i in range(24, c.num_qubits)])).any()
        )
        self.assertFalse(sim.read_phase_flipped_across_shots().any())

    def test_masked_forney(self):
        # Exhaust the denominator at a nonzero position with mixed root flags.
        for streamed, scratch in ((True, 33), (False, 44)):
            buf = []
            d = Decoder(12, 35, buf.append, streamed=streamed)
            a, b, y = d.alloc(), d.alloc(), d.alloc()
            j = 365
            d.phase_point(a, b, y, j)
            c = km.Circuit("".join(buf))
            self.assertEqual(c.operation_statistics().num_toffoli_like, 80)
            self.assertEqual(c.num_qubits, 36 + scratch)
            rng = np.random.default_rng(907)
            odd = np.tile(np.arange(4096), 2)
            ev = odd.copy()
            ev[4096:] ^= 1
            val = rng.integers(1, 4096, size=len(odd))
            mask = rng.integers(0, 4096, size=len(odd))
            sim = km.Simulator(len(odd), seed=1063)
            qubits = km.array([km.q(i) for i in range(36)])
            data = official.to_bits(np.column_stack((ev, odd, val)), 12)
            sim.write_across_shots(qubits, data)
            sim.write_across_shots(
                km.array([km.b(i) for i in range(12 * j, 12 * (j + 1))]),
                official.to_bits(mask[:, None], 12),
            )
            sim.do(c)
            gf = km.GF2Field(12)
            scale = gf.pow(gf.primitive_element, (-70 * j) % 4095)
            expected = []
            for den, even, y0, m in zip(odd, ev, val, mask):
                z = (
                    0
                    if not den or den != even
                    else gf.mul(
                        scale, gf.div(lin(d.F.to_public, int(y0)), lin(d.F.to_public, int(den)))
                    )
                )
                expected.append((z & int(m)).bit_count() & 1)
            np.testing.assert_array_equal(sim.read_phase_flipped_across_shots(), expected)
            np.testing.assert_array_equal(sim.read_across_shots(qubits), data)
            self.assertFalse(
                sim.read_across_shots(km.array([km.q(i) for i in range(36, c.num_qubits)])).any()
            )

    def test_shifted_evaluator(self):
        f = Field()
        for left_size, r in [(1, 1), (2, 3), (17, 18)]:
            rank = factors(f, left_size, r)
            self.assertEqual(len(rank), left_size + r - 1)
            for i, j in itertools.product(range(left_size), range(r)):
                v = [
                    xor(f.mul(f.mul(x[i], y[j]), z[k]) for x, y, z in rank)
                    for k in range(left_size + r - 1)
                ]
                self.assertEqual(v, [int(k == i + j) for k in range(left_size + r - 1)])

    def test_small_every_word_and_mask_bit(self):
        # All 1,079 admissible words, each with a zero mask and 21 basis masks.
        spec = official.ProblemSpecDQI.benchmark_instance(m=7, degree=3, n=4)
        gf = km.GF2Field(3, modulus=11, primitive_element=2)
        out = []
        d = Decoder(3, 2, out.append)
        d.run()
        c = km.Circuit("".join(out))
        h, target = [], []
        for weight in range(3):
            for positions in itertools.combinations(range(7), weight):
                for values in itertools.product(range(1, 8), repeat=weight):
                    errors = dict(zip(positions, values))
                    h.append(syndromes(spec, gf, errors))
                    target.extend(
                        [0] + [(errors.get(j, 0) >> k) & 1 for j in range(7) for k in range(3)]
                    )
        masks = np.zeros((22, 7), dtype=np.int64)
        for i in range(21):
            masks[i + 1, i // 3] = 1 << (i % 3)
        self.assertEqual(len(target), 23738)
        err = simulate(c, spec, np.repeat(h, 22, axis=0), np.tile(masks, (len(h), 1)), target, 7451)
        for key, values in err.items():
            self.assertEqual(int(values.sum()), 0, key)


class ArtifactTests(unittest.TestCase):
    def test_native_export(self):
        path = BASE / (NAME + ".kmb")
        meta = json.loads((BASE / (NAME + ".build.json")).read_text())
        data = path.read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), meta["sha256"])
        c = km.Circuit.from_file(io.BytesIO(data), format="kmb")
        spec = official.ProblemSpecDQI.benchmark_instance()
        quantum, bits, scratch = official.validate_registers(c, spec)
        self.assertEqual(quantum, [km.q(i) for i in range(840)])
        self.assertEqual(bits, [km.b(i) for i in range(49140)])
        self.assertEqual(len(scratch), meta["num_qubits"] - 840)
        stats = c.operation_statistics()
        self.assertEqual(stats.num_z_pow(), 0)
        self.assertEqual(stats.num_toffoli_like, sum(meta["by_stage"].values()))
        self.assertEqual(
            meta["by_stage"]["root flag"] + meta["by_stage"]["masked Forney"], 80 * 4095
        )
        self.assertEqual(meta["num_ops"], len(c))

    def test_certificates(self):
        data = json.loads((BASE / "results_dqi_official_gen2.json").read_text())
        ref, run = data["reference"], data["official"]
        for result in (ref, run):
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(
                tuple(result[k] for k in ("m", "n", "degree", "r", "verified_shots", "log2_delta")),
                (4095, 70, 12, 2016, 102400, -128),
            )
            k = result["value_errors"] + result["phase_errors"]
            eps = official.clopper_pearson_upper_bound(k, 102400)
            self.assertEqual(eps, result["effective_error_rate"])
            self.assertLess(eps, 1 / 16)
            score = (
                official.repetition_overhead(eps)
                * result["num_qubits"] ** 2
                * result["toffoli_count"]
            )
            self.assertEqual(score, result["score"])
        self.assertEqual(data["k"], run["value_errors"] + run["phase_errors"])
        self.assertEqual((run["num_qubits"], run["toffoli_count"]), (1345, 538306))
        self.assertEqual(ref["num_qubits"], 1893)
        self.assertEqual(ref["toffoli_count"], 5725108.382109375)
        self.assertEqual(data["stress"]["groups"]["consecutive_zeros"]["shots"], 36)
        self.assertEqual(data["stress"]["groups"]["double_zero_all_weights"]["shots"], 132)
        self.assertEqual(sum(v["shots"] for v in data["stress"]["groups"].values()), 928)
        self.assertEqual(data["speedup_vs_reference"], ref["score"] / run["score"])
        self.assertEqual(run["circuit_sha256"], data["build"]["sha256"])
        self.assertEqual(data["stress"]["sha256"], run["circuit_sha256"])
        self.assertTrue(math.isclose(data["eps_plus"], run["effective_error_rate"]))
        for name, result in data["stress"]["groups"].items():
            for key in ("syndrome_errors", "scratch_errors", "mask_errors"):
                self.assertEqual(result[key], 0, (name, key))
            self.assertEqual(result["phase_errors"], 0, name)


if __name__ == "__main__":
    unittest.main()
