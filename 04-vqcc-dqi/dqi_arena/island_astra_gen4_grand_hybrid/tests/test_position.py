# SPDX-License-Identifier: Apache-2.0
# Gen 4 revision of the local DQI arena source. See NOTICE for changes.
"""All locator values through the actual 11-Toffoli position circuit."""

import unittest
import numpy as np
import kickmix as km
from dqi import verify_submission_dqi as official
from decoder import Decoder
from field import lin


class Position(unittest.TestCase):
    def test_root_phase(self):
        lines = []
        dec = Decoder(12, 35, lines.append)
        a, b = dec.alloc(), dec.alloc()
        dec.projective = False
        pos = 137
        dec.phase_point(a, b, pos)
        c = km.Circuit("".join(lines))
        self.assertEqual(c.operation_statistics().num_toffoli_like, 11)
        self.assertEqual(c.num_qubits, 35)
        n = 8192
        rng = np.random.default_rng(433109)
        masks = rng.integers(0, 4096, size=(n, 1), dtype=np.int64)
        loc = np.concatenate((np.arange(4096, dtype=np.int64), np.zeros(4096, dtype=np.int64)))
        values = np.tile(np.arange(4096, dtype=np.int64), 2)
        data = official.to_bits(np.column_stack((loc, values)), 12)
        q = km.array([km.q(i) for i in range(24)])
        ctrl = km.array([km.b(i) for i in range(12 * pos, 12 * (pos + 1))])
        scratch = km.array([km.q(i) for i in range(24, 35)])
        gf = km.GF2Field(12)
        scale = gf.pow(gf.primitive_element, (-104 * pos) % 4095)
        expected = [
            not x and ((gf.mul(scale, lin(dec.F.to_public, int(y))) & int(m)).bit_count() & 1)
            for x, y, m in zip(loc, values, masks[:, 0])
        ]
        sim = km.Simulator(n, seed=612)
        sim.write_across_shots(q, data)
        sim.write_across_shots(ctrl, official.to_bits(masks, 12))
        sim.do(c)
        np.testing.assert_array_equal(sim.read_across_shots(q), data)
        np.testing.assert_array_equal(sim.read_across_shots(ctrl), official.to_bits(masks, 12))
        np.testing.assert_array_equal(sim.read_phase_flipped_across_shots(), expected)
        self.assertFalse(sim.read_across_shots(scratch).any())


if __name__ == "__main__":
    unittest.main()
