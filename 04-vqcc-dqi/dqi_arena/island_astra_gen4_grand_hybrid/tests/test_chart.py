# SPDX-License-Identifier: Apache-2.0
"""A complete word at a zero of the projectively transformed locator."""

import unittest
import numpy as np
import kickmix as km
from dqi import verify_submission_dqi as official
from decoder import Decoder
from field import lin


class Chart(unittest.TestCase):
    def test_pole_and_finite_masks(self):
        lines = []
        dec = Decoder(12, 35, lines.append)
        a, b = dec.alloc(), dec.alloc()
        pos = 173
        dec.phase_point(a, b, pos)
        c = km.Circuit("".join(lines))
        self.assertEqual(c.operation_statistics().num_toffoli_like, 11)
        gf = km.GF2Field(12)
        y = gf.pow(gf.primitive_element, pos)
        x = gf.div(y, y ^ 1)
        ix = next(i for i in range(4095) if gf.pow(gf.primitive_element, i) == x)
        n = 8192
        rng = np.random.default_rng(2831)
        masks = rng.integers(0, 4096, (n, 2), dtype=np.int64)
        values = np.tile(np.arange(4096, dtype=np.int64), 2)
        loc = np.concatenate((np.arange(4096, dtype=np.int64), np.zeros(4096, dtype=np.int64)))
        expected = []
        for root, v, (m0, mx) in zip(loc, values, masks, strict=True):
            raw = lin(dec.F.to_public, int(v))
            e = gf.div(gf.mul(raw, gf.pow(1 ^ y, 70)), gf.pow(y, 103))
            finite_hi = gf.mul(e, gf.pow(x, 70))
            expected.append(
                not root and (((int(mx) & e).bit_count() ^ (int(m0) & finite_hi).bit_count()) & 1)
            )
        sim = km.Simulator(n, seed=860)
        data = official.to_bits(np.column_stack((loc, values)), 12)
        controls = official.to_bits(masks, 12)
        q = km.array([km.q(i) for i in range(24)])
        scratch = km.array([km.q(i) for i in range(24, c.num_qubits)])
        mb = km.array([km.b(i) for p in (0, ix) for i in range(12 * p, 12 * p + 12)])
        sim.write_across_shots(q, data)
        sim.write_across_shots(mb, controls)
        sim.do(c)
        np.testing.assert_array_equal(sim.read_across_shots(q), data)
        np.testing.assert_array_equal(sim.read_across_shots(mb), controls)
        np.testing.assert_array_equal(sim.read_phase_flipped_across_shots(), expected)
        self.assertFalse(sim.read_across_shots(scratch).any())

    def test_skipped_point(self):
        lines = []
        d = Decoder(12, 35, lines.append)
        d.phase_point(d.alloc(), d.alloc(), 0)
        self.assertEqual(lines, [])
