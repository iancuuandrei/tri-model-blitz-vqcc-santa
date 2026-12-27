# SPDX-License-Identifier: Apache-2.0
"""Independent public-basis checks of reversible field arithmetic."""

import unittest
import numpy as np
import kickmix as km
from dqi import verify_submission_dqi as official
from decoder import Decoder
from field import lin


class FieldChecks(unittest.TestCase):
    def exercise(self, name, m, expected_t=None):
        out = []
        d = Decoder(m, 35, out.append)
        a, b, c = d.alloc(), d.alloc(), d.alloc()
        d.tag(name)
        if name == "product":
            d.product(a, b, c)
        elif name == "scaffold":
            with d.reciprocal(a) as r:
                d.add(r, c)
        elif name == "xor inverse":
            d.inv_into(a, c)
        elif name == "standalone":
            t = d.alloc()
            d.inv_into(a, t)
            d.add(t, c)
            d.del_inv_clean(a, t)
        else:
            raise ValueError(name)
        for q in a + b + c:
            # Touch deliberately idle inputs for the simulator.
            d.x(q)
            d.x(q)
        circ = km.Circuit("".join(out))
        cost = circ.operation_statistics().num_toffoli_like
        if expected_t is not None:
            self.assertEqual(expected_t, cost)
        gf = km.GF2Field(m)
        size = 1 << m
        # Every x for inverse and all binary basis pairs for multiplication,
        # followed by one non-trivial partner per x.
        xx = list(range(size)) + [1 << a for a in range(m) for _ in range(m)]
        yy = [(1753 * x + 317) % (size) for x in range(size)] + [
            1 << b for _ in range(m) for b in range(m)
        ]
        zz = [(x * 7 + 1) % (size) for x in range(len(xx))]
        data = []
        expect = []
        for x, y, z in zip(xx, yy, zz, strict=True):
            f = gf.mul(x, y) if name == "product" else (gf.invert(x) if x else 0)
            data.append([lin(d.F.to_internal, v) for v in (x, y, z)])
            expect.append([lin(d.F.to_internal, v) for v in (x, y, z ^ f)])
        sim = km.Simulator(len(xx), seed=19297)
        q = km.array([km.q(i) for i in range(3 * m)])
        sim.write_across_shots(q, official.to_bits(np.asarray(data, dtype=np.int64), m))
        sim.do(circ)
        np.testing.assert_array_equal(
            sim.read_across_shots(q), official.to_bits(np.asarray(expect, dtype=np.int64), m)
        )
        self.assertFalse(sim.read_phase_flipped_across_shots().any())
        if circ.num_qubits > 3 * m:
            scratch = km.array([km.q(i) for i in range(3 * m, circ.num_qubits)])
            self.assertFalse(sim.read_across_shots(scratch).any())
        print(name, m, len(xx), cost, "PASS", flush=True)

    def test_primitive(self):
        for m in (4, 6, 12):
            for name, cost in [
                ("product", 42),
                ("scaffold", 66),
                ("xor inverse", 66),
                ("standalone", 102),
            ]:
                with self.subTest(m=m, name=name):
                    self.exercise(name, m, cost if m == 12 else None)
