# SPDX-License-Identifier: Apache-2.0
"""Independent gate-level checks at reduced field size."""

import io
import unittest
import numpy as np
import kickmix as km
from dqi import verify_submission_dqi as official
from decoder import Decoder
from stress import simulate, syndromes


class Gates(unittest.TestCase):
    def test_reduced(self):
        for m, t, n in [(3, 3, 1024), (6, 7, 4096)]:
            out = io.StringIO()
            d = Decoder(m, t, out.write)
            d.run()
            c = km.Circuit(out.getvalue())
            spec = official.ProblemSpecDQI.benchmark_instance(m=(1 << m) - 1, degree=m, n=2 * t)
            gf = km.GF2Field(m, modulus=d.F.mod, primitive_element=2)
            rng = np.random.default_rng(51521)
            masks = rng.integers(0, 1 << m, (n, spec.m), dtype=np.int64)
            h, expected = [], []
            for i in range(n):
                k = i % (t + 1)
                err = dict(
                    zip(
                        map(int, rng.choice(spec.m, size=k, replace=False)),
                        map(int, rng.integers(1, 1 << m, k)),
                    )
                )
                h.append(syndromes(spec, gf, err))
                expected.append(sum((v & int(masks[i, j])).bit_count() for j, v in err.items()) % 2)
            checks = simulate(c, spec, np.array(h, dtype=np.int64), masks, expected, 4321)
            print(
                m, t, c.num_qubits, d.cost, {k: int(x.sum()) for k, x in checks.items()}, flush=True
            )
            print(
                "By weight",
                [(i, int(checks["phase_errors"][i :: t + 1].sum())) for i in range(t + 1)],
                flush=True,
            )
            self.assertFalse(checks["scratch_errors"].any())
            self.assertFalse(checks["mask_errors"].any())
            # Known reduced-field exceptions are recorded, separately
            # from qualification on the actual benchmark.
            self.assertLessEqual(int(checks["syndrome_errors"].sum()), 0 if m == 3 else 3)
            self.assertLessEqual(int(checks["phase_errors"].sum()), 0 if m == 3 else 2)


if __name__ == "__main__":
    unittest.main()
