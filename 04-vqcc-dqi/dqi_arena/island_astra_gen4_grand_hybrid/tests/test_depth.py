# SPDX-License-Identifier: Apache-2.0
"""Verify the forced pairs without depending on the compiled decoder."""

import unittest
import numpy as np
import kickmix as km
from dqi import verify_submission_dqi as official
from depth import force, missing
from stress import syndromes


class DepthTests(unittest.TestCase):
    def test_exact_pivot_distance(self):
        spec = official.ProblemSpecDQI.benchmark_instance()
        gf = km.GF2Field(spec.degree)
        for seed in (78143, 123974):
            rng = np.random.default_rng(seed)
            # Advance over the identical classical masks used in the gate tests.
            rng.integers(0, spec.q, (132, spec.m), dtype=np.int64)
            for i in range(132):
                r = i // 4
                while True:
                    err = force(gf, spec, rng, r)
                    if seed == 78143 or 0 not in err:
                        break
                self.assertIn(r, missing(gf, syndromes(spec, gf, err), 35), (seed, i, r))
