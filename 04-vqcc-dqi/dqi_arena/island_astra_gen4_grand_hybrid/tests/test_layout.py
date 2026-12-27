# SPDX-License-Identifier: Apache-2.0
# Gen 4 revision of the local DQI arena source. See NOTICE for changes.
"""Check phase-correction predicates still point at the owning wire after Laurent elimination."""

import unittest
from count import Counter


class Auditor(Counter):
    def __init__(self):
        super().__init__(12, 35, lambda _: None)
        self.bad = []

    def step(self, f, g, rows, prior, back):
        addresses = g[0][:]
        super().step(f, g, rows, prior, back)
        if addresses != g[0]:
            self.bad.append((len(g), back, addresses, g[0]))


class Layout(unittest.TestCase):
    def test_pivot_ownership(self):
        d = Auditor()
        d.run()
        self.assertEqual(d.bad, [])


if __name__ == "__main__":
    unittest.main()
