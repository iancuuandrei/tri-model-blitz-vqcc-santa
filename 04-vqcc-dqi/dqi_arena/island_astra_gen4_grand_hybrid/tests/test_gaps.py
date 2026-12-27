# SPDX-License-Identifier: Apache-2.0
# Gen 4 revision of the local DQI arena source. See NOTICE for changes.
"""A subfield lets us exercise selected 12-bit Euclidean gap branches often."""

import random
import unittest
from test_math import Field, Symbolic, polymul


def lost_degrees(field, polynomial):
    b = polynomial[::2]
    odd = polynomial[1::2]
    a = [x ^ field.mul(odd[0], y) for x, y in zip(odd, b)][1:]
    result = []
    while a and any(a):
        drop = next(i for i, v in enumerate(a) if v)
        if drop:
            result.append((len(b) - 1, drop))
        a = a[drop:]
        r = field.inv(a[0])
        m = len(b) - len(a)
        for i in range(m + 1):
            factor = field.mul(b[i], r)
            for j, v in enumerate(a):
                b[i + j] ^= field.mul(factor, v)
        b, a = a, b[m + 1 :]
    return result


class GapTests(unittest.TestCase):
    def test_isolated_gaps(self):
        field = Field(12)
        rng = random.Random(4373)
        mags = random.Random(4374)
        want = {30: 4, 56: 8, 89: 11, 135: 17, 151: 16}
        for i in range(max(want) + 1):
            xs = rng.sample(range(1, 64), 31)
            if i not in want:
                continue
            d = Symbolic(field, 35)
            loc = [1]
            moments = [0] * 35
            for x in xs:
                loc = polymul(field, loc, [1, field.inv(x)])
                value = mags.randint(1, 4095)
                d.roots[x] = value
                for j in range(70):
                    value = field.mul(value, x)
                    if j >= 35:
                        moments[69 - j] ^= value
            loc.extend([0] * 4)
            self.assertEqual(lost_degrees(field, loc), [(want[i], 1)])
            u, h = d.words(loc), d.words(moments)
            d.interpolate(u, h)
            self.assertEqual(d.vals(u), loc)
            self.assertEqual(d.vals(h), moments)
            self.assertEqual(d.peak - len(d.free), 12 * 71)


if __name__ == "__main__":
    unittest.main()
