# SPDX-License-Identifier: Apache-2.0
"""Randomize the nonzero pole independently of the input.

HMR on clean ancillas gives classical fair coins with no phase debt.
The diagonal moment transform and the matching mask barrel shift are
both exactly reversible on the public data. The Toffoli-like count is fixed.
"""

from decoder import Decoder
from gates import linear_network
from field import lin


class RandomizedDecoder(Decoder):
    def begin(self):
        h = super().begin()
        self.coins = self.measure(self.alloc())
        self.rotate_moments(h, 1)
        slots = self.F.n * self.m
        dest = self.bits
        self.bits += 2 * slots
        src = 0
        for bit, coin in enumerate(self.coins):
            # Two alternating, private bit arrays. The input masks are read-only.
            for j in range(slots):
                self.emit(f"BIT_STORE0 b{dest + j}\n")
            for shift in ((1 << bit) * self.m, 0):
                self.emit(f"PUSH_CONDITION if b{coin}\n")
                for j in range(slots):
                    self.emit(f"BIT_INVERT b{dest + j} if b{src + (j - shift) % slots}\n")
                self.emit("POP_CONDITION\n")
                self.emit(f"BIT_INVERT b{coin}\n")
            src = dest
            dest += slots if bit % 2 == 0 else -slots
        self.base = src
        return h

    def rotate_moments(self, h, sign):
        # Apply the linear map in physical register order inside each
        # classical branch. A branch-dependent wire rename would be invalid.
        for bit, coin in enumerate(self.coins):
            self.emit(f"PUSH_CONDITION if b{coin}\n")
            for i, word in enumerate(h):
                power = (sign * (i + 1) * (1 << bit)) % self.F.n
                scalar = lin(self.F.to_internal, self.F.exp[power])
                result, edges = linear_network(self.const(scalar), word)
                self.network(edges)
                for k, wire in enumerate(word):
                    if result[k] != wire:
                        other = result.index(wire)
                        self.swap(result[k], wire)
                        result[other], result[k] = result[k], wire
                assert result == word
            self.emit("POP_CONDITION\n")

    def mapped(self, bit):
        return bit + self.base if bit < self.m * self.F.n else bit

    def mask_z(self, q, b):
        super().mask_z(q, self.mapped(b))

    def mask_cz(self, x, y, b):
        super().mask_cz(x, y, self.mapped(b))

    def finish(self, h):
        self.rotate_moments(h, -1)
        super().finish(h)
