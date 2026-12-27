# SPDX-License-Identifier: Apache-2.0
# Gen 4 revision of the local DQI arena source. See NOTICE for changes.
"""Count generated gates and live wires without materializing Clifford networks."""

from projective import RandomizedDecoder as Decoder
import json


class Counter(Decoder):
    def begin(self):
        # The random input permutation contains only classical operations
        # and linear maps and needs one temporary word before the CF.
        from decoder import Decoder as Base

        h = Base.begin(self)
        self.release(self.alloc())
        self.base = 0
        return h

    def finish(self, h):
        from decoder import Decoder as Base

        Base.finish(self, h)

    def linear(self, *args, **kwargs):
        pass

    def product_phase(self, *args, **kwargs):
        pass

    def product(self, a, b, t, **kwargs):
        self.cost[self.epoch] += len(self.F.tensor[len(a)])

    def phase_sweep(self, u, e):
        self.tag("zero Forney")
        with self.zero(u[0]):
            pass
        self.cost["zero Forney"] *= self.F.n - int(self.projective)

    def filter_product(self, x, y, z, a, b, c):
        if any(c):
            self.cost[self.epoch] += 42


def count():
    c = Counter(12, 35, lambda _: None)
    c.run()
    T = sum(c.cost.values())
    Q = c.peak
    print(json.dumps(dict(width=Q, count=T, by_stage=c.cost, peak_by_stage=c.peak_log), indent=2))


if __name__ == "__main__":
    count()
