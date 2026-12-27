# SPDX-License-Identifier: Apache-2.0
"""Count generated gates and live wires without materializing Clifford networks."""

from decoder import Decoder
import json


class Counter(Decoder):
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
        self.cost["zero Forney"] *= self.F.n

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
