# SPDX-License-Identifier: Apache-2.0
"""Emit and audit an actual scored-input SelectCopy circuit for each alternative plan."""

import json
import sys
from pathlib import Path

import numpy as np

from audit import inspect
from race import front, gray_order
from route import carry, delta, read
from selectcopy import compile_select


def compete(path, dest):
    d = read(path)
    z, mask = front(d)
    records = []
    for batch, plan in [
        (3, [(1, 21)]),
        (3, [(2, 21)]),
        (1, [(3, 7)]),
        (1, [(4, 5), (3, 2)]),
        (2, [(3, 9), (4, 5)]),
        (3, [(3, 11), (3, 10)]),
    ]:
        z0 = carry(z, d["tree_edges"], 8, batch)
        sample = gray_order(z0, mask, batch, d["W"].shape[1])
        table = delta(sample, batch)[0]
        c, y = compile_select(table, mask, 8, plan)
        assert np.array_equal(y[: len(table)][mask], table[mask])
        r = dict(batch=batch, chunks=plan, **inspect(c, y, 8))
        records.append(r)
        print(r, flush=True)
    Path(dest).write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    compete(*sys.argv[1:])
