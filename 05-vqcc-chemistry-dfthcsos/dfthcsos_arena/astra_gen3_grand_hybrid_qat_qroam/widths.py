# SPDX-License-Identifier: Apache-2.0
"""Emit and audit two more feasible J choices using the same physical orbitals."""

import json
from pathlib import Path

import numpy as np

from audit import inspect
from paired import build
from route import address, delta, layout, read


def check_width(batch, high):
    info = layout(read("tuned26.npz"), batch, high=high, search=True)
    table = info["table"]
    params = info["params"]
    slots = address(np.arange(1 << 14), len(table) // high, params, high)
    assert np.array_equal(table[slots[: len(info["angle_words"])]], info["angle_words"])
    records = []
    for k, data in enumerate(delta(table, batch)):
        c = build(data, 8, params, 14, high)
        records.append(inspect(c, data[slots], 8))
    result = dict(
        batch=batch,
        high=high,
        low=len(table) // high,
        steering=params.tolist(),
        angles_toffoli=2 * sum(cost["toffoli"] for cost in records),
        max_qubits=max(cost["qubits"] for cost in records),
    )
    print(result, flush=True)
    return dict(result, programs=records)


if __name__ == "__main__":
    data = [check_width(2, 54), check_width(4, 64)]
    Path("other-widths26.json").write_text(json.dumps(data, indent=2) + "\n")
