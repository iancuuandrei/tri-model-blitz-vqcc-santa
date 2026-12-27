# SPDX-License-Identifier: Apache-2.0
"""Replay every paired KMB and compare against a real three-word SelectCopy-4 implementation."""

import io
import json
from pathlib import Path

import numpy as np

from audit import inspect
from paired import build
from race import front, gray_order
from route import address, carry, delta, read
from selectcopy import compile_select


def qualify(name):
    packed = read("packed" + name + ".npz")
    d = read("tuned" + name + ".npz")
    batch = int(packed["batch"])
    bits = int(packed["bits"])
    high = int(packed["high"])
    params = packed["params"]
    z, mask = front(d)
    row = carry(z, d["tree_edges"], bits, batch)
    alt = delta(gray_order(row, mask, batch, d["W"].shape[1]), batch)
    base = delta(packed["table"], batch)
    slots = address(np.arange(1 << 14), len(packed["table"]) // high, params, high)
    records = []
    for k, (diff, other) in enumerate(zip(base, alt, strict=True)):
        circuit = build(diff, bits, params, 14, high)
        buf = io.BytesIO()
        circuit.to_file(buf, format="kmb")
        path = Path("paired" + name) / f"angle_k_{k}.kmb"
        if buf.getvalue() != path.read_bytes():
            raise ValueError(f"KMB replay mismatch {path}")
        cost = inspect(circuit, diff[slots], bits)
        comp, y = compile_select(other, mask, bits, [(2, 21)])
        assert np.array_equal(other[mask], y[: len(mask)][mask])
        alt_cost = inspect(comp, y, bits)
        assert cost["toffoli"] < alt_cost["toffoli"]
        records.append(dict(k=k, paired=cost, selectcopy4=alt_cost))
        print(name, k, cost["toffoli"], alt_cost["toffoli"], flush=True)
    data = dict(
        programs=records,
        paired_toffoli=2 * sum(p["paired"]["toffoli"] for p in records),
        selectcopy4_toffoli=2 * sum(p["selectcopy4"]["toffoli"] for p in records),
        KMB_byte_replay=True,
    )
    Path("comparison" + name + ".json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    for name in ("27", "26"):
        qualify(name)
