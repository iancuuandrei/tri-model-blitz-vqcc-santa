# SPDX-License-Identifier: Apache-2.0
"""Paired disjoint-selector products. The nonlinear low-only term is a free linear lookup."""

import argparse
import json
from pathlib import Path

import numpy as np

from route import address, delta


def paired_truth(f, g, a, b):
    # a and b are disjoint high-address indicators.
    return ((a ^ g) & (b ^ f)) ^ (f & g)


def coefficients(f):
    """Expand functions on our 64+e partition in 1, [x=i], [x=i]y."""
    out = f.copy()
    extra = f.shape[-1] - 64
    out[..., 64:] ^= f[..., 1 : 1 + extra]
    out[..., 1:64] ^= f[..., :1]
    return out


class Program:
    def __init__(self):
        self.lines = []
        self.m = 0
        self.t = 0
        self.width = 0

    def gate(self, op, *q):
        self.lines.append(op + "".join(f" q{a}" for a in q))
        self.t += int(op == "CCX")

    def clear(self, a, b, q):
        k = self.m
        self.m += 1
        self.lines.extend((f"HMR q{q} b{k}", f"CZ q{a} q{b} if b{k}"))

    def xor(self, q, dest):
        self.lines.append(f"CX q{q} q{dest}")

    def x(self, q):
        self.lines.append(f"X q{q}")

    def add(self, col, low, dest):
        if col[0]:
            self.x(dest)
        for k in np.flatnonzero(col[1:]):
            self.xor(low[k + 1], dest)


def build(table, bits, params, n=14, high=64):
    import kickmix as km

    assert n == 14
    assert 32 <= high <= 64 and high % 2 == 0
    size = table.shape[0] // high
    batch = table.shape[1]
    assert 64 <= size <= 127 and len(table) == high * size and np.max(table) < (1 << (bits - 1))
    b = km.CircuitBuilder()
    sel = [q.id for q in b.create_quantum_register(n, "selection")]
    words = [b.create_quantum_register(bits, f"word_{k}") for k in range(batch)]
    dst = [word[i].id for word in words for i in range(bits - 1)]
    need = size - 7 + 5
    assert n + batch * bits + need <= 128
    work = [q.id for q in b.alloc_qubits(need)]
    p = Program()
    p.lines = [str(b.finish_circuit()).strip()]
    data = ((table[..., None] >> np.arange(bits - 1)) & 1).astype(np.uint8)
    data = data.reshape(high, size, -1).swapaxes(1, 2).copy()
    # Record reversible operations on the address and low-function basis.
    undo = []

    def ccx(a, b, dest):
        p.gate("CCX", a, b, dest)
        undo.append(("erase", a, b, dest))

    def cx(a, b):
        p.xor(a, b)
        undo.append(("CX", a, b))

    def steer():
        if len(params[0]) == 4:
            for bit in range(6):
                p.xor(sel[(bit - int(params[0, 3])) % 6], sel[6 + bit])
        for k, param in enumerate(params):
            rot, offset = param[:2]
            for bit in range(6):
                d = sel[6 + bit]
                if len(param) < 3 or ((int(param[2]) >> bit) & 1):
                    p.gate("CCX", sel[12 + k], sel[(bit - int(rot)) % 6], d)
                if (int(offset) >> bit) & 1:
                    p.xor(sel[12 + k], d)

    steer()
    low = [None] * size
    pos = 0
    for m in range(1, 64):
        v = m.bit_length() - 1
        rest = m ^ (1 << v)
        if rest:
            low[m] = work[pos]
            ccx(sel[v], low[rest], low[m])
            pos += 1
        else:
            low[m] = sel[v]
    # Boolean zeta change of basis. Entry 0 is the implicit constant.
    for bit in range(6):
        for j in range(1, 64):
            if not (j >> bit) & 1:
                cx(low[j | (1 << bit)], low[j])
    for m in range(64, size):
        low[m] = work[pos]
        ccx(sel[12], low[m - 63], low[m])
        pos += 1
    assert pos == size - 7
    ladder = work[pos:]
    ctrl = sel[6:12][::-1]
    # A common low function can be taken out of every high row.
    # Set high=0 to zero and use a direct single product for high=1.
    common = data[0].copy()
    data ^= common
    correction = common ^ np.bitwise_xor.reduce(data[::2] & data[1::2], axis=0)
    inputs = coefficients(data)

    def pair(h, a, b):
        # a = prefix and b = prefix AND last. Convert a to the 0 child.
        p.xor(b, a)
        f = inputs[h]
        g = inputs[h + 1]
        # Toggle each accumulator by differences; restore before HMR.
        left = np.zeros(size, np.uint8)
        right = left
        for k, q in enumerate(dst):
            if not np.any(f[k] | g[k]):
                continue
            p.add(left ^ g[k], low, a)
            p.add(right ^ f[k], low, b)
            left, right = g[k], f[k]
            p.gate("CCX", a, b, q)
        p.add(left, low, a)
        p.add(right, low, b)
        p.xor(b, a)

    def visit(prefix, depth, base):
        x = ctrl[depth]
        q = ladder[depth - 1]
        p.gate("CCX", prefix, x, q)
        threshold = high * 2 - 64
        if depth == 4 and base >= threshold:
            pair(threshold + (base - threshold) // 2, prefix, q)
        elif depth == 5:
            pair(base, prefix, q)
        else:
            p.xor(prefix, q)
            visit(q, depth + 1, base)
            p.xor(prefix, q)
            visit(q, depth + 1, base + (1 << (5 - depth)))
        p.clear(prefix, x, q)

    p.x(ctrl[0])
    visit(ctrl[0], 1, 0)
    p.x(ctrl[0])
    visit(ctrl[0], 1, 32)
    for col, d in zip(coefficients(correction), dst):
        p.add(col, low, d)
    for op, *q in reversed(undo):
        if op == "erase":
            p.clear(*q)
        else:
            p.gate(op, *q)
    steer()
    circuit = km.Circuit("\n".join(p.lines))
    assert circuit.operation_statistics().num_toffoli_like == p.t
    assert "Z_POW" not in str(circuit)
    assert circuit.num_qubits <= 128
    return circuit


def compile_family(source, folder, check=True):
    import kickmix as km

    with np.load(source) as d:
        table, params, batch, bits = d["table"], d["params"], int(d["batch"]), int(d["bits"])
        high = int(d["high"]) if "high" in d else 64
        data = {
            k: d[k] for k in ("U", "W", "H1_I", "H2_I", "Hsym_lower", "tree_edges", "angle_words")
        }
    a = len(data["angle_words"])
    assert np.array_equal(
        table[address(np.arange(a), len(table) // high, params, high)], data["angle_words"]
    )
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    np.savez(folder / "submission.npz", **data)
    records = []
    for k, diff in enumerate(delta(table, batch)):
        c = build(diff, bits, params, (a - 1).bit_length(), high)
        out = folder / f"angle_k_{k}.kmb"
        c.to_file(out, format="kmb")
        if check:
            from audit import inspect

            c = km.Circuit.from_file(out, format="kmb")
            expected = diff[address(np.arange(1 << 14), len(table) // high, params, high)]
            record = inspect(c, expected, bits)
        else:
            record = dict(
                toffoli=int(c.operation_statistics().num_toffoli_like), qubits=c.num_qubits
            )
        print(k, record, flush=True)
        records.append(record)
    result = dict(
        angles_toffoli=2 * sum(v["toffoli"] for v in records), audited=check, programs=records
    )
    Path(str(folder) + ".audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["angles_toffoli"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("folder")
    ap.add_argument("--no-audit", action="store_true")
    a = ap.parse_args()
    compile_family(a.source, a.folder, not a.no_audit)
