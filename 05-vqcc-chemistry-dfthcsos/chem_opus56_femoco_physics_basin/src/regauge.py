# SPDX-License-Identifier: Apache-2.0
"""The free sign gauge: every row can be written with cos(theta) >= 0 in all 75 rotations.

Orbital p ends with amplitude u_p = (sine that created p) * product of the cosines of its later
rotations. Give every sine the sign of u_p * u_parent; then all cosines are nonnegative and the row is
unchanged up to one global sign, which neither error sees. On the grid cos >= 0 means bit b-1 = bit b-2,
so one of the b bits of every angle carries no information, whatever the table.
"""
import femoco as f
import guard
import mixed_rank as mr

import json
import sys

import numpy as np


def regauge(words, edges, brot):
    n, q = 1 << brot, 1 << (brot - 2)
    x = np.asarray(words) % n
    acute = np.minimum(x % (n // 2), n // 2 - x % (n // 2))  # |angle| folded into the first quadrant
    u = f.decode(x, edges, brot)
    acute[f.amplitudes(u, edges) < 1e-9] = 0  # words below a zero amplitude do nothing
    s = np.where(u < -1e-12, -1, 1)
    out = np.empty_like(x)
    zero = abs(u) < 1e-12
    for k in range(len(edges) - 1, -1, -1):
        p, c = edges[k]
        right = (acute[:, k] == q) & zero[:, p]  # cosine exactly zero: the sign of p is free
        s[right, p] = -s[right, c]
    for k, (p, c) in enumerate(edges):
        out[:, k] = (s[:, p] * s[:, c] * acute[:, k]) % n
    return out, u


if __name__ == "__main__":
    res = {}
    jobs = [("guarded", None), ("cold43", None), ("mine (15,127,28)", guard.ROOT / "runs" / "r15-cpu" / "submission.npz")]
    for name, path in jobs:
        if path is None:
            t = f.load_table(f.TABLES[name])
            words, edges, b = t["words"], t["edges"], t["brot"]
        else:
            z = np.load(path)
            words, edges, b = z["angle_words"], z["tree_edges"], 7
        new, u = regauge(words, edges, b)
        v = f.decode(new, edges, b)
        sign = np.sign(np.einsum("ij,ij->i", u, v))
        same = float(abs(v * sign[:, None] - u).max())
        bits = lambda q: ((q[:, :, None] >> np.arange(b)) & 1).astype(np.uint8)
        tie = float(np.mean(bits(new)[..., b - 1] == bits(new)[..., b - 2]))
        out = {}
        for tag, q in (("stored", words), ("regauged", new)):
            B = bits(np.asarray(q)).reshape(len(q), 15, 5, b)
            D = np.concatenate([B[:, :1], B[:, 1:] ^ B[:, :-1]], 1).reshape(len(q), 15, -1)
            out[tag] = sum(mr.mixed(D, 7, False))
        res[name] = dict(largest_row_change=same, share_bit6_equals_bit5=tie, active_output_bits=out)
        print(name, res[name], flush=True)
    (guard.WORK / "regauge.json").write_text(json.dumps(res, indent=1))
