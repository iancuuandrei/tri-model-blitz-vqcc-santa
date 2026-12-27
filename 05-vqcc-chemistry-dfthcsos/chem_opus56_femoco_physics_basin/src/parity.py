# SPDX-License-Identifier: Apache-2.0
"""Additive (bank + position) parity relations in the batch-to-batch word changes."""
import femoco as f, guard
import json, sys
import numpy as np


def nullspace(cols):
    """GF(2) dependencies among integer-encoded columns: list of index masks."""
    piv, deps = {}, []
    for i, v in enumerate(cols):
        m = 1 << i
        while v:
            h = v.bit_length() - 1
            if h not in piv:
                piv[h] = (v, m)
                break
            v ^= piv[h][0]
            m ^= piv[h][1]
        else:
            deps.append(m)
    return deps


def reduce_basis(deps):
    """Reduced echelon form, so each relation shows its own leading bit once."""
    out = []
    for d in deps:
        for x in out:
            if d >> (x & -x).bit_length() - 1 & 1:
                d ^= x
        if d:
            low = d & -d
            out = [y ^ d if y & low else y for y in out] + [d]
    return sorted(out, key=lambda x: bin(x).count("1"))


res = {}
for name in sys.argv[1:]:
    t = f.load_table(f.TABLES[name])
    q, b, J = t["words"], t["brot"], 5
    A = len(q)
    full = A // 8 * 8
    bits = ((q[:, :, None] >> np.arange(b)) & 1).reshape(A, 15, J * b).astype(np.uint8)
    D = bits[:, 1:] ^ bits[:, :-1]
    mixed, inv, rel = [], [], []
    for k in range(14):
        X = D[:full, k].reshape(full // 8, 8, J * b)
        M = X ^ X[:, :1] ^ X[:1] ^ X[:1, :1]
        cols = [int("".join(map(str, M[:, 1:, c].ravel())), 2) for c in range(J * b)]
        raw = [int("".join(map(str, (X ^ X[:1, :1])[..., c].ravel())), 2) for c in range(J * b)]
        dm, dr = nullspace(cols), nullspace(raw)
        mixed.append(J * b - len(dm))
        inv.append(J * b - len(dr))
        rel.append(reduce_basis(dm))
    print(f"== {name}: delta rank per follower {inv}  mixed rank {mixed}  sum {sum(mixed)} + 35 initial = {sum(mixed) + 35}")
    show = lambda m: "+".join(f"s{i // b}b{i % b}" for i in range(J * b) if m >> i & 1)
    for k in (0, 1, 7, 13):
        print(f"   transition {k + 1}: ", " | ".join(show(m) for m in rel[k][:12]))
    res[name] = dict(delta_rank=inv, mixed_rank=mixed, mixed_total=sum(mixed) + 35, relations=[[show(m) for m in r] for r in rel])
(guard.WORK / "parity.json").write_text(json.dumps(res, indent=2))
