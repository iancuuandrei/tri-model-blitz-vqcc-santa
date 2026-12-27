# SPDX-License-Identifier: Apache-2.0
"""Which word bits of a table are constant, or repeat from batch to batch, on live angles?"""
import femoco as f, guard
import json, sys
import numpy as np

J = 5


def rank2(M):
    """GF(2) rank of a boolean matrix (rows as Python integers)."""
    rows = [int("".join("1" if x else "0" for x in r), 2) for r in M]
    rank = 0
    while rows:
        p = rows.pop()
        if p:
            rank += 1
            low = p & -p
            rows = [r ^ p if r & low else r for r in rows]
    return rank


out = {}
for name in sys.argv[1:]:
    t = f.load_table(f.TABLES[name])
    q, e, b = t["words"], t["edges"], t["brot"]
    rows = np.concatenate([t["one"], t["u"].reshape(-1, f.N)])
    amp = f.amplitudes(rows, e)
    live = amp > 1e-9
    bits = (q[:, :, None] >> np.arange(b)) & 1  # bit 0 = LSB
    A = len(q)
    print(f"== {name}: {A} rows, dead cells {(~live).sum()}")
    # Transitions between consecutive batches: how often does each bit plane stay equal on live cells?
    B = bits.reshape(A, 15, J, b)
    L = live.reshape(A, 15, J)
    both = L[:, 1:] & L[:, :-1]
    same = (B[:, 1:] == B[:, :-1])
    frac = [float(same[..., i][both].mean()) for i in range(b)]
    print("   P(bit equals the same bit one batch earlier), LSB first:", [round(x, 3) for x in frac])
    # Per-row constancy of the LSB chain in each slot.
    lsb = B[..., 0]
    chain = [float(np.mean([len(set(lsb[a, L[a, :, j], j])) <= 1 for a in range(A)])) for j in range(J)]
    print("   share of rows whose LSB is constant along the chain, by slot:", [round(x, 3) for x in chain])
    # Active bits: rank of the XOR-delta columns, constants removed.
    r_word = [rank2((B[:, k].reshape(A, -1) - B[0, k].reshape(1, -1)).T % 2) for k in range(15)]
    D = np.concatenate([B[:, :1], B[:, 1:] ^ B[:, :-1]], 1).reshape(A, 15, -1)
    r_delta = [rank2(((D[:, k] ^ D[:1, k])).T) for k in range(15)]
    print("   rank of word bits per loader ", r_word, "sum", sum(r_word))
    print("   rank of delta bits per loader", r_delta, "sum", sum(r_delta))
    print("   constant bit planes (whole table):", int((bits.min(0) == bits.max(0)).sum()), "of", 75 * b)
    out[name] = dict(same_as_previous_batch=frac, chain_constant_rows=chain, delta_rank=r_delta, delta_rank_sum=sum(r_delta), word_rank_sum=sum(r_word))
(guard.WORK / "bits.json").write_text(json.dumps(out, indent=2))
