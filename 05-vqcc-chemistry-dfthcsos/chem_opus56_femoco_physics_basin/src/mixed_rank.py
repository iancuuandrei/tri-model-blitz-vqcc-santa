# SPDX-License-Identifier: Apache-2.0
"""Mixed-output rank: independent output bits of each delta loader that depend on both halves of the
address, F(h, l) ^ F(0, l) ^ F(h, 0) ^ F(0, 0), at every split of the row address. Counted on complete
banks (no partly filled one) and on all rows (missing addresses are left out).

Also the free gauge: bit 6 re-encoded so that every rotation has a nonnegative cosine-side radius.
"""
import femoco as f
import guard

import json
import sys

import numpy as np

J = 5


def rank2(M):
    M = np.unique(np.asarray(M, np.uint8), axis=0)
    rows = [int.from_bytes(np.packbits(r).tobytes(), "big") for r in M]
    rank, basis = 0, {}
    for r in rows:
        while r:
            h = r.bit_length()
            if h not in basis:
                basis[h] = r
                rank += 1
                break
            r ^= basis[h]
    return rank


def mixed(D, s, complete):
    A = len(D)
    low = 1 << s
    n = A // low if complete else -(-A // low)
    tot = []
    for k in range(D.shape[1]):
        F = np.zeros((n, low, D.shape[2]), np.uint8)
        have = np.zeros((n, low), bool)
        for h in range(n):
            part = D[h * low : (h + 1) * low, k]
            F[h, : len(part)] = part
            have[h, : len(part)] = True
        G = F ^ F[:1] ^ F[:, :1] ^ F[:1, :1]
        tot.append(rank2(G[have]))
    return tot


if __name__ == "__main__":
    out = {}
    for name in sys.argv[1:]:
        t = f.load_table(f.TABLES[name])
        b = t["brot"]
        canon = np.concatenate([t["one"], t["u"].reshape(-1, f.N)])
        for tag, words in (("as stored", t["words"]), ("canonical gauge", np.rint(f.angles_of(canon, t["edges"]) / (2 * np.pi / 2**b)).astype(np.int64) % 2**b)):
            A = len(words)
            bits = ((words[:, :, None] >> np.arange(b)) & 1).astype(np.uint8).reshape(A, 15, J, b)
            D = np.concatenate([bits[:, :1], bits[:, 1:] ^ bits[:, :-1]], 1).reshape(A, 15, -1)
            for s in range(5, 10):
                c, a = mixed(D, s, True), mixed(D, s, False)
                print(f"{name:12s} {tag:16s} split {11 - s}|{s}: complete banks {sum(c):4d} {c}  all rows {sum(a):4d}", flush=True)
                out[f"{name}/{tag}/{11 - s}|{s}"] = dict(complete=c, complete_sum=sum(c), all_rows=a, all_rows_sum=sum(a))
    (guard.WORK / "mixed_rank.json").write_text(json.dumps(out, indent=1))
