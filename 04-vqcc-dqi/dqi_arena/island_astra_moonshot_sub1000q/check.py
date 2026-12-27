# SPDX-License-Identifier: Apache-2.0
"""Independent bit-packed gate interpreter for small, deterministic regression cases."""
from collections import defaultdict
import random
import field as f
from decode import Decoder


class TestMachine:
    def __init__(self, rows, seed=111):
        self.rows = rows
        self.r = random.Random(seed)
        self.ones = (1 << rows)-1
        self.bits = defaultdict(int)
        self.phase = 0

    def put(self, word, idx, val):
        for k in f.ones(val):
            self.bits[word[k]] ^= 1 << idx

    def __call__(self, text):
        v = self.bits
        for line in text.splitlines():
            op, a, *r = line.split()
            if op == 'CX':
                v[r[0]] ^= v[a]
            elif op == 'X':
                v[a] ^= self.ones
            elif op == 'CCX':
                v[r[1]] ^= v[a] & v[r[0]]
            elif op == 'CZ':
                self.phase ^= v[a] & v[r[0]] & v[r[2]]
            elif op == 'Z':
                self.phase ^= v[a] & v[r[1]]
            elif op == 'HMR':
                v[r[0]] = self.r.getrandbits(self.rows)
                self.phase ^= v[a] & v[r[0]]
                v[a] = 0
            elif op == 'CSWAP':
                b, c = r
                x = v[a] & (v[b] ^ v[c])
                v[b] ^= x
                v[c] ^= x
            elif op == 'SWAP':
                v[a], v[r[0]] = v[r[0]], v[a]
            elif op not in ('REGISTER', 'APPEND_TO_REGISTER'):
                raise ValueError(op)


def read_words(machine, words, i):
    return [sum(((machine.bits[f'q{q}'] >> i) & 1) << j for j, q in enumerate(word)) for word in words]


def small(chunks, m, rows=256, seed=42, skip=False, decoder=Decoder):
    n = 2*sum(chunks)
    machine = TestMachine(rows)
    rand = random.Random(seed)
    want, weights = 0, []
    for i in range(rows):
        wt = i % (n//2+1)
        weights.append(wt)
        errors = dict(zip(rand.sample(range(m), wt), [rand.randrange(1, 4096) for _ in range(wt)]))
        for j in range(m):
            mask = rand.randrange(4096)
            machine.put([f'b{12*j+k}' for k in range(12)], i, mask)
            if not skip:
                want ^= ((mask & errors.get(j, 0)).bit_count() & 1) << i
        for j in range(n):
            syn = f.fold(f.raw(val, f.exp[(j+1)*pos % 4095]) for pos, val in errors.items())
            machine.put([f'q{12*j+k}' for k in range(12)], i, syn)
    initial = machine.bits.copy()
    d = decoder(machine, n=n, m=m)
    d.run(chunks, skip)
    errors = 0
    for bit, val in machine.bits.items():
        if bit.startswith('q') or int(bit[1:]) < m*12:
            errors |= val ^ initial.get(bit, 0)
    actual = machine.phase ^ want
    print(chunks, rows, 'value', errors.bit_count(), 'phase', (actual & ~errors).bit_count(),
          'bad weights', [weights[i] for i in f.ones(actual | errors)][:20], flush=True)
    return errors, actual


if __name__ == '__main__':
    for blocks in [[1],[2],[3],[4],[2,2],[3,2],[4,2],[5,4],[7,5]]:
        small(blocks, 15, 2048)
