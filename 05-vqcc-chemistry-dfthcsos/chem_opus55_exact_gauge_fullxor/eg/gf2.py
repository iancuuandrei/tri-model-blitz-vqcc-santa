# SPDX-License-Identifier: Apache-2.0
"""Small GF(2) helpers on Python ints (bitsets)."""
def rank_of(vecs):
    basis = {}
    for v in vecs:
        while v:
            h = v.bit_length() - 1
            if h in basis:
                v ^= basis[h]
            else:
                basis[h] = v
                break
    return len(basis)

class Span:
    def __init__(self):
        self.b = {}
    def reduce(self, v):
        while v:
            h = v.bit_length() - 1
            if h in self.b:
                v ^= self.b[h]
            else:
                return v
        return 0
    def add(self, v):
        v = self.reduce(v)
        if v:
            self.b[v.bit_length() - 1] = v
            return True
        return False
    def __len__(self):
        return len(self.b)
