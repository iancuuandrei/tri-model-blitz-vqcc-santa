# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
def rank(vectors):
    basis={}
    for v in vectors:
        while v:
            k=v.bit_length()
            if k not in basis:
                basis[k]=v
                break
            v^=basis[k]
    return len(basis)

