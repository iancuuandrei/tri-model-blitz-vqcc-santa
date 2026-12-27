# Ideal-word baselines: Y_w = floor / round of 2^36/sqrt(n); exact LP margin with 33 rotations.
import math, time, sys
import numpy as np
from ref import reference, word_lp, charge, TWO64
from chain import norm, word_bits, MAX_X

t0 = time.time()
target, tol = reference()
print('ref', time.time() - t0)
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = norm(x)
# exact floor(2^36/sqrt(n)) = isqrt(2^72 // n), via python ints on unique n
un, inv = np.unique(n, return_inverse=True)
fl = np.array([math.isqrt((1 << 72) // int(v)) for v in un], dtype=np.int64)
# round: floor(2^36/sqrt(n) + 1/2) = floor((2*2^36/sqrt(n) + 1)/2) ; 2^37/sqrt(n) floor = isqrt(2^74//n)
f2 = np.array([math.isqrt((1 << 74) // int(v)) for v in un], dtype=np.int64)
Yfl = fl[inv]; Yrd = ((f2 + 1) >> 1)[inv]
print('Y range', Yfl.min(), Yfl.max(), 'time', time.time() - t0)
for name, Y in (('floor', Yfl), ('round', Yrd)):
    W = (Y << k) & ((1 << 36) - 1)
    B = word_bits(W)
    const = np.zeros(MAX_X, np.uint64)
    for j in (33, 34, 35):
        const[B[j]] += np.uint64(1 << (64 - 36 + j))
    ang0 = [1 << (28 + j) for j in range(33)]
    ang, marg, wr, wx = word_lp(B[:33], const, target, tol, ang0, verbose=False)
    c, eps = charge(33, marg)
    print(f'{name}: margin {marg:,} worst {wr:.4f} at x={wx} charge {c:.3f}  ({time.time()-t0:.1f}s)')
