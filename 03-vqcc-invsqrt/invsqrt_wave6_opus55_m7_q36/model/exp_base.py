# Baselines for the m=7 delta/d chain: ideal word, exact divisions + ideal HO + exact MAIN, LP margins.
import math
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C
from lp7 import lp_word

t0 = time.time()
x = C.xs_all()
n, k = C.norm(x)
Q, d, delta = C.root(n)
print('root ok', time.time() - t0, 'delta range', delta.min(), delta.max())

# ideal word: Yodd ~ 2^36/sqrt(n) -> round to odd? use round(2^36/sqrt(n))
un, inv = np.unique(n, return_inverse=True)
f2 = np.array([math.isqrt((1 << 74) // int(v)) for v in un], dtype=np.int64)
Yrd = ((f2 + 1) >> 1)[inv]
for nr in (33, 32):
    r = lp_word((Yrd << k) & ((1 << 36) - 1), n_rot=nr)
    print(f'ideal round word, {nr} rot: {r}', flush=True)

# exact chain: DIV1 with large F1 (exact), DIV2 exact, ideal HO, exact MAIN
S1 = C.div1(delta, d, F1=20)
V = C.div2_dividend(S1)
print('V range', V.min(), V.max())
S2 = C.div2(V, d, F2=20)
P2 = C.P_from(S2)                 # 2 P_mid
Pexact = -(delta.astype(np.float64) * 2.0 ** 21) / (d.astype(np.float64) ** 2)
print('P2/2 - Pexact range', (P2 / 2 - Pexact).min(), (P2 / 2 - Pexact).max())
Cf = C.ho_ideal_C(P2)
print('C range', Cf.min(), Cf.max())
Nreg = np.round(P2 + Cf).astype(np.int64)        # 2P + C
N = (1 << 27) + Nreg
print('N/d range', (N / d).min(), (N / d).max(), 2 ** 18, 2 ** 19)
S3 = C.main_div(N, d, F3=8)
W, Yodd = C.word_from_main(S3, k)
Yex = 2.0 ** 36 / np.sqrt(n.astype(np.float64))
print('Yodd - 2^36/sqrt(n) range', (Yodd - Yex).min(), (Yodd - Yex).max())
for nr in (33, 32):
    r = lp_word(W, n_rot=nr)
    print(f'exact chain (ideal HO, exact MAIN 26 digits), {nr} rot: {r}', flush=True)
print('time', time.time() - t0)
