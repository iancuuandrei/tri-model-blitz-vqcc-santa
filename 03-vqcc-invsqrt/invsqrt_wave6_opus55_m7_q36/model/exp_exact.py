# exact chain (ideal HO, exact MAIN 26 digits), LP margins; timing per LP
import sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C
from lp7 import lp_word
t0 = time.time()
x = C.xs_all(); n, k = C.norm(x); Q, d, delta = C.root(n)
S1 = C.div1(delta, d, F1=20)
V = C.div2_dividend(S1)
S2 = C.div2(V, d, F2=20)
P2 = C.P_from(S2)
Cf = C.ho_ideal_C(P2)
print('C range', Cf.min(), Cf.max(), flush=True)
Nreg = np.round(P2 + Cf).astype(np.int64)
N = (1 << 27) + Nreg
print('N/d range', (N / d).min(), (N / d).max(), flush=True)
S3 = C.main_div(N, d, F3=8)
W, Yodd = C.word_from_main(S3, k)
Yex = 2.0 ** 36 / np.sqrt(n.astype(np.float64))
print('Yodd - 2^36/sqrt(n) range', (Yodd - Yex).min(), (Yodd - Yex).max(), flush=True)
np.save(r'..\analysis\W_exact.npy', W)
for nr in (33, 32):
    t1 = time.time()
    r = lp_word(W, n_rot=nr, verbose=True)
    print(f'exact chain, {nr} rot: {r}  ({time.time()-t1:.0f}s)', flush=True)
