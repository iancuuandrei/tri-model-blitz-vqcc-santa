# search per-row tail carry rules for DIV1 (F1=4): keep final remainder LSB constant (telescoping), minimise D1 error
import sys, itertools, time
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C
x = C.xs_all(); n, k = C.norm(x); Q, d, delta = C.root(n)
key = d.astype(np.int64) * 65536 + (delta + 32768)
uk = np.unique(key)
rng = np.random.default_rng(5)
sub = uk if len(sys.argv) > 1 and sys.argv[1] == 'all' else rng.choice(uk, 300000, replace=False)
du = (sub // 65536).astype(np.int64); deu = (sub % 65536 - 32768).astype(np.int64)
F1 = 4
exact = [t + F1 for t in range(5, -5, -1)]   # t = 5..-4 exact (e = 9..0)
S0, R0 = C.nr_div(deu << F1, du, exact, return_R=True)   # S0 has final sign appended; drop it
S0 = S0[:-1]
D1ex = deu.astype(np.float64) / du
def bit(i):
    return np.zeros_like(du) if i < 0 else (du >> i) & 1
OPTS = ['r', 'r2', 's', 'ns', 'sr_r2', 'sr2_r', 's1_r', 's0_r', 'r_or_s', 'r_and_s']
def carry(opt, j, s):
    r, r2 = bit(j - 1), bit(j - 2)
    if opt == 'r': return r
    if opt == 'r2': return r2
    if opt == 's': return s
    if opt == 'ns': return 1 - s
    if opt == 'sr_r2': return np.where(s == 1, r, r2)
    if opt == 'sr2_r': return np.where(s == 1, r2, r)
    if opt == 's1_r': return np.where(s == 1, 1, r)
    if opt == 's0_r': return np.where(s == 1, r, 0)
    if opt == 'r_or_s': return r | s
    if opt == 'r_and_s': return r & s
def run_tail(rules, R, S):
    R = R.copy(); S = list(S)
    for j, opt in enumerate(rules, start=1):
        s = (R < 0).astype(np.int64)
        S.append(s.astype(bool))
        D = (du >> j) + carry(opt, j, s)
        R = np.where(s == 1, R + D, R - D)
    S.append(R < 0)
    return S, R
def score(rules):
    S, R = run_tail(rules, R0, S0)
    lsb = R & 1
    tele = lsb.min() == lsb.max()
    D1m = C.mid_value2(S).astype(np.float64) * 2.0 ** -13
    e = (D1m - D1ex) * 2 ** 13
    return tele, e.min(), e.max(), np.sqrt((e ** 2).mean())
# greedy beam search over 8 tail rows
t0 = time.time()
beam = [((), None)]
for j in range(1, 9):
    cand = []
    for pref, _ in beam:
        for o in OPTS:
            rules = pref + (o,)
            # complete with round for scoring
            full = rules + ('r',) * (8 - len(rules))
            tele, lo, hi, rms = score(full)
            cand.append((rules, (tele, lo, hi, rms)))
    # keep telescoping ones preferentially, by max abs error then rms
    def keyf(c):
        tele, lo, hi, rms = c[1]
        return (0 if tele else 1, max(-lo, hi), rms)
    cand.sort(key=keyf)
    beam = cand[:12]
    print(j, f'{time.time()-t0:.0f}s', [(b[0], tuple(round(v, 2) if isinstance(v, float) else v for v in b[1])) for b in beam[:4]], flush=True)
print('BEST', beam[0])
