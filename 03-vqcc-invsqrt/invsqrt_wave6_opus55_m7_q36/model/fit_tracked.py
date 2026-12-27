# how predictable is the tracked carry from small feature sets? (DIV1 F1=4 tail, and DIV2 F2=0 tail)
import sys, itertools
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C, tailrules as TR
x = C.xs_all(); n, k = C.norm(x); Q, d, delta = C.root(n)
key = d.astype(np.int64) * 65536 + (delta + 32768)
uk = np.unique(key)
rng = np.random.default_rng(3); uk = rng.choice(uk, 400000, replace=False)
du = (uk // 65536).astype(np.int64); deu = (uk % 65536 - 32768).astype(np.int64)
def bit(i): return np.zeros_like(du) if i < 0 else (du >> i) & 1
for which in ('div1', 'div2'):
    log = {}
    base = TR.make('tracked')
    def carry(e, ctx):
        c = base(e, ctx)
        j = -e
        log[j] = (ctx['S'][-1].astype(np.int64).copy(), c.copy())
        return c
    if which == 'div1':
        S = C.nr_div(deu << 4, du, [t + 4 for t in range(5, -13, -1)], carry)
    else:
        S1 = C.nr_div(deu << 4, du, [t + 4 for t in range(5, -13, -1)], TR.make('tracked'))
        V = C.div2_dividend(S1)
        S = C.nr_div(V, du, [t - 8 for t in range(17, -1, -1)], carry)
    js = sorted(log)
    sj = {j: log[j][0] for j in js}; cj = {j: log[j][1] for j in js}
    print(which, 'tail rows', js)
    for j in js:
        feats = {'s': sj[j], 'sp': sj.get(j - 1, np.zeros_like(du)), 's2': sj.get(2, np.zeros_like(du)),
                 'spp': sj.get(j - 2, np.zeros_like(du)), 'r': bit(j - 1), 'r2': bit(j - 2), 'r3': bit(j - 3), 'r4': bit(j - 4)}
        best = None
        for nf in (2, 3, 4, 5):
            for combo in itertools.combinations(feats, nf):
                kk = np.zeros_like(du)
                for f in combo:
                    kk = kk * 2 + feats[f]
                # majority vote per key -> accuracy
                cnt1 = np.bincount(kk, weights=cj[j], minlength=1 << nf)
                cnt = np.bincount(kk, minlength=1 << nf)
                acc = (np.maximum(cnt1, cnt - cnt1)).sum() / len(du)
                if best is None or acc > best[0] + 1e-9:
                    best = (acc, combo)
            print(f'  row j={j}: best {nf}-feature fit acc {best[0]:.5f} with {best[1]}', flush=True)
            if best[0] > 0.99999:
                break
