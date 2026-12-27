import sys, pickle, itertools
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import xagbdd as XB, xagsyn as X
for which in ('post4', 'pre5'):
    src = r'analysis\main_frames_post7.pkl' if which.startswith('post') else r'analysis\main_frames_reg7.pkl'
    out = pickle.load(open(src, 'rb'))
    i = int(which[-1])
    names = ['r21', 'A0', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6']
    uk, yk = out[i]
    Au = uk >> 7; tu = uk & 127
    fv = {f'r{17+b}': (tu >> b) & 1 for b in range(7)}
    fv.update({f'A{b}': (Au >> b) & 1 for b in range(7)})
    f = {tuple(int(fv[nm][j]) for nm in names): int(yk[j]) for j in range(len(uk))}
    best = None
    for perm in itertools.permutations(range(8)):
        if perm[0] not in (0, 7, 6):
            continue
        c = XB.build(f, 8, order=perm)
        if best is None or c['k'] < best['k']:
            best = c
            if c['k'] <= 6:
                break
    assert all(X.evaluate(best, k_) == v for k_, v in f.items())
    print(which, 'BDD ANDs', best['k'], flush=True)
    import os
    fn = rf'analysis\frame_{which}_xag.pkl'
    if not os.path.exists(fn):
        pickle.dump((names, best), open(fn, 'wb'))
