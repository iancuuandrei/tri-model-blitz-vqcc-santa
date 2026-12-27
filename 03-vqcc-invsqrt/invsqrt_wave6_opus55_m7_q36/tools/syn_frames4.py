import sys, pickle, time
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import numpy as np
import xagsyn as X
which = sys.argv[1]   # e.g. post3, post4, post5, pre5
src = r'analysis\main_frames_post7.pkl' if which.startswith('post') else r'analysis\main_frames_reg7.pkl'
out = pickle.load(open(src, 'rb'))
i = int(which[-1])
sets = {'post3': ['r23', 'A3', 'A4', 'A5', 'A6'], 'post4': ['r21', 'A0', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6'],
        'post5': ['r23', 'A2', 'A3', 'A4', 'A5', 'A6'], 'pre5': ['r21', 'A0', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6']}
names = sets[which]
uk, yk = out[i]
Au = uk >> 7; tu = uk & 127
fv = {f'r{17+b}': (tu >> b) & 1 for b in range(7)}
fv.update({f'A{b}': (Au >> b) & 1 for b in range(7)})
f = {}
for j in range(len(uk)):
    key = tuple(int(fv[nm][j]) for nm in names)
    assert f.get(key, int(yk[j])) == int(yk[j])
    f[key] = int(yk[j])
print(which, names, 'points', len(f), flush=True)
for kk in range(2, 8):
    t0 = time.time()
    c = X.synth(f, len(names), kk)
    print(f'   k={kk}: {"SAT" if c else "UNSAT"} ({time.time()-t0:.1f}s)', flush=True)
    if c:
        pickle.dump((names, c), open(rf'analysis\frame_{which}_xag.pkl', 'wb'))
        break
