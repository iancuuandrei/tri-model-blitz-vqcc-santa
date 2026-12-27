import sys, pickle, time, itertools
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import numpy as np
import xagsyn as X
out = pickle.load(open(r'analysis\main_frames_reg7.pkl', 'rb'))
sets = {3: ['r22', 'r23', 'A4', 'A5', 'A6'], 4: ['r23', 'A3', 'A4', 'A5', 'A6'],
        5: ['r21', 'A0', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6'], 6: ['r23']}
for i in (3, 4, 5):
    uk, yk = out[i]
    Au = uk >> 7; tu = uk & 127
    fv = {f'r{17+b}': (tu >> b) & 1 for b in range(7)}
    fv.update({f'A{b}': (Au >> b) & 1 for b in range(7)})
    names = sets[i]
    f = {}
    for j in range(len(uk)):
        key = tuple(int(fv[nm][j]) for nm in names)
        f[key] = int(yk[j])
    print(f'y{i}: inputs {names}, care points {len(f)}', flush=True)
    for kk in range(0, 7):
        t0 = time.time()
        c = X.synth(f, len(names), kk)
        print(f'   k={kk}: {"SAT" if c else "UNSAT"} ({time.time()-t0:.1f}s)', flush=True)
        if c:
            pickle.dump((names, c), open(rf'analysis\frame_y{i}_xag.pkl', 'wb'))
            break
