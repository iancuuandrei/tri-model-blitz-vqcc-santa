import sys, pickle, time
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import numpy as np
import xagsyn as X
out = pickle.load(open(r'analysis\main_frames_reg7.pkl', 'rb'))
# y5 with richer register features: try (r21, r22, r23, A0..A6) and smaller A subsets
i = 5
uk, yk = out[i]
Au = uk >> 7; tu = uk & 127
fv = {f'r{17+b}': (tu >> b) & 1 for b in range(7)}
fv.update({f'A{b}': (Au >> b) & 1 for b in range(7)})
for names in (['r21', 'r22', 'r23', 'A0', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6'], ['r21', 'A0', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6']):
    f = {}
    okf = True
    for j in range(len(uk)):
        key = tuple(int(fv[nm][j]) for nm in names)
        if key in f and f[key] != int(yk[j]):
            okf = False
        f[key] = int(yk[j])
    print(names, 'consistent', okf, 'points', len(f), flush=True)
    if not okf:
        continue
    for kk in range(3, 7):
        t0 = time.time()
        c = X.synth(f, len(names), kk)
        print(f'   k={kk}: {"SAT" if c else "UNSAT"} ({time.time()-t0:.1f}s)', flush=True)
        if c:
            pickle.dump((names, c), open(rf'analysis\frame_y5_xag_{len(names)}.pkl', 'wb'))
            break
