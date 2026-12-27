import sys, pickle, time
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import xagsyn as X
tabs = pickle.load(open(r'analysis\main_frame_tabs.pkl', 'rb'))
res = {}
for key in sorted(tabs):
    tt = tabs[key]
    f = {}
    for kk, v in tt.items():
        A, top = kk >> 1, kk & 1
        xin = tuple(((A >> j) & 1) for j in range(7)) + (top,)
        f[xin] = v
    t0 = time.time()
    k, c = X.min_ands(f, 8, kmax=7, verbose=False)
    print(f'{key}: min ANDs {k}  ({time.time()-t0:.1f}s)', flush=True)
    res[key] = (k, c)
pickle.dump(res, open(r'analysis\main_frame_xag.pkl', 'wb'))
