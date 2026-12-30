import numpy as np, time
B = r"D:\tri-model-blitz\04-google-quantum-vqcc"
c = np.load(B + r"\dfthcsos_arena\island_neon_real_femoco\femoco_ref_cache.npz", allow_pickle=False)
for k in c.files: print(k, c[k].shape, c[k].dtype, (float(c[k]) if c[k].ndim == 0 else ""))
e = np.load(B + r"\dfthcsos_arena\island_neon_real_femoco\femoco_h2s_eigs.npz", allow_pickle=False)
for k in e.files: print(k, e[k].shape, e[k].dtype)
ae = np.sort(e["all_eigs"])[::-1]
print("neg", ae[ae < 0][:5], ae[ae<0].size, "||G||", np.linalg.norm(ae))
tail = np.sqrt(np.cumsum(ae[::-1]**2)[::-1])
for K in [100,150,200,240,247,252,260,280,288,290,296,298,300,302,304,310,320,324,330,336,340,360,384,400,432,500,576,600,800]:
    print(K, "tail=%.5f eig=%.3e" % (tail[K], ae[K]))
for t in [0.02,0.0179,0.017,0.0165,0.016,0.015,0.0125,0.01,0.0075,0.005]:
    print("min K for tail<=%.4f:" % t, int(np.argmax(tail <= t)))
print("trace G", ae.sum(), "top10", ae[:10])
s = np.load(B + r"\data\official\sample_submission\dfthcsos\submission.npz", allow_pickle=False)
for k in s.files: print(k, s[k].shape, s[k].dtype)
