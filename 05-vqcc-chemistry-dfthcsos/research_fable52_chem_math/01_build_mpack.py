"""Build M_pack from the official FCIDUMP + fixed shift, cross-check, and tabulate Eckart-Young floors.

Outputs cache/M_pack.npy, cache/M_eigval.npy, cache/M_eigvec32.npy and results/01_mpack.json.
"""
import sys
import time

import numpy as np

import fx_common as fx

t0 = time.time()
m = fx.build_mpack()
out = {"norm_fro_Ha": float(np.linalg.norm(m)), "asymmetry": float(np.abs(m - m.T).max())}

# independent cross-check against a sibling's cached matrix (read-only), if present
sib = fx.ROOT / "sota_strike" / "chem_opus56_femoco_physics_basin" / "work" / "M.npy"
if sib.exists():
    ms = np.load(sib, mmap_mode="r")
    out["max_abs_diff_vs_sibling_cache"] = float(np.abs(m - ms).max())
    del ms

w, v = fx.eig_mpack(m)
w = w[::-1]                                   # descending
out["eig_top10"] = w[:10].tolist()
out["eig_bottom5"] = w[-5:].tolist()
out["num_positive"] = int((w > 0).sum())
out["num_negative"] = int((w < 0).sum())
# PSD Eckart-Young floor: best PSD rank-K approximation keeps the K largest positive eigenvalues
wp = np.where(w > 0, w, 0.0)
neg2 = float((w[w < 0] ** 2).sum())
tail = np.sqrt(np.maximum(np.cumsum((wp ** 2)[::-1])[::-1] + neg2, 0.0))   # tail[K] = error keeping K
floors = {}
for k in (200, 250, 270, 280, 290, 300, 307, 310, 320, 330, 340, 350, 360, 380, 400, 405, 416, 420, 432, 450, 500, 600, 800, 945, 1143):
    floors[str(k)] = float(1e3 * tail[k]) if k < len(tail) else 0.0
out["eckart_young_psd_floor_mHa"] = floors
for tgt in (35.3, 22.25, 20.0, 15.0, 12.0, 10.0, 5.0):
    out[f"min_rank_for_{tgt}_mHa"] = int(np.argmax(1e3 * tail <= tgt))
np.save(fx.CACHE / "ey_tail_mHa.npy", 1e3 * tail)
(fx.HERE / "results").mkdir(exist_ok=True)
fx.dump_json(fx.HERE / "results" / "01_mpack.json", out)
print(out)
print(f"done in {time.time() - t0:.1f}s")
