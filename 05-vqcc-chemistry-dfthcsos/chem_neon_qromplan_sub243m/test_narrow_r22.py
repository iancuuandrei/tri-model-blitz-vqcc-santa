import os, sys, time, numpy as np
from pathlib import Path

sub3200 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_fullxor_sub3200")
work = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m")
os.chdir(sub3200)
sys.path.insert(0, str(sub3200))
import reduced

d = np.load(work / "super_pareto_r383.npz")
w = d["angle_words"].astype(np.int64).copy()
dead = reduced.deadmask(w, d["tree_edges"])
out_d = work / "test_r383_narrow"
out_d.mkdir(exist_ok=True)
for k in [9, 13]:
    t0 = time.time()
    w_copy = w.copy()
    res = reduced.build_reduced(k, None, out_d, seed=616, w=w_copy, dead=dead)
    print(f"Narrow(V) on r=22 slot {k}: CCX={res['ccx']} in {time.time()-t0:.1f}s | groups={res['groups']}", flush=True)
