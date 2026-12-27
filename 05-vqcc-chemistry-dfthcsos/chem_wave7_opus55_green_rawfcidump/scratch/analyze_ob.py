# Analysis only: how the external public one-body rows relate to the exact eigenvectors of its h1'.
import os, sys
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np
from common import load_reference
from core import metrics_exact, decode_np, words_to_theta, encode, theta_to_words
ref = load_reference("work/reference.npz")
p = np.load("../chem_astra_8_127_50/public.npz")
edges = p["tree_edges"]; words = p["angle_words"]
w = p["W"].astype(float); Wid = p["H2_I"] - w.sum(1)
m = metrics_exact(decode_np(words_to_theta(words), edges), w, Wid, ref, detail=True)
lam, vecs = m["lam"], m["vecs"]
V = decode_np(words_to_theta(words[:76]), edges)
ov = np.abs(V @ vecs)
qi, ii = m["qi"], m["assign"]
diagov = ov[qi, ii]
print("matched overlap: min %.4f median %.4f mean %.4f" % (diagov.min(), np.median(diagov), diagov.mean()))
print("1-overlap^2 sum (total off-eig mass):", (1-diagov**2).sum())
# eigenvalue gaps
gaps = np.diff(np.sort(lam)); print("min gap %.2e, #gaps<1e-3: %d, <1e-2: %d" % (gaps.min(), (gaps<1e-3).sum(), (gaps<1e-2).sum()))
nw = theta_to_words(encode(vecs.T, edges))
# compare with public words row by row (matched order); account for sign gauge by comparing decoded projectors
Vn = decode_np(words_to_theta(nw), edges)
same = 0
for a, b in zip(qi, ii):
    same += int(np.abs(V[a] @ Vn[b]) > 0.9999)
print("public rows equal to nearest-rounded eigvec (|overlap|>0.9999):", same, "of 76")
# error contributions
H = (V.T * lam[np.argsort(ii)][np.argsort(np.argsort(qi))] ) if False else None
# rotation angle between v_j and e_pi(j)
print("angle (deg) percentiles", np.percentile(np.degrees(np.arccos(np.clip(diagov,0,1))), [5,50,95,100]))
# participation of public rows vs eigvecs
print("PR public rows", (1/(V**4).sum(1)).mean(), "PR eigvecs", (1/(vecs.T**4).sum(1)).mean())
