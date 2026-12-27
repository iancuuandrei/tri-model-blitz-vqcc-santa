# SPDX-License-Identifier: Apache-2.0
"""Audit: decompose lambda_eff of the current (9,127,45) brot-7 factorization."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ref as RF  # noqa: E402

sub = sys.argv[1] if len(sys.argv) > 1 else str(RF.PROJECT / "sota_strike/chem_neon_qromplan_sub243m/best/submission.npz")
w, Wid, edges, words = RF.load_submission(sub)
brot = 7
u_all = RF.decode(words / (1 << (brot - 1)), edges)
ref = RF.load()
m = RF.metrics(u_all, w, Wid, ref, detail=True)
lam = m["lam"]
print("shape", w.shape)
for k in ("error_1", "error_2", "Lambda", "Lambda_1", "Lambda_2", "E_gap", "neg_term", "W2_term", "lambda_eff"):
    print(f"{k:10s} {m[k]:.10f}")
print("const", float(ref["const"]))
print("h1' eigenvalues: #neg", int((lam < 0).sum()), "sum neg", float(lam[lam < 0].sum()), "sum pos", float(lam[lam > 0].sum()))
print("lam sorted (first 10)", np.round(np.sort(lam)[:10], 4))
print("lam sorted (last 10)", np.round(np.sort(lam)[-10:], 4))
wB, l1 = m["wB"], m["l1"]
print("W (identity offsets): min %.4f max %.4f |W|_2 %.4f" % (Wid.min(), Wid.max(), np.linalg.norm(Wid)))
print("w_B: min %.4f max %.4f" % (wB.min(), wB.max()))
print("||w_rc||_1: min %.4f max %.4f mean %.4f" % (l1.min(), l1.max(), l1.mean()))
trX = w.sum(axis=1)
print("Tr X_rc = sum_b w: min %.4f max %.4f" % (trX.min(), trX.max()))
# sparsity of w
aw = np.abs(w)
print("w: frac |w|<1e-6", float((aw < 1e-6).mean()), " frac |w|<1e-3", float((aw < 1e-3).mean()), " frac w<0", float((w < 0).mean()))
# nuclear norm of X vs l1 (how far from eigen-optimal)
X = m["X"]
nuc = np.array([[np.abs(np.linalg.eigvalsh(X[r, c])).sum() for c in range(w.shape[2])] for r in range(w.shape[0])])
print("sum ||X||_* %.4f vs sum ||w||_1 %.4f" % (nuc.sum(), l1.sum()))
lam2_nuc = 0.25 * np.sum((nuc + np.abs(wB)) ** 2)
print("Lambda_2 if ||w||_1 -> ||X||_* (eigen-optimal):  %.4f  (now %.4f)" % (lam2_nuc, m["Lambda_2"]))
per_r = 0.25 * np.sum((l1 + np.abs(wB)) ** 2, axis=1)
print("Lambda_2 per rho:", np.round(per_r, 3))
print("per-copy (l1+|wB|) range", float((l1 + np.abs(wB)).min()), float((l1 + np.abs(wB)).max()))
# The cross-check with the verifier's own metric code is code/official_check.py
# (it re-reads the packaged FCIDUMP through the official SHA-checked reader).
print("official cross-check: run code/official_check.py", sub)
