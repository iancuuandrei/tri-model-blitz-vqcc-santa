# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""Stage 1b: Givens tree design + progressive quantization with exact local search (PGLS)."""
import os, sys, time, json
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
torch.set_num_threads(2)
from common import load_reference
from core import Core, encode
from tree import anneal_tree
from pgls import PGLS


def main(work, basin, tag, tree_iters=3000, seed=7):
    log = lambda s: print(s, flush=True)
    ref = load_reference(os.path.join(work, "reference.npz"))
    d = np.load(basin)
    V = d["V"].astype(np.float64); w = d["W"].astype(np.float64)
    V /= np.linalg.norm(V, axis=2, keepdims=True)
    R, B, C = w.shape
    tree_path = os.path.join(work, f"{tag}_tree.npy")
    if os.path.exists(tree_path):
        edges = np.load(tree_path)
    else:
        edges, cost = anneal_tree(V.reshape(-1, 76), (w ** 2).sum(2).reshape(-1), iters=tree_iters, seed=seed, log=log)
        np.save(tree_path, edges)
    core = Core(ref, edges, R=R, B=B, C=C)
    th0 = encode(V.reshape(-1, 76), edges).reshape(R, B, 75)
    pg = PGLS(core, th0, w, log=log)
    pg.exact_round = bool(os.environ.get("EXACT_ROUND"))
    pg.sensitive_first = bool(os.environ.get("SENS_FIRST"))
    log(f"[qat] start continuous e2 {1e3*pg.e2:.4f} mHa shape {w.shape}")
    ck = os.path.join(work, f"{tag}_pgls.npz")

    def save(p):
        np.savez(ck + ".tmp.npz", theta=p.th.cpu().numpy(), qmask=p.qmask.cpu().numpy(), w=p.w.cpu().numpy(),
                 words=p.words().cpu().numpy(), edges=edges, e2=p.e2)
        os.replace(ck + ".tmp.npz", ck)

    fr = json.loads(os.environ["FRACS"]) if "FRACS" in os.environ else (0.3, 0.5, 0.65, 0.75, 0.83, 0.9, 0.95, 0.98, 1.0)
    pg.run(fracs=fr, inner=int(os.environ.get("INNER", 4)), final_iters=int(os.environ.get("FINAL", 60)), save=save)
    log(f"[qat] done e2 {1e3*pg.e2:.4f} mHa")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
