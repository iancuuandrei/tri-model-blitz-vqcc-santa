# SPDX-License-Identifier: Apache-2.0
"""Build a complete dfthcsos submission directory with the clean full-XOR loaders.

Usage (WSL, kickmix on PYTHONPATH):
    python -m nf.assemble FACTORIZATION.npz OUT_DIR --J 4 --t 4 [--brot B]

FACTORIZATION.npz must hold U, W, H2_I, H1_I, Hsym_lower, tree_edges and
angle_words (the (76 + R*B, 75) integer table) and optionally brot.
Every circuit is checked for the full XOR action on arbitrary target words
(``loader_check.check_full_xor``) before it is written.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .loader import LoaderPlan, batch_deltas, emit
from .loader_check import check_full_xor

KEYS = ("U", "W", "H2_I", "H1_I", "Hsym_lower", "tree_edges")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("factorization")
    ap.add_argument("out")
    ap.add_argument("--J", type=int, default=5)
    ap.add_argument("--t", type=int, default=4)
    ap.add_argument("--brot", type=int, default=None)
    ap.add_argument("--shots", type=int, default=4)
    args = ap.parse_args()
    with np.load(args.factorization, allow_pickle=False) as f:
        d = {k: np.array(f[k]) for k in f.files}
    brot = int(args.brot if args.brot is not None else d.get("brot", 7))
    words = np.asarray(d["angle_words"], dtype=np.int64)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    deltas = batch_deltas(words, args.J)
    report = []
    t0 = time.time()
    for k, delta in enumerate(deltas):
        plan = LoaderPlan(delta, brot, t=args.t)
        circ = emit(plan)
        tof, nq = check_full_xor(circ, delta, brot, shots=args.shots, seed=1000 + k)
        circ.to_file(str(out / f"angle_k_{k}.kmb"), format="kmb")
        report.append(dict(k=k, toffoli=tof, qubits=nq, products=len(plan.products), ops=len(circ)))
        print(f"angle_k_{k}: toffoli={tof} qubits={nq} ops={len(circ)} full-XOR ok ({time.time() - t0:.0f}s)",
              flush=True)
    np.savez(out / "submission.npz", **{k: d[k] for k in KEYS}, angle_words=words)
    summ = dict(J=args.J, t=args.t, brot=brot, circuits=len(deltas),
                toffoli_per_pass=int(sum(r["toffoli"] for r in report)),
                max_qubits=int(max(r["qubits"] for r in report)), per_circuit=report)
    (out.parent / (out.name + ".build.json")).write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "per_circuit"}))


if __name__ == "__main__":
    main()
