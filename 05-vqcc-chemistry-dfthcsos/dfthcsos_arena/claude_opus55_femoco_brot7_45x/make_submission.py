# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""Write a verifier-ready submission directory and self-check it (WSL, kickmix).

Usage:
  python make_submission.py SOLUTION.npz OUT_DIR --J 10 [--verify] [--receipt FILE]

SOLUTION.npz keys: words (76+R*B, 75) int, brot, w (R,B,C), W (R,C), tree_edges,
and optionally dc (same shape as words, bool) for don't-care carrying.
The submission.npz stores U (decoded two-body vectors), W := w, H2_I := W + sum_b w,
the official fixed-shift H1_I / Hsym_lower (ignored by the verifier), tree_edges.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE / "data" / "official" / "verifiers"))
sys.path.insert(0, str(HERE))

from dfthcsos.scoreinfra.circuits import (  # noqa: E402
    initial_seed,
    recover_words_from_circuits,
    submission_sha256,
)
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors  # noqa: E402
from dfthcsos.scoreinfra.reference import load_fixed_shifts  # noqa: E402

import angle_circuits as ac  # noqa: E402


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solution")
    ap.add_argument("out_dir")
    ap.add_argument("--J", type=int, required=True)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--receipt", type=str, default=None)
    args = ap.parse_args()
    t0 = time.time()
    sol = np.load(args.solution)
    words = np.asarray(sol["words"], dtype=np.int64)
    brot = int(sol["brot"])
    w = np.asarray(sol["w"], dtype=np.float64)
    W = np.asarray(sol["W"], dtype=np.float64)
    edges = np.asarray(sol["tree_edges"], dtype=np.int64)
    R, B, C = w.shape
    A = 76 + R * B
    assert words.shape == (A, 75), words.shape
    J = args.J
    if "dc" in sol.files:
        words = ac.carry_dont_cares(words, np.asarray(sol["dc"], dtype=bool), J)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("angle_k_*"):
        f.unlink()
    fixed = load_fixed_shifts()
    vec = reconstruct_u_vectors(words / (1 << (brot - 1)), edges)
    U = vec[76:].reshape(R, B, 76)
    np.savez(out / "submission.npz", U=U, W=w, H2_I=W + w.sum(axis=1), H1_I=fixed["H1_I"],
             Hsym_lower=fixed["Hsym_lower"], tree_edges=edges, angle_words=words)
    circs = ac.build_family(words, brot, J)
    stats = []
    for k, c in enumerate(circs):
        c.to_file(out / f"angle_k_{k}.kmb", format="kmb")
        stats.append((int(c.num_qubits), int(c.operation_statistics().num_toffoli_like)))
    print(f"wrote {len(circs)} circuits: qubits max {max(s[0] for s in stats)}, static Toffoli sum {sum(s[1] for s in stats)} "
          f"({time.time() - t0:.1f}s)", flush=True)
    # self-check with the official simulator path
    import kickmix as km  # noqa: F401
    loaded = [km.Circuit.from_file(out / f"angle_k_{k}.kmb", format="kmb") for k in range(len(circs))]
    digest = submission_sha256(loaded, out / "submission.npz", edges)
    rec, layout, toff = recover_words_from_circuits(loaded, num_vectors=A, num_angles=75,
                                                    seed=initial_seed(digest, ""))
    ok = bool(np.array_equal(rec, words))
    print(f"official recover_words: match={ok}, brot={layout.brot}, J={layout.batch_size}, toffoli={toff} "
          f"({time.time() - t0:.1f}s)", flush=True)
    assert ok, "recovered words differ"
    if args.verify:
        from dfthcsos.verify import verify
        res = verify(str(out))
        res["files_sha256"] = {p.name: sha256_file(p) for p in sorted(out.iterdir()) if p.is_file()}
        txt = json.dumps(res, indent=2)
        print(txt, flush=True)
        if args.receipt:
            Path(args.receipt).write_text(txt)
        print(f"VERIFIED score {res['score']:.6g} ({3355599588.3155375 / res['score']:.4f}x baseline) "
              f"in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
