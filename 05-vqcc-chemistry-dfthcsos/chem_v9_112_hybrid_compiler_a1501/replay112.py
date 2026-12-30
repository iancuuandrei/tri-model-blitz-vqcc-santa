# SPDX-License-Identifier: Apache-2.0
"""Optional standalone whole-family cross-check with unmodified circuits.py."""

from guard import ROOT, peak, peak_commit
import sys, json, hashlib, time

sys.path[:0] = [
    str(ROOT.parents[1] / "data/official/verifiers"),
    str(ROOT.parents[2] / "00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/_km"),
]
import numpy as np
from dfthcsos.scoreinfra import circuits as c


def check(name):
    start = time.monotonic()
    folder = ROOT / "families" / name
    s = json.loads((folder / "summary.json").read_text())
    circs = c.load_circuits(folder)
    src = folder / "submission.npz"
    with np.load(src, allow_pickle=False) as inp:
        edges = inp["tree_edges"]
        a = inp["angle_words"]
    assert np.array_equal(edges, np.load(folder / "tree_edges.npy"))
    digest = c.submission_sha256(circs, src, edges)
    assert digest == s["submission_sha256"]
    seed = c.initial_seed(digest, "112-whole-family")
    print(name, "loaded", peak(), peak_commit(), flush=True)
    words, layout, both = c.recover_words_from_circuits(
        circs, num_vectors=len(a), num_angles=75, shots_per_address=12, seed=seed
    )
    assert (
        np.array_equal(words, a)
        and both == s["ccx_pass"] * 2
        and layout.brot == 7
        and layout.batch_size == 5
    )
    info = dict(
        tool="dfthcsos.scoreinfra.circuits.recover_words_from_circuits",
        shots_per_address=12,
        shots_per_dir=len(a) * 12,
        word_errors=0,
        phase_errors=0,
        selection_errors=0,
        workspace_errors=0,
        submission_sha256=digest,
        word_sha256=hashlib.sha256(a.tobytes()).hexdigest(),
        salt="112-whole-family",
        toffoli_both=both,
        peak_rss=peak(),
        peak_commit=peak_commit(),
        elapsed=time.monotonic() - start,
    )
    print(name, info, flush=True)
    (folder / "replay.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    check(sys.argv[1])
