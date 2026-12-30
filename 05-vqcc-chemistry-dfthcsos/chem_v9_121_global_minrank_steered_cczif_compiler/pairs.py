# SPDX-License-Identifier: Apache-2.0
"""Replay every isolated nonzero-boundary test directly on both supplied words."""

from benchmark import *
from sweep import ordered
from trials import stream


def compare_projection():
    x, y = ends(1219, 0)
    y &= 63
    y ^= (y & 32) << 1
    e, meta = stream.leader(
        y, seed=184, cap=15, speed=0.8, override=ordered, locksize=16
    )
    fixture("projection121", x, y, e.ops, meta)


def run(force=False):
    for receipt in sorted(ROOT.glob("*/audit.json")):
        folder = receipt.parent
        pair = folder / "pair.npz"
        if not pair.exists():
            continue
        with np.load(pair) as w:
            x, y = w["prev"], w["nxt"]
        if not x.any():
            continue
        p = folder / "angle_k_0.kmb"
        rec = folder / "actual.json"
        if rec.exists() and not force:
            z = load(rec)
            if (z["sha256"], z["prev"], z["nxt"]) == (
                sha(p.read_bytes()),
                sha(x.tobytes()),
                sha(y.tobytes()),
            ):
                continue
        actual(p, x, y)
        print(folder.name, load(rec)["totals"], peak(), flush=True)


if __name__ == "__main__":
    if "projection" in sys.argv:
        compare_projection()
    run("force" in sys.argv)
