# SPDX-License-Identifier: Apache-2.0
"""Regenerate the two-body factors and words or rebuild from the certified NPZ."""

import argparse
import json
from pathlib import Path
from model import get_reference, load_sample


def search():
    from refine import angular_descent
    from outer import fit

    u, w, _, tree = load_sample()
    t, _, _ = get_reference()
    words, _ = angular_descent(t, u, w, tree, 10, 20)
    angles = "runs/replay10.npz"
    angular_descent(t, u, w, tree, 10, 75, angles, words, 832)
    del t
    log = fit(angles, [31], [0.00005], 12, out="runs/replay-factors.npz")
    if not log[0]["valid"]:
        raise RuntimeError(
            "Re-run rejected. Check numerical runtime versions before rebuilding circuits."
        )
    return Path("runs/replay-factors.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--search",
        action="store_true",
        help="Re-run the winning numerical path on the official sample.",
    )
    p.add_argument(
        "--compile",
        action="store_true",
        help="Emit the ANGLE files in runs/replay, requiring the official kickmix package.",
    )
    opts = p.parse_args()
    if not (opts.search or opts.compile):
        p.error("supply --search or --compile")
    source = search() if opts.search else Path("submission_astra_femoco/submission.npz")
    if opts.compile:
        from compile_family import build

        report = json.loads(Path("results_astra_real_femoco.json").read_text())
        plan = report["optimized"]
        build(source, "runs/replay", plan["bits"], plan["J"], report["angle_circuits"][0]["mode"])
