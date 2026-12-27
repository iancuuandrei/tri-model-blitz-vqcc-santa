# SPDX-License-Identifier: Apache-2.0
"""Emit self-contained matching factorization and ANGLE family."""

import argparse
import json
from pathlib import Path
import numpy as np
from qroam import batch_rows, compile_batch


def build(source, folder, bits, j, mode="auto"):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    words = np.load(source)["angle_words"]
    assert words.shape[1] == 75
    if len(list(folder.glob("angle_k_*.kmb"))) > (75 + j - 1) // j:
        raise ValueError("Please use a fresh directory for this batch count.")
    (folder / "submission.npz").write_bytes(Path(source).read_bytes())
    stats = []
    for k, rows in enumerate(batch_rows(words, bits, j)):
        circ, row = compile_batch(rows, bits, j, mode)
        assert not any(line.startswith("Z_POW") for line in str(circ).splitlines())
        circ.to_file(folder / f"angle_k_{k}.kmb", format="kmb")
        row["k"] = k
        stats.append(row)
        print(row, flush=True)
    print("ANGLE Toffolis", 2 * sum(item["toffoli"] for item in stats), flush=True)
    Path("runs", folder.name + "-circuits.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="runs/best.npz")
    p.add_argument("--out", default="runs/rebuilt11")
    p.add_argument("--bits", type=int, default=11)
    p.add_argument("--batch", type=int, default=5)
    p.add_argument(
        "--mode",
        choices=("auto", "differential", "unary", "clean_2swap", "quadratic", "four_lane"),
        default="auto",
    )
    opts = p.parse_args()
    build(opts.source, opts.out, opts.bits, opts.batch, opts.mode)
