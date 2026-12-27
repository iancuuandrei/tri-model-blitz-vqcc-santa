# SPDX-License-Identifier: Apache-2.0
"""Exhaustive SpinFreeData_V1 sweep. Every grid point calls the unmodified official class."""
import os

os.environ.setdefault("BASIN_THREADS", "1")
os.environ.setdefault("BASIN_MEM_GIB", "1.0")
import guard  # noqa: E402

import itertools  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1  # noqa: E402

N, CHI, CAP = 76, 10, 128
BROT = (5, 6, 7, 8)
RS = range(1, 25)
BS = range(31, 256)
CS = range(15, 81)
FIELDS = ("t_outer", "t_inner", "t_rot", "persistent", "temp_outer", "temp_inner")


def raw(R, B, C, brot):
    """The seven official numbers for one shape, or None when the model rejects it."""
    m = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=CHI, beta=brot)
    try:
        o, i = m.outer_state_prep_qubit_cost(), m.inner_state_prep_qubit_cost()
        return (
            int(m.outer_state_prep()), int(m.inner_state_prep()), int(m.givens_rotations()),
            int(o["persistent"]) + int(i["persistent"]), int(o["temporary"]), int(i["temporary"]),
        )
    except ValueError:
        return None


def heuristic(R, B, C, brot, J, ang_temp=None):
    """(Q_total, T_heur) exactly as verify.resource_costs combines them.

    ang_temp defaults to the largest loader workspace allowed by the 128-qubit cap.
    """
    r = raw(R, B, C, brot)
    if r is None:
        return None
    sel = math.ceil(math.log2(N + R * B))
    if ang_temp is None:
        ang_temp = max(0, CAP - sel - J * brot)
    return r[3] + J * brot + max(r[4], r[5], ang_temp), r[0] + r[1] + r[2]


def block(key):
    brot, R = key
    out = np.full((len(BS), len(CS), len(FIELDS)), -1, np.int32)
    for (i, B), (j, C) in itertools.product(enumerate(BS), enumerate(CS)):
        r = raw(R, B, C, brot)
        if r is not None:
            out[i, j] = r
    return key, out


# Q and T_heur printed by the official verifier (or by sibling reports quoting it).
KNOWN = {
    (9, 127, 45, 7, 5): (405, 6422), (9, 127, 45, 7, 6): (412, 6422),
    (9, 127, 46, 7, 5): (405, 6500), (9, 127, 47, 7, 5): (405, 6580), (9, 127, 48, 7, 5): (405, 6658),
    (11, 127, 39, 7, 5): (405, 6633), (13, 127, 33, 7, 5): (405, 6633), (13, 127, 33, 7, 6): (412, 6633),
    (12, 127, 34, 7, 5): (405, 6447), (12, 127, 36, 7, 5): (405, 6658), (12, 127, 37, 7, 5): (407, 6777),
    (12, 127, 38, 7, 6): (414, 6882), (14, 127, 28, 7, 5): (405, 6306), (14, 127, 31, 7, 6): (412, 6676),
    (15, 127, 28, 7, 5): (405, 6552), (9, 105, 45, 7, 6): (412, 5973), (9, 95, 45, 7, 6): (412, 5548),
    (9, 111, 45, 7, 6): (412, 5985), (9, 133, 48, 8, 5): (428, 7427), (7, 135, 58, 8, 6): (435, 7177),
    (9, 129, 46, 8, 6): (436, 7243), (9, 129, 48, 8, 6): (436, 7419), (65, 60, 60, 12, 8): (730, 13757),
}


def main():
    bad = 0
    for k, want in KNOWN.items():
        got = heuristic(*k)
        bad += got != want
        print("known", k, "want", want, "got", got, "OK" if got == want else "MISMATCH", flush=True)
    if bad:
        print(f"{bad} mismatches", flush=True)
    if "--check" in sys.argv:
        return
    t0 = time.time()
    keys = [(b, r) for b in BROT for r in RS]
    grid = np.empty((len(BROT), len(RS), len(BS), len(CS), len(FIELDS)), np.int32)
    with Pool(int(os.environ.get("BASIN_PROCS", "5"))) as pool:
        for n, ((b, r), out) in enumerate(pool.imap_unordered(block, keys), 1):
            grid[BROT.index(b), r - RS[0]] = out
            if n % 12 == 0:
                print(f"{n}/{len(keys)} blocks {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(guard.WORK / "sweep_raw.npz", grid=grid, brot=BROT, R=list(RS), B=list(BS), C=list(CS), fields=FIELDS)
    legal = grid[..., 0] >= 0
    print("points", legal.size, "legal", int(legal.sum()), "illegal by brot", [int((~legal[i]).sum()) for i in range(len(BROT))])


if __name__ == "__main__":
    main()
