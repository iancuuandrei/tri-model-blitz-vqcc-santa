# SPDX-License-Identifier: Apache-2.0
from audit import *
from benchmark import isolated
from rankrun import case, trial


def pick(glob):
    options = sorted((ROOT / "pool").glob(glob + ".json"))
    p = min(options, key=lambda p: sum(load(p)["stats"].values()))
    return p.with_suffix(".kmb"), load(p)


def joint():
    paths = prev1219()
    m = {}
    for k in (0, 1, 5, 7, 11):
        p, info = pick(f"joint1219_30_{k}_*")
        m[k] = info
        paths[k] = p
    family("hybrid1219", 1219, paths, m)


def tests():
    for a in (1016, 1021):
        for r in (24, 30):
            x, y, z = case(a, r)
            p, info = pick(f"joint{a}_{r}_1_*")
            isolated(f"joint{a}_{r}", p, x, y, info)


def dense():
    for a in [1501, 1473]:
        if a == 1473:
            trial(1473, 30, 1, 124, 16, 2, True)
        x, y, z = case(a, 30)
        p, info = pick(f"joint{a}_30_1_*")
        isolated(f"joint{a}_30", p, x, y, info)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        dict(joint=joint, tests=tests, dense=dense)[arg]()
