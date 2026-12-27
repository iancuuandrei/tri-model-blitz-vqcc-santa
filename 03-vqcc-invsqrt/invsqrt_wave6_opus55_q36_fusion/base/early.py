# SPDX-License-Identifier: Apache-2.0
"""Optional regeneration of four prefix predicates and the two-output lift."""

from pathlib import Path
import json
import numpy as np
from prefix import states
from h1 import tables
from vendor.invsqrt_fk_minand_sb import solve_cegar

HERE = Path(__file__).resolve().parent


def make():
    v, words, signs = states()
    vals = {}
    for t, j, r in ((16, 0, 3), (16, -1, 4), (15, 0, 4), (15, -1, 4)):
        inputs = [(v >> i) & 1 for i in range(6, 6 - r, -1)] + [(words[t + j] >> 24) & 1]
        a = np.stack(inputs + [signs[t]], axis=1)
        patterns = np.unique(a, axis=0)
        p = {tuple(map(int, line[:-1])): (int(line[-1]),) for line in patterns}
        assert len(p) == len(patterns)
        name = str(t) + ("before" if j == 0 else "after")
        for k in range(1, 4):
            prog, _ = solve_cegar(p, r + 1, 1, k, "cadical195")
            if prog:
                vals[name] = prog
                break
        assert name in vals
    (HERE / "analysis/signs.json").write_text(json.dumps(vals, indent=2))
    t = tables()[1]
    p = {
        tuple((i >> k) & 1 for k in range(5)): tuple(((int(v) + 1) >> k) & 1 for k in range(2))
        for i, v in enumerate(t)
        if v != -99
    }
    prog, _ = solve_cegar(p, 5, 2, 5, "cadical195")
    assert prog is not None
    (HERE / "analysis/lift.json").write_text(json.dumps(prog))


if __name__ == "__main__":
    make()
