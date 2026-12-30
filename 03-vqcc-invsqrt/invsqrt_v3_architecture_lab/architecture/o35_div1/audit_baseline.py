# SPDX-License-Identifier: Apache-2.0
"""Audit the exact row-by-row costs, free wire counts, and algebraic invariants
of baseline council58/short_div1.py (retire=False and retire=True).
Read-only against council58."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COUNCIL = ROOT / "council58"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(COUNCIL / "engine" / "vendor"))

import core
import short_div1

def audit(retire):
    c, w, left = short_div1.build(retire=retire)
    rev = c.rev(c.ops)
    print(f"=== short_div1.build(retire={retire}) ===")
    print(f"Summary: {c.summary()} | peak={c.peak} | free={len(c.free)} {c.free} | left={left}")
    print(f"Total fwd={c.toffolis_exp(c.ops):.4f}, rev={c.toffolis_exp(rev):.4f}, sum={c.toffolis_exp(c.ops)+c.toffolis_exp(rev):.4f}")
    print(f"Rows ({len(c.rows)}):")
    tf = tr = 0.0
    for idx, row in enumerate(c.rows, 1):
        tag, tgt, src, cin, free_f, C_r, cf, cr = row
        n = len(tgt)
        F = core.NW.free_prefix(src, n, cin)
        L = max(0, n - 2 - F)
        tf += cf; tr += cr
        print(f"  j={idx:2d}: n={n:2d} F={F} L={L:2d} C_fwd={free_f} C_rev={C_r} cin={str(cin):>4s} | fwd={cf:5.2f} rev={cr:6.2f} ovh={cr-cf:+6.2f}")
    print(f"  SUM rows: fwd={tf:.2f}, rev={tr:.2f}, tot={tf+tr:.2f}")
    print(f"  Non-row ops (e.g. j=6,7 cin ANDs & retire): fwd_extra={c.toffolis_exp(c.ops)-tf:.2f}, rev_extra={c.toffolis_exp(rev)-tr:.2f}")

    # Break down blocks in c.ops
    print("\n  Blocks breakdown:")
    for bid, bops in sorted(c.blocks.items()):
        # find fwd span
        i0 = next(i for i, o in enumerate(c.ops) if o == ("BBEG", bid))
        i1 = next(i for i, o in enumerate(c.ops) if o == ("BEND", bid))
        fops = c.ops[i0:i1+1]
        print(f"    block {bid:2d}: fwd={c.toffolis_exp(fops):5.2f} rev={c.toffolis_exp(bops):6.2f} (n_f={len(fops):3d}, n_r={len(bops):4d})")

if __name__ == "__main__":
    audit(False)
    print()
    audit(True)
