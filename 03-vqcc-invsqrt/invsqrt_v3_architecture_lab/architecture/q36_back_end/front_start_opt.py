# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC Q36 m=7 backend architecture.
"""Drop-in Q36 (m = 7) NORM + ROOT + CENTRE front-start module.

Imports read-only primitives from architecture/council58/skip/vendor without
modifying any upstream files.

Audited Q36 m = 7 cost breakdown (182.75 T total; 0 affine CCX/CANDC invariants):
  - NORM   : 52.00 fwd + 42.75 rev = 94.75 T
      * Forward : 16 T thermometer + 15 T (NET10) + 17 T (NET11) + 4 T (SMALL_N) = 52.00 T.
                  Exact SAT lower bounds S(7,6)<=8 UNSAT (0.74s) and S(8,7)<=10 UNSAT (3.69s)
                  confirm S(L, L-1) = 2L - 5, which NET10=15 and NET11=17 achieve.
      * Reverse : U7 (3.00 + 2.75 = 5.75 T with 4 postponed switches) beats unpostponed U5
                  (6.00 T; unique valid m2 matching across all 120 matchings) and all U6 (>= 6.50 T).
  - ROOT   : 35.00 fwd + 35.00 rev = 70.00 T (j=6..0: 2+3+4+5+6+7+8 = 35 T each way).
  - CENTRE :  9.00 fwd +  9.00 rev = 18.00 T (direct top-bit CCX avoids a 9th ancilla).
"""

import sys
from pathlib import Path

SKIP_ROOT = Path(__file__).resolve().parent.parent / "council58" / "skip"
for _p in (str(SKIP_ROOT), str(SKIP_ROOT / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import norm_root as _norm_root  # noqa: E402
import root as _root  # noqa: E402


def st_norm(c, X):
    """Normalize 22-bit X in place and return 5-bit scale register F (Q = 36, U7 reverse)."""
    return _norm_root.st_norm(c, X)


def st_root(c, X, m=7):
    """Non-restoring m-bit binary square root on X[2*(10-m)..21]."""
    return _root.st_root(c, X, m)


def st_centre(c, X, m=7):
    """Center remainder into 15-bit signed delta on X[0..14] and true-form v on X[15..21]."""
    return _root.st_centre(c, X, m)


def front_start(c, m=7):
    """Run NORM + ROOT + CENTRE on Q = 36 wires 0..21; return (F, delta, v)."""
    X = list(range(22))
    c.tag("NORM")
    F = st_norm(c, X)
    c.tag("ROOT")
    st_root(c, X, m)
    c.tag("CENTRE")
    st_centre(c, X, m)
    return F, X[: 22 - m], X[22 - m :]
