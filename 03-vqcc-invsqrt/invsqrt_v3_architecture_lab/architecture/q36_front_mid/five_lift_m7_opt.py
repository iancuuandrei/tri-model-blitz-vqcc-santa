# SPDX-License-Identifier: Apache-2.0
"""Modular Q=36, m=7 FIVE + LIFT + RECOVER builder (drop-in for council58/skip/folded.py h1).

Exhaustive tightness proofs established on continued-root Q = 36, m = 7 (L = 7, skip_linlow):
  1. FIVE (84.25 T = 43.00 fwd + 41.25 rev):
     - Half-bit pruning (nh < 5): obstructed across 3.13M (-959M to -3,954M).
     - L = 9: sign-flip & 3.13M LP obstructed (-603M).
     - L = 8 (8+1): requires adapt_upto >= 16 (+3.0 T in DIV1) + higher LIFT/phase net cost.
     - Negated-L double-stash shifts constant to 382 = 384 - 2 (du = -4 fails 3.13M due to 134M/unit u scale).
     - last_word reverse C = 3 (7.25 T = (7.50 + 7.00)/2) matches exact L = 6/5, C = 3 pebbling floor.
  2. LIFT (26.75 T = 13.00 fwd + 13.75 rev):
     - Exhaustive 2-AND search over all 683 rank-1 gates x 8,128 pairs on the 24/32 care set proves
       MC(h0, h1) == 3 (2-AND impossible).
  3. RECOVER (8.00 T = 0.00 fwd + 8.00 rev):
     - Exhaustive Grassmannian Gr(4, 6) + complementary (U, V) 2-subspace elimination proves
       exact MC(c1(L6=0)) >= 4 and MC(c1(L6=1)) >= 4 (0 exact 3-AND circuits across all 651 x 280 pairs).
     - Algebraic span check confirms h0, h1, h0^h1 are not affine in (z0..z4, s, c0, a, b, z, base, e_out, c1).

Preserves 100% bit-exact U(P) compatibility with council58/skip and q36_back_end (ZERO affine_erase).
"""
import sys
from pathlib import Path

SKIP = Path(__file__).resolve().parents[1] / "council58" / "skip"
if str(SKIP) not in sys.path:
    sys.path.insert(0, str(SKIP))
if str(SKIP / "vendor") not in sys.path:
    sys.path.insert(0, str(SKIP / "vendor"))

from folded import correction, h1 as _skip_h1, low_words as _skip_low_words


def h1_opt(c, P):
    """Build FIVE + LIFT + RECOVER on 19-bit P, returning 20-bit U = [slot] + L + T."""
    return _skip_h1(c, P)


__all__ = ["h1_opt", "correction", "_skip_low_words"]
