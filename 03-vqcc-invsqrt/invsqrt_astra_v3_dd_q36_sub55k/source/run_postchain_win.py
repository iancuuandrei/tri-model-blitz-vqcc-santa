# SPDX-License-Identifier: Apache-2.0
# Local adaptation for this 36-wire generator. See NOTICE.
"""Adapted V3 circuit-generation utilities. See NOTICE for provenance."""
import sys
from compact_pass import optimize
if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--compact":raise SystemExit("use --compact in.kmx out.kmx")
    optimize(*sys.argv[2:])
