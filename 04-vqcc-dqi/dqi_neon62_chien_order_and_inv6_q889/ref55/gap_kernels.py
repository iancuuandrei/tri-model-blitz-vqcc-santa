# SPDX-License-Identifier: Apache-2.0
"""Source-level optimizations for the 889-qubit decoder."""
import os
def install(v,ce,inst,out):
    import charts, mode_scan
    assert ce.STAGE_B and ce.HOIST_NODES==tuple(range(3,17))
    if not hasattr(ce, 'ORDER'):
        charts.install(out)
    if os.getenv('MODE_SCAN','1')=='1':mode_scan.install(v.Adaptive)


