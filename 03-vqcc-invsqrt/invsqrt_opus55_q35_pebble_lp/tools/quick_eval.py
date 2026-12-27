#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Quick exact evaluation of an emitted kmx: contract (outcome seed 1), mean Toffolis, exact live-width peak
(value liveness over outcome models zero and 1) and the number of ops at the peak.
  python quick_eval.py CIRCUIT.kmx [CIRCUIT.kmx ...]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get('QHDL_SCRIPTS', '/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'))
import qhdl_bitsim as B  # noqa: E402
import liveness as LV  # noqa: E402

for path in sys.argv[1:]:
    ops, header, xq, nq = B.load(path)
    sim = B.BitSim(ops, num_qubits=nq, x_qubits=xq, outcome=1, count_toffoli=True).run()
    r = B.contract(sim)
    ok = r['x_restored'] and r['scratch_clean'] and r['phase_ok'] and r['dirty'] == 0
    nz, touched, busy = LV.profile(ops, xq, nq, ['zero', 1])
    width = busy.sum(1)
    pk = int(width.max())
    print(f'{os.path.basename(os.path.dirname(os.path.dirname(path)))}: ok={ok} toffoli={r["mean_toffoli"]:.3f} '
          f'margin={r["min_margin"]:,} wires={nq} live_peak={pk} ops_at_peak={int((width == pk).sum())} '
          f'ops_at_peak-1={int((width == pk - 1).sum())}', flush=True)
