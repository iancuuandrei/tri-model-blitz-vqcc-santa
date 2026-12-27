#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact all-x invsqrt contract check of a kickmix text circuit (local prescreen; the official verifier is the
authority): for each outcome model (zero, and random seeds), every legal x: x restored, scratch clean, phase within
tol, plus mean Toffoli-like count, min margin, rotation charge and projected score Q * C.

  python check.py CIRCUIT.kmx [models=zero,1,2] [--q Q]
"""
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.environ.get('QHDL_SCRIPTS', '/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'))
import qhdl_bitsim as B  # noqa: E402

TWO64 = 1 << 64


def classify(ops):
    nrot, nt = 0, 0
    for o in ops:
        if o.code == B.C_ZPOW:
            a = o.angle % TWO64
            if a % (1 << 63) == 0 or a % (1 << 62) == 0:
                continue
            if a % (1 << 61) == 0:
                nt += 1
            else:
                nrot += 1
    return nrot, nt


def main():
    path = sys.argv[1]
    models = (sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else 'zero,1,2').split(',')
    ops, header, xq, nq = B.load(path)
    q_decl = nq
    if '--q' in sys.argv:
        q_decl = int(sys.argv[sys.argv.index('--q') + 1])
    nrot, nt_static = classify(ops)
    tofs = []
    allok = True
    margin = None
    for m in models:
        t0 = time.time()
        model = m if m == 'zero' else int(m)
        sim = B.BitSim(ops, num_qubits=nq, x_qubits=xq, outcome=model, count_toffoli=True).run()
        r = B.contract(sim)
        ok = r['x_restored'] and r['scratch_clean'] and r['phase_ok'] and r['dirty'] == 0
        allok &= ok
        margin = r['min_margin'] if margin is None else min(margin, r['min_margin'])
        if m != 'zero':
            tofs.append(r['mean_toffoli'])
        print(f'model {m}: ok={ok} x_restored={r["x_restored"]} scratch_clean={r["scratch_clean"]} dirty={r["dirty"]} '
              f'phase_ok={r["phase_ok"]} worst_ratio={r["worst_ratio"]:.6f} worst_x={r["worst_x"]} '
              f'min_margin={r["min_margin"]:,} mean_toffoli={r["mean_toffoli"]:.4f} ({time.time() - t0:.1f} s)', flush=True)
    tof = float(np.mean(tofs)) if tofs else float('nan')
    if margin and margin > 0 and nrot:
        eps = math.pi * margin / TWO64 / nrot
        rc = nrot * (0.56 * math.log2(1 / eps) + 5.3)
    else:
        eps, rc = float('nan'), float('nan')
    C = tof + (rc + nt_static) / 4      # T count approximated by the static count of T-angle Z_POWs
    print(f'SUMMARY ok={allok} Q={q_decl} toffoli={tof:.4f} n_rot={nrot} T_static={nt_static} eps={eps:.4e} '
          f'rot_T={rc:.3f} C~{C:.3f} score~{q_decl * C:.2f}')


if __name__ == '__main__':
    main()
