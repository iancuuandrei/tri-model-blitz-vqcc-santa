#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Emit the V155 generator's raw circuit (the f9_i1_stack 'q18 dq18c' emit step) natively, with optional per-stage
caps (the generator's own I39_CAPS knob) and cfg overrides. No compiled circuit is read.

  python gen_emit.py NAME [--caps H1=38,DIV1=38,...] [--cap 39] [--set key=json ...]

Writes analysis/genwork/NAME/{src/, out/invsqrt.kmx, cfg.json, emit.log}. Requires analysis/genhome (mk_genhome.py).
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

W = Path(__file__).resolve().parents[1]
H = W / 'analysis/genhome'
S18 = H / 'qcc/ws/invsqrt_fc/s18'
R59 = H / 'qcc/ws/invsqrt_fc/best/r59b0'
T = H / 'Quantum/tools'


def main():
    name = sys.argv[1]
    args = sys.argv[2:]
    caps = args[args.index('--caps') + 1] if '--caps' in args else ''
    cap = int(args[args.index('--cap') + 1]) if '--cap' in args else None
    sets = [args[i + 1] for i, a in enumerate(args) if a == '--set']
    D = W / 'analysis/genwork' / name
    if D.exists():
        shutil.rmtree(D)
    src = D / 'src'
    out = D / 'out'
    out.mkdir(parents=True)
    shutil.copytree(S18 / 'srcM', src, ignore=shutil.ignore_patterns('__pycache__'))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', S5LEND='1', R41_XT='MAIN', C1ADD='1', C1PRED='ctop',
               C1UNDO='1', C1MIX='1', C1CCZ='1', C1MIXBEST='1', FCGEN='7,3,0;9,3,1', R41_XC='DIV1', FXACCCAP='30',
               R55_NET=str(R59 / 'router.json'), I39_CAPS=caps, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', HOME=str(H))
    env.pop('R56_LEV', None)
    r = subprocess.run([sys.executable, '-I', str(T / 's5_inv_h1end_genpatch.py'), str(src)], env=env,
                       capture_output=True, text=True)
    print(r.stdout.strip()[-400:], r.stderr.strip()[-400:])
    P = json.load(open(H / 'prog/dq18c.staged.json'))
    P.setdefault('internal', 0)
    P['target_name'] = 'q18'
    json.dump(P, open(src / 'fcsup/sc8_q18.prog.json', 'w'), indent=1)
    c = json.load(open(S18 / 'cfg/cfg_M.json'))
    c['fc2_src'] = str(src).replace('\\', '/')
    c['h1c']['cubprog'] = str(src / 'cub_rot2e6e_acc.json').replace('\\', '/')
    c['r91_splitdebt'] = json.load(open(S18 / 'cfg/cfg_b312g.json'))['r91_splitdebt']
    if cap is not None:
        c['cap'] = cap
    for s in sets:
        k, v = s.split('=', 1)
        cur = c
        ks = k.split('.')
        for kk in ks[:-1]:
            cur = cur[kk]
        cur[ks[-1]] = json.loads(v)
    json.dump(c, open(D / 'cfg.json', 'w'), indent=1)
    shutil.copyfile(R59 / 'angles.json', D / 'angles.json')
    log = open(D / 'emit.log', 'w')
    r = subprocess.run([sys.executable, '-I', str(T / 'r64_inv_stack_xcrun.py'), 'emit', str(src), str(out),
                        str(D / 'angles.json'), str(D / 'cfg.json')], env=env, stdout=log, stderr=subprocess.STDOUT,
                       cwd=str(D))
    log.close()
    txt = (D / 'emit.log').read_text(errors='replace')
    print('\n'.join(l[:300] for l in txt.splitlines()[-25:]))
    print('returncode', r.returncode, 'kmx exists', (out / 'invsqrt.kmx').exists())


if __name__ == '__main__':
    main()
