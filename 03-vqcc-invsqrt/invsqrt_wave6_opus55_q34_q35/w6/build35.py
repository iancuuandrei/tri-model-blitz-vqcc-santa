# SPDX-License-Identifier: Apache-2.0
"""Wave-6 Q35 build: astra's clean-room front and 35-wire HO, the w6 main division (24-wire head, Cuccaro row 13,
top digit dropped so the body keeps two carry wires), astra's 35-wire endpoint.

    python -B w6/build35.py [--folder out35] [--drop20] [--skip-sample]
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, '..', 'base_astra')
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)

from core import Tape, K, ROOT  # noqa: E402
from front import front_start, div1, div2  # noqa: E402
from scale import saturate  # noqa: E402
import narrow35 as N35  # noqa: E402
import build as B  # noqa: E402
import bm35  # noqa: E402

COEFF = os.path.join(BASE, 'analysis', 'oriented135.json')


def make_w6(coeff, drop20=False, end='q35'):
    c = Tape(35)
    F, d, v = front_start(c)
    D = div1(c, d, v)
    P = div2(c, D, v)
    F = saturate(c, F, P, v)
    U = N35.narrow_h(c, P, v)
    reg = bm35.main_w6(c, U, v, drop20)
    undo = c.rev(c.ops)
    c.tag("END")
    bm35.restore_digits(c, reg, v, drop20)
    W, revert = N35.high35(c, reg, v)
    flags, close = N35.scale35(c, F, W, v, reg[:2])
    N35.rotate35(c, flags, W, coeff, reg[:2])
    close()
    revert()
    bm35.release_digits(c, reg, drop20)
    stages = c.summary()
    c.ops.extend(undo)
    return c, dict(stages=stages, endpoint={}, estimate=c.toffolis_exp(), rows=c.rows)


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def build(folder, test=True, drop20=False):
    out = os.path.abspath(os.path.join(HERE, '..', folder))
    os.makedirs(out, exist_ok=True)
    coef = json.load(open(COEFF))
    c, data = make_w6(coef, drop20)
    for s in data['stages']:
        print(s, flush=True)
    print('estimate', data['estimate'], 'peak', c.peak, flush=True)
    if test:
        B.make = lambda coeff: make_w6(coeff, drop20)
        B.sample(c, coef)
    kmx = K.kmx_text(c, list(range(22)))
    raw = os.path.join(out, 'parent.kmx')
    open(raw, 'w', encoding='ascii', newline='\n').write(kmx)
    lines = kmx.splitlines()
    while True:
        a = B.simplify(lines)
        if len(a) == len(lines):
            break
        lines = a
    p = os.path.join(out, 'invsqrt.kmx')
    open(p, 'w', encoding='ascii', newline='\n').write('\n'.join(lines) + '\n')
    data.update(peak=c.peak, kmx_sha256=sha(p), raw_sha256=sha(raw), operations=len(lines) - 23, drop20=drop20)
    json.dump(data, open(os.path.join(out, 'build.json'), 'w'), indent=1, default=str)
    print('built', p, sha(p), len(lines) - 23, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--folder', default='out35')
    ap.add_argument('--drop20', action='store_true')
    ap.add_argument('--skip-sample', action='store_true')
    a = ap.parse_args()
    build(a.folder, not a.skip_sample, a.drop20)
