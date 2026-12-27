# SPDX-License-Identifier: Apache-2.0
"""Rebuild one bit of the deleted low carry from four partial functions."""
from core import ROOT
from logic import plain
from program import via
import json


def rebuild_c1(c,x,y):
    p=json.loads((ROOT/'analysis/carry_cofactor.json').read_text())
    i,j=[x[k] for k in p['bits']]
    inputs=[x[k] for k in p['other']]
    for k,item in enumerate(p['branches']):
        if not k&1:c.x(i)
        if not k&2:c.x(j)
        a=c.and_compute(i,j)
        z=c.alloc()[0]
        start=len(c.ops)
        if 'terms' in item:
            plain(c,z,inputs,item['terms'])
        else:
            via(c,inputs,z,item['program'])
            undo=c.mirror(c.ops[start:])
        c.ccx(a,z,y)
        if 'terms' in item:
            m=c.hmr(z)
            plain(c,None,inputs,item['terms'],phase=m)
        else:
            c.ops.extend(undo)
        c.free_([z])
        c.and_erase(i,j,a)
        if not k&2:c.x(j)
        if not k&1:c.x(i)
