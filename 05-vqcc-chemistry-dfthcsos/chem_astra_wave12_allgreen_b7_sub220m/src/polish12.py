# SPDX-License-Identifier: Apache-2.0
"""Constrained continuation and orthant finish with interior tolerances."""
from normalize import fit
from orthant import solve
from packing12 import packing
from pathlib import Path
import numpy as np,json,sys
def finish(src,dest,dense=False):
    fit(src,dest+'norm',.01994 if dense else .019923,dense)
    solve(dest+'norm',dest,3.25e-6,.019946 if dense else .01994)
    r=json.loads(Path(dest+'.json').read_text())
    assert max(r['error_1'],r['error_2'])<=.01995 and r['E_gap']>3.914900
def choose(src,dst):
    trials=[]
    for ks in [[2,4,6,8,10,12,14],[4,6,8,10,12,14],[6,8,10,12,14],[8,10,12,14],[10,12,14],[12,14]]:
        name=dst+'p'+str(len(ks))
        r=packing(src,name,ks,5,14)
        trials.append(dict(name=name,**r))
        Path(dst+'.trials.json').write_text(json.dumps(trials,indent=2))
        if max(r['error_1'],r['error_2'])<=.019915 and r['E_gap']>3.914900:
            finish(name,dst)
            print('selected',name,dst,flush=True)
            return
    finish(src,dst)
    print('selected',src,dst,flush=True)
if __name__=='__main__':
    method,src,dst=sys.argv[1:]
    if method=='match':choose(src,dst)
    else:finish(src,dst,method=='tight')
