# SPDX-License-Identifier: Apache-2.0
"""Care sets from all 19-bit P, small CaDiCaL XOR-AND subcircuits."""
from pathlib import Path
import numpy as np, json
from decisions import synth
from affine import from_config,classify
from carry_synth import factorization
ROOT=Path(__file__).resolve().parent
def solve_part(x,y,cap):
    f=factorization(x,y)
    if f:
        return {'terms':f[1],'cost':f[0]}
    for size,internal in [(3,2),(4,2),(5,3),(6,3),(7,3)]:
        if internal>cap:continue
        p=synth(x,y,size,limit=25000,internal=internal)
        if p:return {'program':p,'cost':size}
    return None

def run():
    config=json.loads((ROOT/'analysis/solution.json').read_text())['config']
    ht=from_config(config)[1]
    hi=classify(ht,2,4,0)
    lo=classify(ht,1,6,1,False)
    result=[]
    for t,b,bit in [(hi,6,0),(hi,6,1),(lo,8,0)]:
        idx=np.flatnonzero(t!=-99)
        x=[idx>>j&1 for j in range(b)]
        y=t[idx]>>bit&1
        if b==6:
            item=solve_part(x,y,3)
            print('high',bit,item,flush=True)
            result.append(item)
        else:
            items=[]
            for j in range(4):
                sel=(idx>>6)==j
                item=solve_part([z[sel] for z in x[:6]],y[sel],3)
                print('low',j,item,flush=True)
                items.append(item)
            result.append(items)
    if not all(result[:2]) or not all(result[2]):
        raise RuntimeError('No carry network within the search budget')
    (ROOT/'analysis/products.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run()
