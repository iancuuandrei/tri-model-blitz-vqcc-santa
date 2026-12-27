# SPDX-License-Identifier: Apache-2.0
"""Check the two six-input cofactor witnesses and optionally run a fresh SAT search."""
from core import *
from residue_search import derive,BASES,solve_part
from decisions import synth
import json

def normalize(net):
    # Remove constants inside products and separate the two affine pivots.
    expr={i:{i} for i in range(7)}
    result=[]
    def expand(L):
        ans=set()
        for j in L:ans^=expr[j]
        return ans
    for i,op in enumerate(net['nodes']):
        a=expand(op['la']);b=expand(op['lb'])
        if op['ca']:a^={-1}
        if op['cb']:b^={-1}
        v={i+7}
        ca,cb=-1 in a,-1 in b
        a.discard(-1);b.discard(-1)
        if ca:v^=b
        if cb:v^=a
        if ca and cb:v^={-1}
        if not (a-b):a^=b;v^=b
        elif not (b-a):b^=a;v^=a
        result.append((sorted(a),sorted(b)))
        expr[i+7]=v
    return result

def main():
    (ROOT/'tmp').mkdir(exist_ok=True)
    truth=derive()
    net=json.loads((ROOT/'analysis/neon_basis.json').read_text())
    program=normalize(net)
    for branch,chosen in enumerate([[0,2],[4,5,6,8]]):
        indices={i:i for i in range(7)}
        base=[]
        for j in chosen:
            a,b=program[j]
            base.append(([indices[k] for k in a],[indices[k] for k in b]))
            indices[7+j]=6+len(base)
        assert base==BASES[branch]
    for x,y in enumerate(truth):
        if y==-1:continue
        row=[(x>>j)&1 for j in range(7)]
        def v(key,constant):
            return constant^(sum(row[j] for j in key)&1)
        for g in net['nodes']:
            row.append(v(g['la'],g['ca'])&v(g['lb'],g['cb']))
        assert v(net['out_lin'],net['out_const'])==y
    print('Witness checked on',int((truth>=0).sum()),'reachable addresses',flush=True)
    if '--search' in sys.argv:
        for branch,count in enumerate([4,6]):
            ids=np.flatnonzero((truth>=0)&((np.arange(128)>>5&1)==branch))
            columns=[ids>>j&1 for j in (0,1,2,3,4,6)]
            prog=synth(columns,truth[ids],count,limit=80000)
            if prog:
                (ROOT/'tmp'/f'sat_{branch}.json').write_text(json.dumps(prog,indent=2))
                print('new witness',branch,flush=True)
            else:print('no witness inside conflict budget',branch,flush=True)
if __name__=='__main__':main()
