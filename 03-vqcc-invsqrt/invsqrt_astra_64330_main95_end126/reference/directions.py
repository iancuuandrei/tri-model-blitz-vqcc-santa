# SPDX-License-Identifier: Apache-2.0
"""Attribute removed products to the original assembler intervals."""
from build import make, simplify, sha, ROOT, K
from oracle import config
from collections import defaultdict, Counter
from pathlib import Path
import json

class Tagged(str):
    def __new__(cls,value,stage):
        x=super().__new__(cls,value);x.stage=stage;return x

def expanded(c,ops):
    return sum(0 if o[0] in ('BBEG','BEND','CBEG','CEND') else
               2 if o[0] in ('ANDE','CREDIT') else 4 if o[0]=='CANDE' else 1 for o in ops)

def compute(folder):
    folder=(ROOT/folder).resolve()
    data=json.loads((folder/'build.json').read_text())
    c,d=make(config('root'))
    assert d['estimate']==data['estimate']
    stages=c.tags;end=stages[-1][0]
    undo=c.rev(c.ops[:end])
    assert c.ops[-len(undo):]==undo
    fwd=c.ops[:-len(undo)]
    taglist=[]
    for (i,key,_),(j,_,_) in zip(stages,stages[1:]+[(len(fwd),'E',0)]):
        taglist.append((key,fwd[i:j]))
    rev=[(k,c.rev(ops)) for k,ops in reversed(taglist[:-1])]
    assert [o for k,ops in rev for o in ops]==undo
    plain=(folder/'parent.kmx').read_text().splitlines()
    assert plain==K.kmx_text(c,list(range(22))).splitlines()
    tags=['header']*23
    for k,ops in taglist:tags.extend([(k,'forward')]*expanded(c,ops))
    for k,ops in rev:tags.extend([(k,'reverse')]*expanded(c,ops))
    assert len(plain)==len(tags),(len(plain),len(tags))
    lines=[Tagged(s,k) for s,k in zip(plain,tags)]
    while True:
        z=simplify(lines)
        if len(z)==len(lines):break
        lines=z
    hits={int(k):v for k,v in data['affine_rewrites'].items()}
    saves=Counter()
    for i,(typ,ws,line) in hits.items():
        assert line==lines[i]
        saves[lines[i].stage]+=1
    tags=[]
    for i,line in enumerate(lines):
        n=1
        if i in hits:
            typ,ws,_=hits[i]
            n=len(ws)+(2+len(ws) if typ=='erase' else 0)+2*line.startswith('CSWAP')
        tags.extend([line.stage]*n)
    for i,j,n in data['quadratic']['rank_reductions']:
        assert len(set(tags[i:j]))==1
        saves[tags[i]]+=n
    result=[]
    for k,entry,peak,f,r in data['stages']:
        u=saves[(k,'forward')]
        v=saves[(k,'reverse')]
        result.append(dict(stage=k,peak=peak,raw_forward=f,raw_reverse=r,
                           forward=f-u,reverse=r-v,before=f+r,removed=u+v,expected=f+r-u-v))
    price=sum(d['expected'] for d in result)
    coeff=config('root')
    arbs=set();tcount=0
    for g in c.ops:
        if g[0]!='ZP':continue
        if g[2]%(1<<61):arbs.add(g[1])
        elif g[2]%(1<<62):tcount+=1
    assert len(arbs)==4
    doc=dict(kmb_sha256=sha(folder/'invsqrt.kmb'),stages=result,endpoint_before_reduction=data['endpoint'],
             expected_toffolis=price,arbitrary_phase_wires=sorted(arbs),
             rotation_equivalents=coeff['charge'],direct_t=tcount,
             expected_score=c.peak*(price+coeff['charge']+tcount/4))
    # Independently parse the emitted classical masks. In this grammar
    # every cancellation is a fresh, independent longer HMR decision.
    counts=Counter()
    controls={}
    for text in (folder/'invsqrt.kmx').read_text().splitlines():
        p=text.split()
        if p[0]=='HMR':
            assert len(p)==3 and p[-1] not in controls
            controls[p[-1]]=set()
        if p[0]=='BIT_STORE0':
            assert p[2]=='if' and p[3] in controls and not controls[p[3]]
            controls[p[1]].add(p[3])
        if p[0] in ('CCX','CCZ','CSWAP'):
            power=1+len(controls[p[-1]]) if 'if' in p else 0
            counts[power]+=1
    assert sum(counts[i]/2**i for i in counts)==price
    doc['products_by_inverse_power_of_two']=dict(counts)
    doc['static_products']=sum(counts.values())
    print([(a['stage'],a['forward'],a['reverse']) for a in result],price,counts,doc['expected_score'],flush=True)
    (folder/'stages.json').write_text(json.dumps(doc,indent=2)+'\n')
if __name__=='__main__':
    import sys
    compute(sys.argv[1] if len(sys.argv)>1 else 'output')
