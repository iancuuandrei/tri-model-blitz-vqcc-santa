# SPDX-License-Identifier: Apache-2.0
"""GF(2) rank witnesses at fixed adder cuts. No netlist input."""
import json
import numpy as np
from build import make,ROOT,K
from collections import Counter

def rank(data):
    piv={}
    for col in data:
        while col:
            j=col.bit_length()-1
            if j in piv:col^=piv[j]
            else:piv[j]=col;break
    return len(piv)

def audit(out):
    coeff=json.loads((ROOT/'angles.json').read_text())
    c,data=make(coeff)
    N=8192
    sim=K.Sim(N,36,seed=601)
    xs=np.random.default_rng(42).integers(1,3133453,N)
    xs[:256]=np.arange(1,257)
    sim.set_word(range(22),xs)
    def columns():
        return [(1<<N)-1]+[int.from_bytes(b,'little') for b in np.packbits(sim.q,axis=1)]
    end=next(i for i,n,_ in c.tags if n=='END')
    inv=c.rev(c.ops[:end])
    invstart=len(c.ops)-len(inv)
    assert c.ops[invstart:]==inv
    windows={}
    for j,o in enumerate(c.ops[:end]):
        if o[0]=='BBEG':
            bid=o[1]
            k=next(a for a in range(j+1,end) if c.ops[a]==('BEND',bid))
            stage=next(name for ix,name,_ in reversed(c.tags) if ix<=j)
            nprod=c.toffolis_exp(c.ops[j:k])
            if nprod<1:continue
            windows[j]=(k,stage,'forward',bid)
            back=c.blocks[bid]
            loc=next((a for a in range(invstart,len(c.ops)) if c.ops[a] is back[0] and c.ops[a:a+len(back)]==back),None) if back else None
            if loc is not None:windows[loc]=(loc+len(back),stage,'back',bid)
    rows=[]
    pos=0
    for i,(k,name,direction,bid) in sorted(windows.items()):
        assert pos<=i
        sim.run(c.ops,pos,i)
        before=columns()
        sim.run(c.ops,i,k)
        delta=rank(before+columns())-rank(before)
        charge=c.toffolis_exp(c.ops[i:k])
        rows.append(dict(start=i,stop=k,stage=name,direction=direction,block=bid,added_rank=delta,expected=charge))
        assert delta<=charge
        pos=k
    sim.run(c.ops,pos)
    assert np.array_equal(sim.get_word(range(22)),xs) and not sim.q[22:].any() and not sim.sign.any()
    sub=[r for r in rows if r['stage']=='bm_slide' and r['direction']=='forward']
    print('full BM',len(sub),Counter(r['added_rank'] for r in sub))
    floors=sum(r['added_rank'] for r in rows)
    costs=sum(r['expected'] for r in rows)
    result=dict(sample=N,rows=rows,window_floor=floors,window_charges=costs,
                unchanged_outside=data['estimate']-costs,restricted_total_floor=data['estimate']-costs+floors)
    out.write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='rows'})
if __name__=='__main__':audit(ROOT.parent/'work'/'witness.json')

