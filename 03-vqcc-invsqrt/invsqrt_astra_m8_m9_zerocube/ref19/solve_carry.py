# SPDX-License-Identifier: Apache-2.0
"""Search four Shannon cofactors for a lower carry. Data are integer arithmetic."""
from decisions import synth
from prefix import anf
from carry_synth import factorization
from hsearch import spec
from program import CP
from core import *
import json,itertools
def truth():
    a=np.arange(-262144,262144)
    seen=np.full(128,-99)
    for bias in [-5,-4]:
        u=2*a+spec(8,13,4,bias,0)[(a>>7)+2048]
        C=(u>>8)-(a>>7)
        addr=(((u^(u>>24))>>14)<<2)|((u>>7&1)<<1)|(C&1)
        ix=(u>=-524288)&(u<524288)
        seen[addr[ix]]=(C[ix]>>1)&1
    idx=np.flatnonzero(seen>=0)
    return [idx>>j&1 for j in range(7)],seen[idx]
def search():
    x,y=truth()
    best=999
    for bits in [(4,6)]+list(itertools.combinations(range(7),2)):
        others=[j for j in range(7) if j not in bits]
        vals=x[bits[0]]+2*x[bits[1]]
        pieces=[];price=0
        for v in range(4):
            sel=vals==v
            dy=y[sel]; dx=[x[j][sel] for j in others]
            f=factorization(dx,dy)
            if f:
                k,terms=f
                item=dict(terms=terms,cost=k)
            else:
                p=None
                for k,internal in [(2,1),(3,1),(3,2),(4,2),(5,3)]:
                    p=synth(dx,dy,k,limit=25000,internal=internal)
                    if p:break
                if not p:break
                item=dict(program=p,cost=k)
            # One AND for the minterm, one CCX to deposit the product.
            # Internal gates can be reversed by measurement during the local replay.
            if 'program' in item:
                from program import via
                c=Tape(36);c.tag('TEST');c.alloc(11)
                via(c,list(range(5)),9,p)
                price+=c.toffolis_exp()+c.toffolis_exp(c.mirror(c.ops))
            else:price+=k
            price+=2
            pieces.append(item)
        if len(pieces)==4 and price<best:
            best=price;out=dict(bits=bits,other=others,branches=pieces)
            (ROOT/'tmp/carryv2.json').write_text(json.dumps(out,indent=2)+'\n')
            print(best,bits,flush=True)
if __name__=='__main__':search()
