# SPDX-License-Identifier: Apache-2.0
"""Search for earlier scale encodings and low lane masks."""
from survey import *
from vendor import imodel as M
from itertools import permutations
from prefix import compact
from rare import synth,cost,cols
from router import observable
from numeric import main
M.SPECIAL={}
def make_rows():
    x=np.arange(1,256,dtype=np.int64)
    k,n,q,dr=M.norm_root(x)
    s,r=M.div1(q,dr)
    D=M.div2_dividend(s,k*0)
    return k,q,D
def encoded(code):
    k,q,D=make_rows()
    D^=np.array(code)[k-7]
    P=M.quotient(M.div2(q,D)[0])[1]
    return k,q,D,P
def price(code,k,q,D,y,r):
    a=cols(D,18)+cols(q-128,7)
    b=cols(y,25)+cols(q-128,3)+cols(r,2)
    U,V=(k>=8)&(k!=9),(k>=8)&(k!=10)
    p1=[synth(a,f.astype(int)) for f in (U,V)]
    p2=synth(b,(k>=8).astype(int))
    p3=[synth([w[:63] for w in b],f[:63].astype(int)) for f in (U,V)]
    return [cost([p]) for p in p1+[p2]+p3]
def run():
    t=Chart('root')
    for code in permutations((1,2,3)):
        code=(0,)+code
        k,q,D,P=encoded(code)
        for H,S,o in [(4,13,-4),(4,14,-3),(5,14,-2)]:
            h=exact(H,o,S)
            t.raw=P.astype(np.int32)
            y,r=main(q,2*P+h[(P>>7)+2048])
            key=tuple(code[1:])
            try:price0=price(code,k,q,D,y,r)
            except Exception as e:print(code,H,S,o,e);continue
            R=evaluate(t,h,code=(0,0,0,0),mode=4)
            print(code,H,S,o,price0,brief(R),flush=True)
            if not R['rejected']:
                R.update(codes=code,early=True)
                name=''.join(map(str,key))
                (ROOT/'tmp'/f'early{S}_{H}_{o}_{name}.json').write_text(json.dumps(R,indent=2))
if __name__=='__main__':run()
