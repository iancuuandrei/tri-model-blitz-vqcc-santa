# SPDX-License-Identifier: Apache-2.0
"""Terminal digit lower bounds, allowing both residue bits to be arbitrary garbage."""
from lift_phase import test
from bus import express
from cube_base import make as cube_table
from words import *
def t5(q,u,lim=5):
    d=2*q+1
    v=1<<27;v=v+u;h=v//(2*d);v-=(2*h+1)*d
    y=2*h+(v>=0)
    for i in range(1,lim+1):
        s=(v<0).astype(I)
        if i==2:ref=s
        a=(d>>(i-1))&1;b=(d>>max(0,i-2))&1
        c=s if i==1 else 1-s if i==2 else np.where(s==ref,b,a) if i<=4 else a
        v=M._wrap(v-(1-2*s)*((d>>i)+c),10-i)
        y=y*2+(v>=0)
    return y,v
def survey():
    h=cube_table(6)
    sel=json.loads((BASE/'receipts/cube3_basis.json').read_text())['model']['taps']
    rows={};ans={}
    for i in (4,5,6):
        w=10-i
        care=np.zeros(128<<w,dtype=np.int32)
        out=np.zeros_like(care)
        for x in chunks(65536):
            a=h[x-1];q=a['q'].astype(I);u=a['U'].astype(I)^express(a,sel)
            y,v=t5(q,u,i)
            digit,r=main(q,u)
            key=((q&127)<<w)|(v&((1<<w)-1))
            idx=digit&((1<<(7-i))-1)
            assert np.all(y==digit>>(7-i))
            out[key]=idx
            assert np.all(out[key]==idx)
            care[key]=1
        selx=np.flatnonzero(care);n=w+7
        coded=out[selx]
        q=128+(selx>>w);v=M._wrap(selx&((1<<w)-1),w)
        start=7-i
        orig=[(selx>>j)&1 for j in range(n)]
        dest=[(coded>>j)&1 for j in range(start)]
        corebits=orig[:w]+orig[w+i-1:]
        joint=sum(v<<u for u,v in enumerate(corebits))
        _,at,rev=np.unique(joint,return_index=True,return_inverse=True)
        for t in dest:assert np.all(t[at][rev]==t)
        tab=test([b[at] for b in corebits],[b[at] for b in dest],len(corebits))
        assert len(tab)==len(dest)
        print(i,'cells',len(selx),'bits',len(corebits),'degrees',[(j,p[0]) for j,p in tab.items()],flush=True)
        ans[i]=dict(care=len(selx),bits=len(corebits),polynomials=tab,exhaustive=N,local_bits=list(range(w))+list(range(w+i-1,n)))
    write('tail_degree',dict(steps=ans))
if __name__=='__main__':survey()
