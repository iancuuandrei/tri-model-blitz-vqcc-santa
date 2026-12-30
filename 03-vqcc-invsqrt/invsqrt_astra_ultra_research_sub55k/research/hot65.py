# SPDX-License-Identifier: Apache-2.0
"""New R32 synthesis attempt. Control high-digit sign bases on the actual
terminal-state support at the transition into residue zero."""
from words import *
from cube_base import make as cube_table
from bus import express
from prefix import solve
from time_span import pack
import itertools
from collections import Counter
def sample():
    t=cube_table(6)
    sel=json.loads((BASE/'receipts/cube3_basis.json').read_text())['model']['taps']
    points=set()
    for x in chunks(65536):
        z=t[x-1]
        q=z['q'].astype(I);k=z['k'].astype(I)
        u=z['U'].astype(I)^express(z,sel)
        y,r=main(q,u)
        points.update(map(int,np.unique(k|((y>>20&31)<<4))))
    return np.array(sorted(points),I)
def state(p,version=0):
    k=p&15;a=k&1;b=(k>>1)&1
    l=((k+3)>>2)&1;h=k>=5
    u,v,x,y,q=[(p>>j)&1 for j in range(4,9)]
    if version==1:
        x^=u;y^=v;u^=(1^b)&x;v^=(1^b^a)&y
        u,v=np.where(a,v,u),np.where(a,u,v)
    elif version==2:
        x^=u;y^=v;u^=b&x;v^=(a^b)&y
        u,v=np.where(a,v,u),np.where(a,u,v)
    M=((32+(p>>4))<<k)>>10&7
    return np.array([a,b,l,h.astype(I),u,v,x,y,q],I),M
def tests(X,M,report=False):
    one=(1<<len(M))-1;F=[pack(v) for v in X]+[one]
    def sol(t,mask=one):
        return solve([x&mask for x in F],pack(t)&mask)
    D=[(M>>i)&1 for i in range(3)]
    y1=D[1]&D[2];y2=y1&D[0]
    targets=D+[y1,y2,D[0]^y1,D[1]^D[2]^y2,D[1]^y1^y2]
    base=np.array([sol(x) is not None for x in targets])
    opt=[]
    for a,b in ((1,3),(1,2),(2,3),(1,4),(2,4),(3,4)):
        code={u:[(v,w) for v,w in itertools.product([-1,0,1],repeat=2)if(a*v+b*w)%8==u]for u in range(8)}
        if not all(code.values()):continue
        for digits in itertools.product(*code.values()):
            x=np.array(digits,I)[M]
            vals=[]
            for j in (0,1):
                nz=(x[:,j]!=0).astype(I)
                sgn=(x[:,j]==1).astype(I)
                vals.append((sol(nz),sol(sgn,pack(nz))))
            cost=sum(t is None for pair in vals for t in pair)
            opt.append((cost,a,b,digits,vals))
    opt.sort(key=lambda t:t[0])
    if report:print('raw',len(M),base.astype(int).tolist(),'best',opt[:1])
    return dict(n=len(M),bits=len(F)-1,linear=base.tolist(),top=opt[0])
def analyze():
    p=sample();print('points',len(p),Counter((p&15).tolist()))
    data={}
    for j in range(3):
        X,H=state(p,j);hi=(p&15)>=5
        a=X[:,hi];z=H[hi]
        print('version',j);data[j]=dict()
        for idx,w in enumerate((a,np.vstack([a,z>>2]),np.vstack([a,z>>2,(z>>1)&1]),np.vstack([a,z>>2,(z>>1)&1,z&1]))):
            data[j][idx]=tests(w,z,True)
    write('hot65',dict(trials=data,states=p.tolist(),inputs=N))
if __name__=='__main__':analyze()
