# SPDX-License-Identifier: Apache-2.0
"""Retarget the fourth terminal rounding after the new cubic.
Each optimistically chosen bit is an upper comparison until realizable."""
from pivot import *
from dlast import route
from tail_degree import t5
def main4(q,u,j4=None,stop=4):
    y,v=t5(q,u,3)
    d=q*2+1
    for j in range(4,8):
        s=(v<0).astype(I)
        a=(d>>(j-1))&1
        p=int(j==7);c=((d>>7)&1)if p else a
        if j==4 and j4 is not None:c=j4(q,y,v)
        v=M._wrap(v-(1-2*s)*(((d>>(j+p))+c)<<p),10-j)
        y=y*2+(v>=0)
    return y,v
def read(n):return json.loads((BASE/f'receipts/{n}.json').read_text())
def table():
    w=cube_table(6)
    p=BASE/'scratch/mux4lp.bin'
    info=read('cube3_basis')['model'];d=info['fit']['mods']
    if not p.exists():
        p0=p.with_suffix('.partial')
        with p0.open('xb') as f:
            for x in chunks(65536):
                h=w[x-1].copy();k=h['k'].astype(I);v=h['U'].astype(I);q=h['q'].astype(I)
                for j in range(2):
                    y,_=main4(q,v^j)
                    assert np.all(y>>25==1)
                    z=route(y,k).astype(U)
                    h['W'+str(j)]=z
                    e=((z<<28)+(h['oct'].astype(U)<<61)-refs()[x-1,0]).view(I)
                    h['s'+str(j)]=refs()[x-1,1].view(I)-np.abs(e+subset_sum(z,d))
                h.tofile(f)
        assert p0.stat().st_size==w.nbytes
        p0.replace(p)
    return np.memmap(p,mode='r',dtype=w.dtype,shape=(N,))
def run():
    t=table();info=read('cube3_basis')['model'];d=info['fit']['mods']
    a=t['s0'];b=t['s1'];idx=np.unique(np.r_[np.arange(255),np.flatnonzero(np.minimum(a,b)<135000000)])
    A,B,E,F,T=coords2(t,idx)
    same=np.flatnonzero(A==B)
    bound=solve_lp(A[same],E[same],T[same],33,True)
    bound['dual']=[(int(idx[same[i]])+1,p,h)for i,p,h in bound['dual']]
    if issubclass(type(bound['mods']),np.ndarray):bound['mods']=bound['mods'].tolist()
    print('retained',len(idx),'same',len(same),bound['bound'],'U0 free',np.maximum(a,b).min(),flush=True)
    lo=a[idx];hi=b[idx];tune={}
    for k in range(4):
        choose=hi>lo
        if k==0:choose=express(t[idx],info['taps']).astype(bool)
        part=solve_lp(np.where(choose,B,A),np.where(choose,F,E),T,33,True)
        d=part['mods'];lo=T-np.abs(E+subset_sum(A,d));hi=T-np.abs(F+subset_sum(B,d))
        print(k,float(part['upper']),np.min(np.maximum(lo,hi)),[(g,int(np.sum(np.minimum(lo,hi)<g*1e6))) for g in (0,25,40,45,50)],flush=True)
        tune[k]=dict(upper=float(part['upper']),mods=np.asarray(d).tolist(),support=[(int(idx[j])+1,v)for j,v in part.get('support',[])])
    write('mux4lp',dict(N=N,retained=len(idx),same=same.size,bound=bound,iterations=tune))
if __name__=='__main__':run()
