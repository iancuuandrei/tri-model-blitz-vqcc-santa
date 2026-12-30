# SPDX-License-Identifier: Apache-2.0
"""Relax the final binary offset independently for each input. Test every
linear or one-product final divider sign against immutable phase words."""
from mux4lp import *
from dlast_lp import parity,enumerate_small
from dlast import get_tables,p0f
from bias65 import grid
from frac_edge import data as fdata, edge
from itertools import combinations
def solutions(n,base):
    V=parity(n)
    for a,b in [(0,0)]+[(a,b)for a in range(1,1<<n)for b in range(a+1,1<<n)if (a^b)>b]:
        q=base^(V[a]&V[b])
        for c,h in enumerate(V):
            for m in range(2):yield [c,a,b,m],q^h^m
def field(k,case):
    w=get()
    source=get_tables(w) if case==2 else fdata()
    f=BASE/f'scratch/signend_{k}_{case}.bin'
    dt=np.dtype([('W','<u8',(2,)),('s','<i8'),('key','u1'),('truth','u1'),('legal','u1')])
    if not f.exists():
        a=f.with_suffix('.partial')
        h=variant6();d=read('key'+str(k)+'_basis')['model']['fit']['mods']
        with a.open('xb') as out:
            for x in chunks(65536):
                vals=w[x-1];t=source[x-1]
                row=np.empty(len(x),dtype=dt)
                q=vals['q'].astype(I);l=vals['k'].astype(I)
                if case==2:
                    key=t['key'].astype(I)&15
                    y=p0f(key)
                    p=vals['P'].astype(I)^1
                else:
                    key,y=edge(t)
                    D=vals['D'].astype(I)^1
                    # Keep the separate treatment of x4 as a relaxation.
                    if x[0]==1:D[3]^=1
                    zz,_=M.div2(q,D)
                    p=M.quotient(zz)[1]
                row['key']=key;row['truth']=y
                u=2*p+h[(p>>7)+2048]
                ok=((u^p)>=0)&(u>=-524288)&(u<524288)
                low,hi=[],[]
                cost=[]
                for b in (0,1):
                    y,_=(main if k==7 else main4)(q,u^b)
                    W=route(y,l).astype(U)
                    row['W'][:,b]=W
                    ok&=(y>>25)==1
                    e=((W<<28)+(vals['oct'].astype(U)<<61)-refs()[x-1,0]).view(I)
                    cost.append(refs()[x-1,1].view(I)-np.abs(e+subset_sum(W,d)))
                row['s']=np.maximum(*cost);row['legal']=ok
                row.tofile(out)
        assert a.stat().st_size==N*dt.itemsize
        a.replace(f)
    return np.memmap(f,mode='r',dtype=dt,shape=(N,))
def variant6():
    from cube_base import variant
    return variant(6)
def sweep(k,case):
    n=4 if case==2 else 5
    b=field(k,case)
    t=cube_table(6) if k==7 else table()
    t0=t['s0'];t1=t['s1']
    pick=((b['W'][:,0]==b['W'][:,1])&(b['s']<100000000))
    ix=np.unique(np.r_[np.arange(255),np.flatnonzero(pick),np.flatnonzero((t0<130000000)&(t['W0']==t['W1']))])
    a=t[ix];v=b[ix];T=refs()[ix,1].view(I)
    old=np.zeros(1<<n,dtype=np.uint8)
    old[b['key']]=b['truth'];assert np.all(old[b['key']]==b['truth'])
    flags=np.bincount(b['key'][b['legal']==0],minlength=1<<n)
    miss=np.bincount(b['key'][b['s']<0],minlength=1<<n)
    A=a['W0'];B=v['W'][:,0]
    E=((A<<28)+(a['oct'].astype(U)<<61)-refs()[ix,0]).view(I)
    F=((B<<28)+(a['oct'].astype(U)<<61)-refs()[ix,0]).view(I)
    i0=(A==a['W1']);i1=(B==v['W'][:,1])
    sols=[]
    for spec,bits in solutions(n,old):
        if flags@bits:continue
        sols.append((int(miss@bits),spec,bits))
    sols.sort(key=lambda t:t[:2])
    print('sweep',k,case,'legal',len(sols),'pool',len(ix),'unreachable',int(flags.sum()),'prior',sols[0][:2]if sols else None,flush=True)
    tested=[];seen=set();dual=[]
    for e,s,h in sols:
        key=bytes(h[v['key']])
        if key in seen:continue
        seen.add(key)
        k0=h[v['key']];use=np.where(k0,i1,i0)
        q=np.flatnonzero(use)
        if not len(q):continue
        W=np.where(k0,B,A);Y=np.where(k0,F,E)
        say=solve_lp(W[use],Y[use],T[use],33)
        val=say['upper']
        tested.append([val,s,e]);dual.append((val,s,h))
    top=sorted(tested,reverse=True)[:12]
    notes=[]
    for val,s,h in sorted(dual,key=lambda q:-q[0])[:5]:
        k0=h[v['key']];use=np.where(k0,i1,i0)
        q=np.flatnonzero(use)
        W=np.where(k0,B,A);Y=np.where(k0,F,E)
        z=solve_lp(W[q],Y[q],T[q],33,True)
        notes.append(dict(controls=s,bound=z['bound'],witnesses=[(int(ix[q[j]])+1,p,h)for j,p,h in z['dual']]))
    print(k,case,'best',top[:4],flush=True)
    write(f'signend_{k}_{case}',dict(N=N,phase_sample=len(ix),old=old.tolist(),invalid=flags.tolist(),unique=len(tested),feasible=len(sols),top=top,notes=notes))
if __name__=='__main__':sweep(*map(int,sys.argv[1:]))
