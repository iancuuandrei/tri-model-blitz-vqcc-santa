# SPDX-License-Identifier: Apache-2.0
"""The numerator bit at place zero is idle through MAIN row t=1.
Use this line to collect XORs of live residuals before its first arithmetic use."""
from guide import *
import random
from time_span import Lin
def signals(q,u,k):
    d=2*q+1
    yield ('const',0),np.ones(len(q),I)
    for i in range(19,0,-1):yield ('seed',i),(u>>i)&1
    for i in range(7):yield ('v',i),(q>>i)&1
    for i in range(3):yield ('k',i),(np.minimum(k,7)>>i)&1
    rem=(1<<27)+u-3*d*(1<<17)
    for i in range(19,24):yield ('init',i),(rem>>i)&1
    for t in (16,15,14):
        s=(rem>=0).astype(I)
        yield ('orient'+str(t),14),((rem>>14)&1)^s
        rem=rem-(2*s-1)*(d<<t)
        for i in range(t+2,24):
            yield ('post'+str(t),i),((rem>>i)&1)^(s if i<23 else 0)
    for t in range(13,0,-1):
        rem=rem-np.where(rem<0,-d,d)*(1<<t)
        for i in range(t+2,t+10):yield ('post'+str(t),i),(rem>>i)&1
def gen(w):
    return signals(w['q'].astype(I),w['U'].astype(I),w['k'].astype(I))
def cols(w):return {k:pack(v) for k,v in gen(w)}
def compressed(w,x):
    seen=Lin(len(x));masks=[];keys=[]
    for name,val in cols(w[x-1]).items():
        if seen.add(val) is None:
            masks.append(val);keys.append(name)
    return masks,keys
def boolmat(w,x,keys):
    c=dict(gen(w[x-1]))
    return np.column_stack([c[k] for k in keys]).astype(np.uint8)
def express(w,chosen):
    ans=np.zeros(len(w),I);table=set(tuple(k) for k in chosen)
    for k,v in gen(w):
        if k in table:ans^=v;table.remove(k)
    assert not table
    return ans
def allmask(w,chosen):
    out=np.empty(N,bool)
    for x in chunks(65536):
        out[x-1]=express(w[x-1],chosen)
    return out
def greedy(mtx,desired,order):
    n=mtx.shape[1];width=(n+7)//8
    u=1<<n
    data=[int.from_bytes(r,'little')|(int(key)<<n) for r,key in zip(np.packbits(mtx,axis=1,bitorder='little'),desired)]
    piv={};ignored=[]
    for row in order:
        x=data[row];y=x&(u-1)
        while y:
            q=y&-y
            if q not in piv:piv[q]=x;break
            x^=piv[q];y=x&(u-1)
        if not y and x&u:ignored.append(int(row))
        if len(piv)>=n:break
    z=u
    for b,r in sorted(piv.items(),reverse=True):
        if (z&r).bit_count()&1:z|=b
    return z^u,len(piv),ignored
def gate_ticket(t):
    return [(v['min_margin'],v['mods']) for v in json.loads((BASE/'receipts/uideal0.json').read_text())['iterations']]
def problem(w,t):
    _,keys=compressed(w,sample_indices())
    print('independent columns',len(keys),'of',len(cols(w[:10])),flush=True)
    # Highest-risk cases at both the unconstrained and original fit.
    margins=[]
    for kk in range(2):
        a,b=domains(w,t,gate_ticket(t)[kk][1])
        id2=np.flatnonzero((t['W0']!=t['W1'])&(np.minimum(a,b)<135000000))
        margins.append(id2)
        del a,b
    u=np.minimum(t['s0'],t['s1'])
    x=np.unique(np.r_[np.arange(255),*margins,np.flatnonzero(u<135000000)])+1
    m=boolmat(w,x,keys)
    A,B,_,e0,e1,T=coords(w,t,x-1)
    return keys,x,m,A,B,e0,e1,T
def sample_indices():return np.random.default_rng(1286).integers(1,N+1,16384)
def status():
    w=get();t=tables();keys,x,m,A,B,e0,e1,T=problem(w,t)
    print('pool',len(x),len(keys),flush=True)
    final=[];high=0.;bestpack=None
    for kind,db in enumerate([delta0()]+[np.asarray(r[1],I) for r in gate_ticket(t)[:1]]):
        s0=T-np.abs(e0+subset_sum(A,db));s1=T-np.abs(e1+subset_sum(B,db))
        risk=np.minimum(s0,s1);order=np.flatnonzero(A!=B)
        order=order[np.argsort(risk[order])]
        d=(s1>s0).astype(np.uint8)
        q=max(i for i,j in enumerate(order) if risk[j]<62e6)
        for force in [None]+[int(j) for j in order[:q+1] if d[j]]:
            seq=order if force is None else np.r_[force,order]
            z,rank,ig=greedy(m,d,seq)
            p=np.array([(z>>j)&1 for j in range(len(keys))],np.uint8)
            cb=((m@p)&1).astype(bool)
            if not z:continue
            R=solve_lp(np.where(cb,B,A),np.where(cb,e1,e0),T,33)
            val=R['upper']
            if val>high:
                high=val;bestpack=(z,kind,force)
                print('new',kind,force,val,rank,len(ig),int(np.min(np.where(cb,s1,s0))),flush=True)
            final.append([float(val),kind,force,int(rank),hex(z)])
    write('bus_start',dict(columns=keys,items=len(x),top=sorted(final,key=lambda a:-a[0])[:20]))
if __name__=='__main__':status()
