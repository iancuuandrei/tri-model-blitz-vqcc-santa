# SPDX-License-Identifier: Apache-2.0
"""Fit an idle-wire parity. Rank the activation constraints, exchange pivots
and use active margin inequalities for inexpensive candidate screening."""
from bus import *
import itertools
from collections import Counter
def linear(m,sel):
    a=0
    for j in range(len(sel)):
        if sel[j]:a^=m[j]
    return a
def choices(M,order):
    n=M.shape[1];r=0;z=1<<n
    data=[int.from_bytes(b,'little') for b in np.packbits(M,axis=1,bitorder='little')]
    piv={};keys=[]
    for i in order:
        x=data[i]|(z<<r)
        u=x&(z-1)
        while u:
            k=u&-u
            if k not in piv:piv[k]=x;keys.append(i);r+=1;break
            x^=piv[k];u=x&(z-1)
        if r==n:break
    inv=[0]*r
    for k,row in sorted(piv.items(),reverse=True):
        h=row^k;tar=h>>n
        for bit,yy in piv.items():
            if h&bit:
                assert bit>k
                tar^=yy>>n
        piv[k]=k|(tar<<n)
        while tar:
            q=tar&-tar;inv[q.bit_length()-1]|=k;tar^=q
    assert len(keys)==n
    return np.array(keys,I),inv
def mvector(z,n):
    return np.unpackbits(np.frombuffer(z.to_bytes((n+7)//8,'little'),np.uint8),bitorder='little')[:n]
def exercise():
    from cube_base import make
    k=int(sys.argv[1])
    w=t=make(k)
    bas=json.loads((BASE/f'receipts/cbase{k}.json').read_text())['fits']
    src=np.array(bas[0]['mods'],I);ideal=np.array(bas[1]['mods'],I)
    name=f'cube{k}'
    ids=json.loads((BASE/'receipts/bus_start.json').read_text())
    keys=[tuple(k) for k in ids['columns']]
    a0=t['s0'];a1=t['s1']
    idx=np.unique(np.r_[np.arange(255),np.flatnonzero(np.minimum(a0,a1)<150000000),worst_rows(a0,300)])
    x=idx+1;M=boolmat(w,x,keys)
    A=t['W0'][idx];B=t['W1'][idx]
    e0=err(w,A,x);e1=err(w,B,x);T=refs()[idx,1].view(I)
    print('points',len(x),'cols',len(keys),flush=True)
    packm=[pack(c) for c in M.T]
    n=len(keys)
    def transform(z):
        d=0
        while z:
            p=z&-z;d^=packm[p.bit_length()-1];z^=p
        return d
    def unpack(z):
        return np.unpackbits(np.frombuffer(z.to_bytes((len(x)+7)//8,'little'),np.uint8),bitorder='little')[:len(x)]
    I0=delta0()
    def slacks(V):
        return T-np.abs(e0+subset_sum(A,V)),T-np.abs(e1+subset_sum(B,V))
    s0,s1=slacks(I0)
    assert np.array_equal(s0,a0[idx]) and np.array_equal(s1,a1[idx])
    opp=np.flatnonzero(A!=B)
    best=46000000;d0=I0;top=[];seen=set();rnd=np.random.default_rng(1227)
    witnesses=set(np.flatnonzero(s0<=61576800).tolist())
    details=[]
    def solve(v,j):
        return solve_lp(np.where(v[j],B[j],A[j]),np.where(v[j],e1[j],e0[j]),T[j],33)
    for it in range(18):
        ref=d0
        if it in (3,9):ref=src
        if it in (1,4,7,10,13,16):ref=np.rint(.70*I0+.30*ideal).astype(I)
        if it in (6,12):ref=np.rint(.55*I0+.45*src).astype(I)
        if it in (5,8,11,14,17):ref=np.rint(.85*d0+.15*ideal).astype(I)
        s0,s1=slacks(ref)
        g=np.minimum(s0,s1).astype(float)
        if it>=2:g+=rnd.normal(0,1000000+it%7*900000,len(x))
        order=opp[np.argsort(g[opp])]
        choose=(s1>s0)
        base,par=choices(M,order)
        z=linear(par,choose[base])
        assert np.array_equal(unpack(transform(z))[base].astype(bool),choose[base])
        num=0;hi=-1e21;cnt=0;trained=0
        hard=np.unique(np.r_[np.arange(45),np.array(sorted(witnesses),I),worst_rows(s0,35)]).astype(I)
        # One- and two-pivot exchanges in the feasible directions. Random
        # projections focus on choices close to the active set.
        V=[0]+par[::-1]
        V.extend(par[i]^par[j] for i,j in itertools.combinations(range(n-24,n),2))
        for _ in range(160):
            nodes=rnd.choice(np.arange(n-31,n),size=int(rnd.integers(3,10)),replace=False)
            V.append(reduce(lambda a,b:a^b,(par[i] for i in nodes),0))
        for togg in V:
            cand=z^togg
            if not cand or cand in seen:continue
            seen.add(cand);cb=unpack(transform(cand))
            risk=np.where(cb,s1,s0)
            if int(risk.min()) < -25000000:continue
            small=np.unique(np.r_[hard,worst_rows(risk,60)])
            part=solve(cb,small);cnt+=1
            if part['upper']<best:continue
            trained+=1
            part=solve(cb,np.arange(len(x)))
            val=part['upper'];hi=max(hi,val);num+=1
            if val<=best:continue
            draws=[keys[i] for i in range(n) if cand>>i&1]
            print('active',it,len(seen),round(val),len(draws),flush=True)
            active=idx[part['active']]
            fullbit=allmask(w,draws)
            assert np.array_equal(fullbit[idx],cb)
            result=full_response(w,t,fullbit,np.unique(np.r_[np.arange(255),active,idx[worst_rows(risk,150)]]))
            del fullbit
            print('full',it,result['min_margin'],'taps',len(draws),'prev',best,flush=True)
            top.append(dict(mask=hex(cand),taps=draws,fit=result))
            if result['min_margin']>best:
                best=result['min_margin'];d0=np.array(result['mods'],I)
                witnesses.update(part['active'].tolist())
                write(name+'_winner',dict(winner=top[-1],iteration=it,seen=len(seen)))
        details.append(dict(iteration=it,restricted=cnt,tightened=trained,top=hi,seen=len(seen)))
        print('end',it,cnt,num,'best',best,'peak',peak(),flush=True)
    write(name+'_search',dict(results=top,details=details,seen=len(seen)))
if __name__=='__main__':
    from functools import reduce
    exercise()
