# SPDX-License-Identifier: Apache-2.0
"""Common NumPy grid algebra used by measurement, actual lock, and smoke."""
import numpy as np
STEP156=np.pi/64
LAYOUTS={"P7_m20_m16":[20]*4+[16]*3,"P9_m20_m16":[20]*5+[16]*4,
         "P11_m20_m16_m14":[20]*4+[16]*4+[14]*3,"P7_L12":[20]*4+[16]*3}
def widths(ms,shared=False):
    p=np.zeros((15,5),int)
    for i,m in enumerate(ms,15-len(ms)): p[i]=(30-m+4-np.arange(5))//5
    # Hold the last endpoint of each tier to the next tier's longer prefix.
    if shared:p[15-len(ms):-1]=p[16-len(ms):]
    return p.ravel()
def pack_order(ed,s,limit=20):
    # #150 exact prefix knapsack, then heaviest legal split first.
    prev={0:-1}; children=[[] for _ in ed];par=[]
    for i,(a,b) in enumerate(ed):
        assert a in prev and b not in prev
        d=prev[a];par.append(d)
        if d>=0:children[d].append(i)
        prev[a]=prev[b]=i
    def dp(i):
        tab={1:(float(s[i]),[i])}
        for j in children[i]:
            sub=dp(j); new={}
            for n,(x,u) in tab.items():
                for m,(y,v) in sub.items():
                    if n+m<=limit and (n+m not in new or x+y>new[n+m][0]):
                        new[n+m]=(x+y,u+v)
            tab=new
        tab[0]=(0.,[])
        return tab
    pick=set(dp(0)[limit][1])
    todo=set(range(75));order=[]
    while todo:
        i=max((j for j in todo if par[j] not in todo),key=lambda j:(j in pick,s[j],-j))
        order.append(i);todo.remove(i)
    assert set(order[:limit])==pick
    return np.array(order)
def chart156(rows,ed,car):
    # Continuous lift, in ticks. Center every angle at 0 or 64 to encode b6 XOR b5.
    v=np.array(rows,float,copy=True).reshape(-1,76)
    x=np.empty((len(v),75));mid=64*car[:,np.arange(75)%5].astype(int)
    for k in range(74,-1,-1):
        a,b=ed[k];aa,bb=v[:,a],v[:,b]
        sign=np.where((aa<0)|((aa==0)&(bb>0)),-1.,1.)
        angle=np.arctan2(sign*bb,abs(aa))/STEP156
        flip=angle>=31.5
        x[:,k]=angle-64*flip
        v[:,a]=np.hypot(aa,bb)*sign*np.where(flip,-1.,1.)*np.where(mid[:,k],-1.,1.)
    return x,mid
def decode156(q,ed):
    u=np.zeros((len(q),76));u[:,0]=1.
    for j,(a,b) in enumerate(ed):
        z=q[:,j]*STEP156
        u[:,b]=u[:,a]*np.sin(z);u[:,a]*=np.cos(z)
    return u
def choices(x,step,H,h=1.,grad=0.):
    # Exact minimization on the car5 branch, including both endpoints of the allowed interval.
    x0=(x-H)/step
    lo=(-32-H+step-1)//step
    hi=(31-H)//step
    a=H+step*np.clip(np.floor(x0),lo,hi)
    b=H+step*np.clip(np.ceil(x0),lo,hi)
    da=(a-x)*STEP156;db=(b-x)*STEP156
    return np.where(grad*da+h*da**2<=grad*db+h*db**2,a,b)
def optimal(x,h,p,shared=False):
    """Exact finite-data minimizing dither. In shared mode enumerate a common lift per lane."""
    assert x.shape==h.shape and np.min(h)>=0
    n=(len(x)+15)//16; bank=np.arange(len(x))//16
    H=np.zeros((n,75),int)
    for lane in range(5):
        ks=np.flatnonzero((np.arange(75)%5==lane)&(p>0))
        if not len(ks):continue
        d=(1<<p[ks])[None,:]
        costs=[]
        for r in range(int(d.max())):
            q=choices(x[:,ks],d,r%d)
            cost=np.add.reduceat(h[:,ks]*(q-x[:,ks])**2,np.arange(0,len(x),16),axis=0)
            costs.append(cost.sum(1,keepdims=True) if shared else cost)
        H[:,ks]=np.argmin(costs,axis=0)%d
    return H,choices(x,1<<p,H[bank])
def check_planes(q,car,p,shared=True,l12=False):
    assert q.dtype==np.uint8 and q.shape==(len(car),75) and q.max()<128
    banks=np.arange(len(q))>>4
    assert np.array_equal(((q>>6)^(q>>5))&1,car[:,np.arange(75)%5])
    assert np.array_equal(car,car[::16][banks])
    mask=(1<<p)-1
    assert not np.any((q^q[::16][banks])&mask)
    proof=[]
    for i in range(15):
        sl=slice(5*i,5*i+5)
        if not np.any(p[sl]):continue
        z=q[::16,sl]
        bits=[(z[:,j]>>b)&1 for j in range(5) for b in range(p[5*i+j])]
        table=np.column_stack([car[::16]]+bits)
        high=np.arange(len(table))
        base=np.column_stack([np.ones(len(table),dtype='u1'),((high[:,None]>>np.arange(7))&1).astype('u1')])
        rank=_gf2_rank(np.column_stack([base,table]))-_gf2_rank(base)
        prev=slice(5*i-5,5*i)
        msk=np.minimum(mask[prev],mask[sl])
        delta=q[:,sl]^q[:,prev]
        if shared:assert not np.any(delta&msk)
        if l12 and i>=12:
            for a in [0,2,4]:
                v=np.arange(a,len(q)-9,16)
                assert not np.any(delta[v]^delta[v+1]^delta[v+8]^delta[v+9])
        proof.append(dict(batch=i,planted_bits=len(bits),pure_high_rank=rank,
                          shared_bits=int(np.minimum(p[prev],p[sl]).sum()),
                          mismatches=int(np.count_nonzero(delta&msk))))
    return proof

def _gf2_rank(M):
    import numpy as np
    A = M.copy() % 2
    r = 0
    for c in range(A.shape[1]):
        piv = np.where(A[r:, c] == 1)[0]
        if len(piv) == 0:
            continue
        A[[r, r + piv[0]]] = A[[r + piv[0], r]]
        for i in range(A.shape[0]):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
    return r


def make_car5_rows(A: int, seed: int = 1405):
    import numpy as np
    H16 = (A + 15) // 16
    rng = np.random.default_rng(seed + A)
    h_idx = np.arange(H16)
    base = np.column_stack(
        [np.ones(H16, dtype=np.uint8)] + [((h_idx >> b) & 1).astype(np.uint8) for b in range(7)]
    )
    r_base = _gf2_rank(base)
    for _ in range(256):
        car_bank = rng.integers(0, 2, size=(H16, 5), dtype=np.uint8)
        if _gf2_rank(np.hstack([base, car_bank])) == r_base + 5:
            return car_bank[np.arange(A) >> 4].astype(np.uint8)
    raise RuntimeError(f"Failed to sample rank-5 car5 for A={A}")




