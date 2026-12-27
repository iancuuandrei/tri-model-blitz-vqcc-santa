# SPDX-License-Identifier: Apache-2.0
"""Derive per-prefix admissible correction windows using an integer phase witness."""
from window import *
from angles import scatter
def bounds(path):
    with np.load(path) as a:
        row=json.loads(str(a['row']));H=a['H'];delta=a['z']
    print(row,flush=True)
    D=Data(*[row[k] for k in ['m','neg','rule','f1','f2','off2']])
    L=D.L=row['L'];D.pre=row['pre']
    D.c=sum(z<<(2*j) for j,z in enumerate(row['code'][1:]))
    codes=np.array(row['code'])[np.maximum(0,D.k-7)]
    p=D.p^(codes if D.pre else 0)
    idx=(p>>(L-1))+len(H)//2
    table=np.zeros((3,2048),dtype=np.int64)
    for i in range(11):table[:,1<<i:2<<i]=table[:,:1<<i]+delta[i::11,None]
    B=1<<(26-row['m'])
    gaps=[]
    for offset in range(-10,11,2):
        bad=D.stage(H+offset)
        e=((D.w.astype(np.uint64)<<28)-D.target).view(np.int64)
        for j in range(3):e+=table[j,(D.w>>(11*j))&2047]
        slack=D.tol-abs(e)
        if bad:
            u=(2*p+(H+offset)[idx])^(0 if D.pre else codes)
            slack[(u>=B)|(u< -B)]=-10**16
        lo=np.full(len(H),2**60,dtype=np.int64);np.minimum.at(lo,idx,slack)
        gaps.append(lo)
        if not offset:assert abs(int(lo.min())-row['margin'])<50
    np.savez(str(path).replace('env','gap'),H=H,gaps=np.array(gaps),row=json.dumps(row))
def window(path,margin,g):
    with np.load(path) as a:
        H=a['H'];gaps=a['gaps'];row=json.loads(str(a['row']))
    keep=gaps>=margin
    i=len(keep)//2
    assert np.all(keep[i])
    lo=H.copy();hi=H.copy()
    for j in range(1,i+1):
        lo-=2*keep[i-j:i].all(axis=0)
        hi+=2*keep[i+1:i+j+1].all(axis=0)
    return row,(lo&~1)<<g,((hi&~1)+2<<g)-1,H
def fit_poly(path,g,margin,scope,limit=15):
    row,lo,hi,H=window(path,margin,g)
    L=row['L'];m=row['m'];cb=20-2*m;b=27-m-L
    t=np.arange(-(1<<(b-1)),1<<(b-1),dtype=np.int64)
    cfg=derive(m,L,g,cb)
    mask=list(cfg['terms'])
    if scope>1:mask=sorted(set(mask)|{j<<(b-cb) for j in range(1,1<<cb) if j.bit_count()<=scope})
    raw=np.array([cfg['terms'].get(i,0) for i in mask]+[cfg['bias']])
    X=np.column_stack([np.bitwise_count((t&i).astype(np.uint32))&1 for i in mask]+[np.ones(len(t),int)]).astype(float)
    ref=X@raw
    low=lo-ref;high=hi-ref
    # Prefer powers of two to reduce the number of additions in the lowest columns.
    def cost(z):
        d=0
        for k in range(L+1+g):
            v=0 if not z&1 else (1 if z%4==1 else -1)
            if v:d+=1+.75*(k<2)
            z=(z-v)//2
        return d
    A=[];q=[];pos=[]
    for j,i in enumerate(mask):
        poss=(-1,1) if scope else ()
        if not scope and (i&-i)>=1<<(b-cb):poss=(-1,1)
        if scope==1 and raw[j]%4==0:poss=()
        a=[]
        for d in poss:
            a.append(len(q));q.append(cost(raw[j]+d)-cost(raw[j])+.05)
            A.append(X[:,j]*d)
        pos.append(a)
    A=np.array(A+[np.ones(len(t))]).T
    q=np.array(q+[0.]);R=np.zeros((len(mask),len(q)))
    for i,j in enumerate(pos):R[i,j]=1
    print('model',L,g,margin,scope,len(q),'tight',np.sum(hi-lo<4<<g),np.max(low),np.min(high),flush=True)
    a=np.argsort(hi-lo)[:230]
    ix=np.unique(np.r_[a,np.flatnonzero((low>0)|(high< -8))[:150],np.linspace(0,len(t)-1,70,dtype=int)])
    import time
    tm0=time.monotonic()
    for it in range(15):
        if time.monotonic()-tm0>limit:return
        opt=milp(q,integrality=np.ones(len(q)),bounds=Bounds([0]*(len(q)-1)+[-48],[1]*(len(q)-1)+[48]),constraints=[LinearConstraint(R,-np.inf,1),LinearConstraint(A[ix],low[ix],high[ix])],
            options={'time_limit':max(.5,limit-(time.monotonic()-tm0)),'threads':1,'mip_rel_gap':.1})
        if opt.x is None:
            print(opt.message,flush=True);return
        w=np.rint(opt.x).astype(np.int64);y=A@w
        z=np.maximum(low-y,y-high)
        bad=np.flatnonzero(z>0)
        print(it,len(ix),opt.fun,'bad',len(bad),flush=True)
        if len(bad)==0:
            s={int(m):int(raw[j]+sum(w[i]*d for i,d in zip(pos[j],[-1,1]))) for j,m in enumerate(mask)}
            cfg.update(terms={k:v for k,v in s.items() if v},bias=int(raw[-1]+w[-1]))
            assert np.array_equal(((ref+y).astype(np.int64)>>g&~1)+(t&1),values(cfg))
            key=Path(str(path).replace('gap','sol').replace('.npz',f'_{g}_{margin}_{scope}.json'))
            key.write_text(json.dumps(dict(cfg=cfg,row=row),indent=2))
            print('FOUND',key,flush=True);return True
        ix=np.unique(np.r_[ix,bad[np.argsort(-z[bad])[:200]]])
if __name__=='__main__':
    for job in sys.argv[1:]:
        p='tmp/env'+job+'.npz';q=p.replace('env','gap')
        if not Path(q).exists():bounds(p)
        for g in [1,0]:
            for scope in [0,1,3]:
                if fit_poly(q,g,10000000,scope,15):break
