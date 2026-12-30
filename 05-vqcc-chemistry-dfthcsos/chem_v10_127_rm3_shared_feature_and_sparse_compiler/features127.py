# SPDX-License-Identifier: Apache-2.0
"""GF(2) prefix interpolation, degree screen and adaptive feature trials."""
from safe127 import *
from itertools import combinations
def mobius(x):
    y=x.copy()
    for i in range(11):
        n=1<<i
        for start in range(n,len(y),n*2):
            end=min(start+n,len(y))
            y[start:end]^=y[start-n:end-n]
    return y
def vecs(a):
    addr=np.arange(a)
    return [pack(addr>>i&1) for i in range(11)]
def lin(xs,m):
    v=0
    for i in each(m): v^=xs[i]
    return v
def features(a,desc):
    v=vecs(a)
    out=[]
    for f in desc:
        x=(1<<a)-1
        for m in f:x &= lin(v,m)
        out.append(x)
    return out
def monomials(ds):
    return [tuple(1<<j for j in c) for d in ds for c in combinations(range(11),d)]
class Elim:
    def __init__(self):self.p={}
    def add(self,x):
        while x:
            t=x.bit_length()
            if t not in self.p:self.p[t]=x;return True
            x^=self.p[t]
        return False
def rank(xs):
    p=Elim()
    return sum(int(p.add(x)) for x in xs)
def targets(w):
    return [pack(w[:,i]>>j&1) for j in range(5,-1,-1) for i in range(w.shape[1])]
def greedy(target,fs,desc,rounds=5):
    # A translated ordinary monomial is an XOR of submonomials.
    where={tuple(f):j for j,f in enumerate(desc)}
    terms=[]
    for i,f in enumerate(desc):
        tx=[(fs[i],1<<i)]
        if len(f)>1 and all(m.bit_count()==1 for m in f):
            for mask in range(1,1<<len(f)):
                ids=[where[tuple(x for j,x in enumerate(f) if not t>>j&1)] for t in range(mask+1) if t&mask==t]
                tx.append((lin(fs,sum(1<<q for q in ids)),sum(1<<q for q in ids)))
        terms.extend((val,code) for val,code in tx if val)
    # Best improvement in each of a small number of deterministic blocks.
    blocks=[terms[k:k+55] for k in range(0,len(terms),55)]
    def one(x):
        weight=x.bit_count(); c=0
        for step in range(rounds):
            old=weight
            for block in (blocks if step%2==0 else blocks[::-1]):
                best=None
                for val,code in block:
                    v=(x^val).bit_count()
                    if v<weight:weight=v; best=val,code
                if best:x^=best[0];c^=best[1]
            if weight==old:break
        return x,c
    return list(zip(*(one(x) for x in target)))
def fit(w,a):
    target=targets(w)
    base=monomials([0,1,2])
    fs=features(a,base)
    residual,_=greedy(target,fs,base)
    rng=np.random.default_rng(127+a)
    cands=monomials([3])
    for _ in range(260):
        f=tuple(map(int,rng.integers(1,2048,size=3)))
        if rank(f)==3:cands.append(f)
    # Select independent degree-three directions using improvements over a quadratic fit.
    def gain(x):
        return sum(max(0,t.bit_count()-(x^t).bit_count())**2 for t in residual)
    cand=sorted(zip(features(a,cands),cands),key=lambda p:-gain(p[0]))
    e=Elim()
    for x in fs: e.add(x)
    extra=[f for x,f in cand if e.add(x)]
    assert len(extra)>=125
    for name,desc in [('rm2',base),('rm3',monomials([0,1,2,3]))]+[(str(d),base+extra[:d-55]) for d in [150,165,180]]:
        fs=features(a,desc)
        res,coef=greedy(target,fs,desc)
        bits=np.zeros_like(w,dtype=np.uint8)
        for k,t in enumerate(target):
            v=lin(fs,coef[k])
            assert t^v==res[k]
            bits[:,k%75]|=np.unpackbits(np.frombuffer(v.to_bytes((a+7)//8,'little'),dtype='u1'),bitorder='little')[:a]<<(5-k//75)
        carrier=(w>>6)^((w>>5)&1)
        bits|=(carrier^(bits>>5))<<6
        anf=mobius(bits&63)
        maxdeg=max(i.bit_count() for i in range(a) if anf[i].any())
        assert maxdeg<= (2 if name=='rm2' else 3)
        errors=np.array([v.bit_count() for v in res]).reshape(6,75)
        meta=dict(features=desc,rank=rank(fs),shears=sum(any(x.bit_count()>1 for x in f) for f in desc),coefficients=[hex(c) for c in coef],errors=errors.tolist(),plane_errors=errors.sum(axis=1).tolist(),degree=maxdeg,hash=digest(bits.tobytes()),peak=peak())
        np.save(f'fits/{a}_{name}.npy',bits)
        save(f'fits/{a}_{name}.json',meta)
        print(a,name,meta['plane_errors'],meta['rank'],meta['shears'],peak(),flush=True)
if __name__=='__main__':
    Path('fits').mkdir(exist_ok=True)
    for a in [1588,1501,1219]:
        fit(load(a)['angle_words'].astype('u1'),a)
