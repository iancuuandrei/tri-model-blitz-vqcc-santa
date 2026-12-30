# SPDX-License-Identifier: Apache-2.0
"""Independent support-only stress, with exact weight law. Error amplitudes
cannot change C. Six distinct roots force a first nonunit at any fixed
degree two place. This is a domain test, never a source of gate controls.
"""
from place import *
from projective import weights
def lift(labels):
    t,n=labels.shape
    d=blank(36,n);d[35]=1
    for i,r in enumerate(labels):
        d[34-i:35]^=mul(r,d[35-i:].copy())
    return d

def quotient(b,c,h):
    r=b.copy()
    r[:-1]^=mul(h[0],c)
    r[1:]^=mul(h[1],c)
    for i in range(len(r)-1,1,-1):
        r[i-1]^=r[i]
        r[i-2]^=mul(2048,r[i])
    assert not r[:2].any()
    return r[2:]

def eval_q(x):
    a=blank(2,len(x[0]))
    for r in x[::-1]:
        a[0],a[1]=r^mul(2048,a[1]),a[0]^a[1]
    return a

def detect(d):
    # Independent monomial basis, without the grid circuit or its tails.
    n=len(d[0]);x=ref.sqrt_table[d];a,b=x[::2],x[1::2]
    c=a[:-1]^mul(b[:-1],mul(a[-1],I[b[-1]]))
    assert b[-1].all()
    bad=np.zeros(n,np.int32);stop=np.zeros(n,np.int32)
    for m in range(17,0,-1):
        c0=eval_q(c);empty=~c0.any(axis=0)
        nonzero=c.any(axis=0)
        defect=empty&nonzero
        assert not bad[defect].any()
        bad[defect]=m
        genuine=empty&~nonzero
        assert not stop[genuine].any()
        stop[genuine]=m
        if defect.any():
            # These columns are already counted. Continue them artificially
            # as deterministic stopped dummy pairs, with no second count.
            b[:,defect]=0;b[-1,defect]=1;c[:,defect]=0
        c[0,empty]=b[-1,empty];c0[0,empty]=b[-1,empty]
        assert c0[:,empty].any(axis=0).all()
        if m==1:break
        q=mp.ext(mp.reciprocal(c0),eval_q(b))
        b,c=c,quotient(b,c,q)
    eq(stop[bad==0],first(d)[bad==0]//2)
    return bad

def unique(rng,w,n):
    cols=rng.integers(1,4096,(w,n),dtype=np.int32)
    if w<2:return cols
    while True:
        repeats=(np.diff(np.sort(cols,axis=0),axis=0)==0).any(axis=0)
        if not repeats.any():return cols
        cols[:,repeats]=rng.integers(1,4096,(w,int(repeats.sum())),dtype=np.int32)

def witness(roots):
    # Use nonzero amplitudes 1..w. Construct P through its partial fractions.
    roots=np.asarray(roots,np.int32);w=len(roots);weights0=np.arange(1,w+1,dtype=np.int32)
    assert w==len(set(map(int,roots))) and min(roots)>0 and max(roots)<4096
    d=lift(roots[:,None]);p=blank(35,1)
    for i,r in enumerate(roots):
        p[:,0]^=mul(i+1,lift(np.delete(roots,i)[:,None])[1:,0])
    x=ref.sqrt_table[d];a,b=x[::2],x[1::2]
    z=ref.sqrt_table[p];t=z[-1];payload=np.vstack((z[:34:2]^mul(t,b[:-1]),z[1:34:2]))
    aa,bb,y,st,hist=mp.solve(a,b,payload)
    eq(aa,a);eq(bb,b);eq(st,first(d)//2)
    L=blank(35,1);L[:34:2]=y[:17];L[1:34:2]=y[17:];L[-1]=t
    K=dw.apply(d,L);r=np.zeros(w,np.int32)
    for e in K[::-1]:r=mul(r,roots)^e[0]
    eq(r,weights0)
    pr,lr=reverse_raw(d,K);eq(p,pr);eq(lr,L)
    ar,br,back,st2,h2=mp.solve(a,b,y,True)
    eq(ar,a);eq(br,b);eq(st2,st);eq(back,payload)
    assert hist[0][2]==h2[0][2] and hist[0][2]
    m=int(detect(d)[0]);assert m>0
    return dict(first_nonunit_m=m,roots=roots.tolist(),word_exchange_verified=True,steps=list(map(int,hist[0][2])))

def six():
    targets=set(map(int,np.flatnonzero(mp.trace(np.arange(4096,dtype=np.int32)))))
    assert len(targets)==2048 and 2048 in targets
    found={};rng=np.random.default_rng(7630112048)
    for j in range(64):
        if len(found)==2048:break
        prefix=rng.choice(np.arange(1,4096,dtype=np.int32),size=5,replace=False)
        last=np.setdiff1d(np.arange(1,4096,dtype=np.int32),prefix)
        r=np.vstack((np.tile(prefix[:,None],(1,len(last))),last))
        d=lift(r);e=d[29:][::-1]
        a=e[3]^mul(e[1],e[2]);b=e[5]^mul(e[1],e[4]);c=mul(e[1],e[6])
        val=ref.sqrt_table[mul(mul(a,c),sq(I[b]))]
        scale=ref.sqrt_table[mul(a,I[b])]
        for i,k in enumerate(val.tolist()):
            if k in targets and k not in found:
                found[k]=mul(r[:,i],scale[i])
    assert set(found)==targets
    delta=np.array(sorted(found),np.int32)
    r=np.column_stack([found[int(x)] for x in delta])
    assert (r!=0).all() and (np.diff(np.sort(r,axis=0),axis=0)!=0).all()
    d=lift(r);x=ref.sqrt_table[d];a,b=x[::2],x[1::2]
    c=a[:-1]^mul(b[:-1],a[-1])
    assert not c[:14].any() and c[-1].all()
    eq(c[14],mul(delta,c[16]));eq(c[15],c[16])
    record=witness(found[2048]);assert record['first_nonunit_m']==17
    return dict(covered=len(found),batches=j,sha_sorted_delta_and_roots=sha(np.vstack((delta,r)).T),
                 chosen_place=record,weighted_draw=False)

def stress(quick,seed=0xD01270,samples=1024000):
    rng=np.random.default_rng(seed)
    n=8192 if quick else samples
    hist=np.bincount(rng.choice(36,size=n,p=weights()),minlength=36)
    assert len(hist)==36 and int(hist.sum())==n
    cases=[];seen=0;h=hashlib.sha256()
    for w,count in enumerate(hist):
        for start in range(0,int(count),4096):
            size=min(4096,int(count)-start)
            roots=unique(rng,w,size);h.update(canonical_bytes(roots))
            d=lift(roots);fail=detect(d)
            for i in np.flatnonzero(fail):
                record=witness(roots[:,i])
                assert record['first_nonunit_m']==int(fail[i])
                cases.append(record)
            seen+=size
        if count>0 and w%4==0:print('SUPPORT',w,seen,len(cases),flush=True)
    assert seen==n
    return dict(seed=seed,n=n,histogram=hist.tolist(),sha_labels=h.hexdigest(),nonzero_C_multiple_Q=len(cases),examples=cases)

def main():
    check7();quick='--fast' in sys.argv
    atlas=six()
    print('DIRECTED',atlas,flush=True)
    holdout=stress(quick)
    print('FRESH',holdout['n'],holdout['nonzero_C_multiple_Q'],flush=True)
    finish12('exceptional',dict(directed=atlas,support_holdout=holdout,scope='Word-level support and pivot test only. Independent fresh supports from the specified law. Amplitudes integrated out.'),
             dict(build=False,new_score=None,net_saving=None,missing=['coherent exchange of roles when C is a nonzero multiple of Q','input preparation and official controls']))
if __name__=='__main__':main()
