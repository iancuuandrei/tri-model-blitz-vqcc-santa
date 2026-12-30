# SPDX-License-Identifier: Apache-2.0
"""Reproducible structured transition benchmarks. No fixture is assumed to pass chemistry."""
from fusion80 import *
from trace80 import record
from cost80 import csvwrite
As=[1219,1346,1473,1484,1840,1868]
def msb_mask(j,b):
    return sum(((1<<b)-1)<<(6*k+6-b) for k in range(j))
def fixture80(n,j,m,t,ex,b,checks=0,mode=None):
    """Plant constraints in an actual transition. Payload status is checked before compiling.
    Active coordinates rotate between words. Remaining coordinates are dependent, with
    separate dependent mappings for tied MSB and free LSB bands."""
    z=np.load('inputs/'+('B28' if n>1484 else 'R11B')+'_ref.npz')
    q=z['angle_words'];e=z['tree_edges']
    if n>len(q):
        # Extrapolate legal transition samples, never a chemistry-preserving padding claim.
        q=np.vstack((q,q[76:76+n-len(q)]))
    q=q[:n]
    M=32 if t>=2 and b==6 else 16
    G=high_label((n+M-1)//M,j)[np.arange(n)//M]
    w=plant(q,e,G)
    k=13 if j==5 else 11
    prev=w[:,(k-1)*j:k*j];post=w[:,k*j:(k+1)*j]
    D=payload(prev)^payload(post)
    if mode=='dense':
        D=np.random.default_rng(8091+n).integers(0,1<<(6*j),len(D),dtype='u8')
    mask=msb_mask(j,b)
    # Keep every requested free direction first. For J=6,m=18,b=3 there are 18 free
    # directions and zero room for an independent tied bit at this rank.
    cols=lambda keep:[6*i+k for k in range(6) for i in range(j) if (mask>>(6*i+k))&1==keep]
    a=np.arange(n);d=D.copy();D=np.zeros_like(d)
    rem=m
    for keep in [0,1]:
        C=cols(keep);dim=min(rem,len(C));rem-=dim
        if not dim:
            if keep and b<6:D|=d[(a//16)*16]&mask
            continue
        mapping=np.where(a<76,a,np.maximum(76,a&~((1<<t)-1))) if ex else a&~((1<<t)-1)
        vals=d[mapping] if keep else d
        for r,v in enumerate(C):
            u=(vals>>C[r%dim])&1
            if r>=dim and dim>1:u^=(vals>>C[(r+1)%dim])&1
            D|=u<<v
    if checks:
        # Three disjoint constraints on pairs of halves. Each kills one low mode of
        # the second phase. Pad the tail with zero mixed coefficients.
        H=(n+15)//16;Z=np.zeros((H,16),'u8');Z.ravel()[:n]=D
        if checks==3:
            for i in (0,2,4):Z[:,9+i]=Z[:,i]^Z[:,i+1]^Z[:,i+8]
        elif checks in (6,8,9,10,11):
            # Dimension 15-checks. Keep independent affine high/low offsets.
            l=15-checks
            for i in range(l+1,16):Z[:,i]=Z[:,0]^Z[0,i]^Z[0,0]
        if n%16:
            # Legal partial bank. Force it to the additive completion.
            Z[-1]=Z[0]^Z[0,0]^Z[-1,0]
        D=Z.ravel()[:n].copy()
    if t:
        idx=a&~((1<<t)-1)
        sel=(a>=76 if ex else np.ones(n,bool))&((idx>=76) if ex else True)
        assert not np.any((D[sel]^D[idx[sel]])&mask)
        # Both endpoints independently obey the same ties.
        dp=payload(prev);dp=(dp&~np.uint64(mask))|(dp[np.where(a<76,a,np.maximum(idx,76)) if ex else idx]&mask)
        prev=words(dp,j,G)
    post=words(payload(prev)^D,j,G)
    if t:
        for x in (prev,post):
            assert not np.any((payload(x)[sel]^payload(x)[idx[sel]])&mask)
    return prev,post
def modes(x,y):
    lo,hi,X,idx,fan=split(payload(x)^payload(y),16,x.shape[1])
    return len(idx),len(basis([packed((X[:,l,None]>>np.arange(len(idx),dtype='u8'))&1) for l in range(1,16)]))
def trial(n,j,m,t,ex,b,c,beam=0,dense=False):
    x,y=fixture80(n,j,m,t,ex,b,c,'dense' if dense else None)
    a,l=modes(x,y)
    assert a==m,(a,m)
    if c:assert l==15-c,(n,j,m,c,l)
    eff=t if b==6 else 0
    p=4 if not eff else (3 if eff in (1,2) else 2)
    ops,s=compile80(x,y,eff,p,ex and eff>0,True,beam,two=(c!=9))
    tag=f'{n}_{j}_m{m}_t{t}_e{int(ex)}_b{b}_c{c}'
    fam=('fused' if c else 'partial' if b<6 else 'exempt' if ex else 'pure')
    extra=dict(family=fam,m16=a,L16=l,t=t,B_tie=b,exempt=int(ex),checks=c,
        m_free=min(m,(6-b)*j),active_rows=len(np.unique(np.where(np.arange(n)<76,np.arange(n),np.maximum(76,np.arange(n)&~((1<<t)-1))))) if ex else (n+(1<<t)-1)>>t,
        fixture='dense' if dense else 'projected')
    r=record(tag,ops,x,y,dict(s,**extra))
    print(tag,s['ccx'],s['solver'],s['H'],s['m'],s['L'],len(ops),rss(),time.strftime('%H:%M:%S'),flush=True)
    save('results/loader_'+tag+'.json',r)
    return r
def configs():
    for n in As:
        for j in (5,6):
            for m in (18,22,24,30):
                for t,ex in [(1,False),(1,True),(2,False),(2,True),(3,True)]:
                    yield n,j,m,t,ex,6,0
                for t in (1,2):
                    for b in (3,4,5):yield n,j,m,t,True,b,0
    for n in (1219,1346,1473,1840):
        for j in (5,6):
            for m in (14,16,18,20,22,24):
                for c in (3,9):yield n,j,m,0,False,6,c
def run(which):
    start=time.monotonic();rows=[]
    for args in configs():
        n,j,m,t,ex,b,c=args
        if which=='tie' and c or which=='fuse' and not c:continue
        tag=f'{n}_{j}_m{m}_t{t}_e{int(ex)}_b{b}_c{c}'
        f=Path('results/loader_'+tag+'.json')
        if f.exists():r=json.loads(f.read_text())
        else:r=trial(*args,beam=8 if c==3 else 0)
        rows.append(r)
    if which=='all':csvwrite('bit_tied_compiler_frontier.csv',rows)
    save('results/run_'+which+'.json',dict(peak=check(),n=len(rows),seconds=time.monotonic()-start))
if __name__=='__main__':run(sys.argv[1])



