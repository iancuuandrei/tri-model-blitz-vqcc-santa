# SPDX-License-Identifier: Apache-2.0
"""Six 6-cycles, and at most one 2-cycle. Projected controls must
agree over GF64, but full binary controls are now independent."""
from lifts36 import *
from asymprobe36 import diffrows
from archive36 import ROOT,sha,save,read
import hashlib
def tensor(a,b,w):
    r=0
    for _ in range(1 if F[a]==a and F[b]==b else 3):
        r^=T(a,b,w)
        a,b,w=F[a],F[b],F[w]
    return r
@lru_cache(None)
def bank(n):
    one={(a,b):[T(a,b,w)for w in sub[1:]]for a in sub[1:]for b in sub[1:]}
    out={0}
    for size in range(1,n+1):
        for qs in combinations(one.values(),size):
            for ws in iprod(*qs):
                q=0
                for w in ws:q^=w
                out.add(q)
    if n==3:
        for i in range(1,64):
            for j in range(1,64):
                if (i,j)!=min((i,j),(F[i],F[j]),(F[F[i]],F[F[j]])):continue
                if i in sub and j in sub:continue
                for w in range(1,64):out.add(tensor(i,j,w))
    return out
@lru_cache(None)
def images(n):return np.unique(np.array([image(x)for x in bank(n)],np.uint64))
def mismatch(a,v,b,u,c):
    out=0
    for x,w,y,z in walk(a,v,b,u):
        out^=T(y,c,w)^T(x,c,z)
        c=F[c]
    return out
def diff(v,a):
    columns=[(j,k,x)for j,t in enumerate(a)for k,x in zip(bases_of(t),diffrows(t,v[j]))]
    _,ker=solve([x for i,k,x in columns],0)
    out=[]
    for mask in ker:
        ds=[0]*len(a)
        for i,(ix,z,_) in enumerate(columns):
            if mask>>i&1:ds[ix]^=z
        out.append(ds)
    return out
def planes_for_delta(ds,a,v,q,cols):
    def val(h):
        b,u=decode(h,cols,len(a))
        z=0
        for i,d in enumerate(ds):
            if d:z^=mismatch(a[i],v[i],b[i],u[i],d)
        return image(z)
    y0,q0=q
    t=np.empty(1<<len(q0),np.uint64);t[0]=val(y0)
    for k,j in enumerate(q0):
        m=1<<k
        np.bitwise_xor(t[:m],t[0]^np.uint64(val(y0^j)),out=t[m:m+m])
    return t
def reduce1(vals):
    # Project the test onto the quotient by the linear span of all
    # one-term completions. A nonzero remainder cannot be a solution.
    # This map is linear. Applying it once to the starting plane and
    # each directional plane suffices for the entire Gray walk.
    out=vals.copy()
    for bit,x in smallbasis:
        take=(out>>np.uint64(bit))&np.uint64(1)
        out^=take*np.uint64(x)
    return out
def make_basis():
    d={}
    for x in map(int,images(1)):
        while x:
            k=x.bit_length()-1
            if k not in d:d[k]=x;break
            x^=d[k]
    return sorted(d.items(),reverse=True)
smallbasis=make_basis()
def exact(a,v,q,cols,delta,which,j):
    y=q[0]
    for i,w in enumerate(q[1]):
        if int(j)>>i&1:y^=w
    r=tailval(a,v,q,cols,y)
    b,u=decode(y,cols,len(a))
    ds=[0]*len(a)
    for i,dd in enumerate(delta):
        if which>>i&1:
            for k,entry in enumerate(dd):ds[k]^=entry
    for i,d in enumerate(ds):
        if d:r^=mismatch(a[i],v[i],b[i],u[i],d)
    return r,(b,u,ds)
def test(a,m,counts,fast):
    lim=3-2*m;target=bank(lim)
    for v in top_solutions(a):
        q,cols=cross_solutions(a,v)
        if not q:continue
        counts['systems']+=1
        d=diff(v,a)
        counts['possible']+=1<<(len(q[1])+len(d))
        if not d:counts['rigid']+=1
        vals=propose(a,v,q,cols,counts)
        if lim==1:vals=reduce1(vals)
        mats=[]
        for di in d:
            h=planes_for_delta(di,a,v,q,cols)
            mats.append(reduce1(h)if lim==1 else h)
        for ix in range(1<<len(d)):
            if ix:vals^=mats[(ix&-ix).bit_length()-1]
            which=ix^(ix>>1)
            if ix+1==1<<len(d):
                rawr,_=exact(a,v,q,cols,d,which,len(vals)-1)
                x=image(rawr)
                if lim==1:x=reduce1(np.array([x],np.uint64))[0]
                assert x==vals[-1]
            matched=np.flatnonzero(vals==0)if lim==1 else np.flatnonzero(np.isin(vals,images(lim),kind='sort'))
            counts['tested']+=len(vals);counts['filtered']+=len(matched)
            for j in matched:
                r,coefs=exact(a,v,q,cols,d,which,j)
                if r in target:
                    print('CANDIDATE',a,v,coefs,r,flush=True)
                    raise RuntimeError('independent basis checks required')
        if fast:break
def go_asym():
    sm='--fast'in sys.argv
    stats={};prev=None
    for a,k,m,l,h in sorted(configs(39),key=lambda t:(t[1],t[2],t[3],t[4])):
        if k!=6:continue
        key=f'{k},{m},{l},{h}'
        if prev is not None and prev!=key:print('VERIFIED',prev,stats[prev],flush=True)
        prev=key
        hist=stats.setdefault(key,Counter());hist['families']+=1
        if not sm or hist['families']==1:test(a,m,hist,sm)
    print('VERIFIED',prev,stats[prev],flush=True)
    total=Counter()
    for q in stats.values():
        total.update({key:v for key,v in q.items()if key!='peak_null'})
        total['peak_null']=max(total['peak_null'],q['peak_null'])
    assert total['possible']==total['tested']
    if not sm:assert total['tested']==1250823488
    print('VERIFIED',total,flush=True)
    return dict(rows=stats,counts={k:total[k]for k in ('tested','rigid','systems','filtered')},source=sha(Path(__file__)),
        one_term=len(bank(1)),three_terms=len(bank(3)),quotient_image=len(smallbasis),witnesses=[])
if __name__=='__main__':
    data=go_asym()
    save('asym36',data,scope='Bilinear fourth-power symmetry with simultaneous weights. Six full input orbits with equal nonzero relative traces in each pair and identical orbit length on both sides, plus up to one length-two projection and short fixed-subfield terms, total length at most 39. The actual binary forms need not coincide.')
