# SPDX-License-Identifier: Apache-2.0
"""The derivative of the companion product gives reciprocal amplitudes
without a branch on the degree. Word computations and independent checks;
the measured circuit right.py stops at (F,G), before these computations.
"""
from right import *
from odd import moments

def indexed(v):
    for k in np.unique(v):
        yield int(k),np.flatnonzero(v==k)

def invert_blocks(t):
    flags,size=marks(t);x=blank(*t.shape)
    at=blank(1,t.shape[1])[0]
    for j in range(34,-1,-1):
        for v,loc in indexed(flags[j]):
            if not v:continue
            e=v-1
            for i in range(e+1):
                for b in (0,1):
                    x[2*(at[loc]+e+i)+b,loc]=t[2*(j-e+i)+b,loc]
            at[loc]+=2*e+1
    eq(at,size)
    return x

def balanced(t):
    # Evaluate all nontrivial blocks in input order. Supply exactly
    # one transition (F,G) -> (qG,F) per trailing zero, whatever m.
    ends,degree=marks(t);n=t.shape[1]
    F=blank(36,n);G=blank(35,n);F[0]=1
    for j in range(35):
        for v,loc in indexed(ends[j]):
            if not v:
                loc=loc[degree[loc]<=j]
                if not len(loc):continue
                a=F[:j+1,loc]
                F[:j+2,loc]=br.timesq(G[:j,loc]);G[:j+1,loc]=a
            else:
                e=v-1;k=j-2*e
                digit=decode(t[2*(j-e):2*(j+1),loc])
                a,b=F[:k+1,loc],G[:k,loc]
                F[:j+2,loc]=br.prod(digit,a)^br.timesq(b,e+1)
                G[:j+1,loc]=br.timesq(a,e)
    return F,G

def unpack_pair(F,G):
    a=first(br.splitq(F,18))//2;b=first(br.splitq(G,17))//2
    a[~F.any(axis=0)]=40;b[~G.any(axis=0)]=40
    h=2*np.minimum(a,b)+(a>b).astype(np.int32)
    assert h.max()<=35
    d=blank(*F.shape);g=blank(*G.shape)
    for count,k in indexed(h):
        l=count//2
        if count%2:
            d[count:,k]=divide_q(G[:,k],l)
            g[count:,k]=divide_q(F[:,k],l+1)
        else:
            d[count:,k]=divide_q(F[:,k],l)
            g[count:,k]=divide_q(G[:,k],l)
    return d,g,h

def restore(F,G):
    d,g,h=unpack_pair(F,G)
    z,deg=strip(d,g);eq(deg,35-h)
    tape=invert_blocks(z)
    D,A,m=reverse_order(tape)
    eq(m,deg);eq(D,d)
    return tape,recover(D,A),D,A,h

def parity_product(F,G):
    # Construct square root of (F G)' by its two parity products.
    a=ref.sqrt_table[F];b=ref.sqrt_table[G]
    c=br.prod(a[1::2],b[::2]);c[:-1]^=br.prod(a[::2],b[1::2])
    eq(sq(c),br.prod(F,G)[1::2])
    return c

def check_words(raw):
    t,spans,m=all_digits(raw)
    F,G=balanced(t)
    recon,source,D,A,h=restore(F,G)
    eq(recon,t);eq(source,raw);eq(h,35-m)
    ext,unit=extraction(raw);eq(t[:,unit],ext[:,unit])
    if unit.any():eq(pair_word(t[:,unit]),np.vstack((F[:,unit],G[:,unit])))
    C=parity_product(F,G)
    # Independent polynomial identity for every actual degree and jump.
    # q W A* = q^35 (D*)' mod D, W=(FG)'.
    W=blank(69,len(h));W[::2]=sq(C)
    left=br.prod(br.timesq(W),A)
    right=blank(*left.shape);der=blank(35,len(h));der[::2]=D[1::2]
    right[:105]=br.timesq(der,35)
    for pad,k in indexed(h):
        if pad==35:continue
        residual=rem((left^right)[:,k],D[pad:,k])
        assert not residual.any()
    return F,G,C,h,t,spans,unit

def evaluate(name,data,keep=False):
    totals=Counter();hist=Counter()
    hashes=Hs('raw','tape','FG','square_root','simple_pair','padding')
    if keep:
        roots=np.empty((len(data),35),np.uint16)
        loc=np.empty((len(data),36),np.uint16)
        loc.fill(0)
    for j in range(0,len(data),2048):
        sl=slice(j,j+2048);raw=data[sl,:70].T.astype(np.int32)
        F,G,C,h,t,spans,unit=check_words(raw)
        bothfg=np.vstack((F,G))
        for key,z in [('raw',raw),('tape',t),('FG',bothfg),('square_root',C),('simple_pair',bothfg[:,unit]),('padding',h[None,:])]:
            hashes[key].update(canonical_bytes(z))
        totals['rows']+=len(h);totals['marked']+=int((35-h).sum())
        totals['with_jump']+=pop(~unit);totals['odd_padding']+=int((h%2).sum())
        hist.update(spans)
        if keep:
            roots[sl]=C.T
            out=F.copy();odd=(h%2)==1
            out[:,odd]=0;out[:35,odd]=G[:,odd];loc[sl]=out.T
    z=dict(counts=dict(totals),hashes=hexes(hashes),active_blocks=dict(hist),
           failed_word_restore=0,failed_square_root=0,failed_reciprocal_relation=0)
    print('VERIFIED',name,dict(totals),flush=True)
    return z,(roots,loc) if keep else None

def at_points(roots,loc,quick):
    cells,counts,n,src=reference(quick);assert len(roots)==len(loc)==n
    seen=0;bad=0;direct_disagree=0
    digest=hashlib.sha256()
    for x in range(1,4096):
        w=cells[x,:counts[x]];ids=w>>12;amp=(w&4095).astype(np.int32)
        def value(poly):
            line=poly[ids]
            v=np.zeros(len(w),np.int32)
            for c in line.T[::-1]:v=mul(v,x)^c
            return v
        den=value(loc);assert not den.any()
        y=mul(M.mul(x,M.mul(x,x)^x^2048),sq(value(roots)))
        eq(y,I[amp]);eq(mul(y,amp),np.ones(len(w),np.int32))
        direct_disagree+=pop(y!=amp);seen+=len(w)
        digest.update(y.astype('<u2').tobytes())
    return dict(incidences=seen,point_count=4095,support_sha=src,reciprocal_sha=digest.hexdigest(),
        failed=bad,wrong_if_used_as_direct=direct_disagree,
        scope='Compare at every originally sampled incidence, using raw amplitudes. Off-support points excluded from this test.')

def main():
    check7();quick='--fast' in sys.argv
    hold=read(ROOT13/'receipts'/'distribution.json')['VERIFIED']
    fresh=np.vstack([moments(np.array(r['roots'],np.int32)[:,None],np.array(r['amplitudes'],np.int32)[:,None]).T for r in hold['examples']])
    reports={}
    for name in ('historical','directed','weighted','long_jumps','holdout'):
        if name=='long_jumps':data=special()
        elif name=='holdout':data=fresh
        else:data=data6()[COHORTS[name]]
        if name=='weighted' and quick:data=data[::79]
        z,extra=evaluate(name,data,name=='weighted');reports[name]=z
        if extra is not None:
            incidence=at_points(*extra,quick)
            assert incidence['incidences']==z['counts']['marked']
            print('VERIFIED',incidence,flush=True)
    if quick:return
    assert sum(x['counts']['rows'] for x in reports.values())==103732
    assert reports['weighted']['counts']['with_jump']==0
    assert reports['directed']['counts']['with_jump']==134
    assert reports['holdout']['counts']['with_jump']==6
    assert incidence['incidences']==3178965
    finish16('reciprocal',dict(cohorts=reports,weighted_points=incidence,
       scope='Word identity only. Tape derived from the input moments. Neither padding nor block lengths enter the inverse.'),
       dict(build=False,new_score=None,net_saving=None,full_T=None,full_Q=None,
        missing=['reversible extraction','crossing odd jumps on gates','inverse of reciprocal amplitude','global circuit and verification']))
if __name__=='__main__':main()
