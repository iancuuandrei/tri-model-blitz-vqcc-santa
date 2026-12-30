# SPDX-License-Identifier: Apache-2.0
"""Test each strict high-prefix substitution used by the winning price paths.
The high correction is produced once, on a separate target. No quotient oracle,
interpolation-debt erasure, or panel schedule is claimed here.
"""
from basis33 import *
def selected():
    models=read(HERE/'receipts/combined.json')['PROJECTED']['models']
    spans=set()
    for entry in models.values():
        n=17
        for k in entry['prefix_partition']:
            for i in range(1,k+1):
                m=n-i;h=k-i
                if h<4:continue
                for l in (min(m,2*h),min(m,k-1)):
                    if fee(m,h,l)<42*(l+int(l!=m)+2*h):spans.add((m,h,l))
            n-=k
        assert n==0
    return sorted(spans)
def fee(m,h,l):
    gap=l-h
    return 95*h+120+42*(gap+1 if l==m else (1 if gap==0 else gap+2))
def verify(m,h,l):
    dim=12*(m+4);n,src=vector(dim)
    # All coefficient pairs plus the weighted tape as direct operands.
    # Projection tests use the given taps. No values are selected by pivot.
    if '--fast' not in sys.argv:
        x=np.load(old(6)/'tmp/tape.npy',mmap_mode='r',allow_pickle=False)
        extra=model.pack(x[:102400,:m+4].T)
        src=[a^(b<<n) for a,b in zip(src,extra,strict=True)]
    count=n+(0 if '--fast' in sys.argv else 102400)
    pad=[src[(k*7+4)%dim]^src[(7*k+3)%dim] for k in range(865-dim)]
    s=g.ExactGateSim(src+pad,count,0,865);fast30.enter(s)
    w=[list(range(i,i+12)) for i in range(0,852,12)]
    q1,q0,b0,b1=w[:4];x=w[4:4+m];r=w[m+4:m+4+l]
    y0=w[m+4+l:m+4+l+h];y1=w[m+4+l+h:m+4+l+2*h]
    a=[q1,q0]+r[:h];c=[w[-2]]+x[:h];Y=[y0[::-1]+[b0],y1[::-1]+[b1]]
    top=w[-1]
    before=s.v.copy()
    # Fan the already charged top product, while q0 is an independent tap.
    j.ag.spread(s,q1,x[0],[top]+r[:h][::-1],[1,*layout(h)[4]])
    common(s,a,c,Y)
    d=l-h
    if not d:
        assert l<m
        xorprod(s,q1,x[h],r[h-1])
    else:
        sub=x[h:min(m,l+1)]
        for t,weights in enumerate(j.table(len(sub)+1)):
            z,end=j.hold(s,sub,j.powrow(t,len(sub))[::-1])
            axpy(s,q1,q0,t)
            j.ag.spread(s,q0,z,r[h-1:][::-1],weights[-(d+1):])
            axpy(s,q1,q0,t);end()
    used=s.t_count();assert used==fee(m,h,l)+42
    # Undo using only the defining polynomial coefficients.
    xorprod(s,q1,x[0],top)
    for i in range(l):
        xorprod(s,q0,x[i],r[i])
        if i+1<m:xorprod(s,q1,x[i+1],r[i])
    for z,b in zip((y0,y1),(b0,b1)):
        for i in range(h):xorprod(s,x[i],b,z[i])
    assert s.v==before and not s.phase and s.next_mid==0 and s.peak==s.live==865
    fast30.leave(s)
    return dict(shape=[m,h,l],basis_checks=n,extra_probes=count-n,peak_Q=s.peak,
          measured_T=used,retained_top_product_T=42,nominal_contraction_T=used-42,
          HMR=0,failed_values=0,failed_phases=0)
if __name__=='__main__':
    shapes=selected();print('VERIFIED shapes',shapes,flush=True)
    records=[verify(*shape) for shape in shapes]
    alln=sum(a['basis_checks'] for a in records)
    print('VERIFIED prefix',len(shapes),alln,flush=True)
    write_result('prefix',dict(dimension_triples=len(shapes),basis_entries=alln,records=records),
      scope='Quadratic local product blocks with independent tap inputs. No assembled moving-frame costs or phases are credited.')
