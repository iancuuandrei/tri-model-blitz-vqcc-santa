# SPDX-License-Identifier: Apache-2.0
"""Independent linear filter for leading pivots. Characteristic-two cancellation.
Full cross check of raw-series, product and parity formulas for odd gaps.
"""
from transfer import transfer, untape
from stieltjes import *

def product_tape(s,stats):
    M,N=s.shape
    p=s.copy();w=np.zeros_like(p)
    t=np.zeros_like(s);off=np.zeros(N,np.int32)
    for n in range(M):
        ids=np.flatnonzero(off==n)
        if not len(ids):continue
        L=M-n
        for ell,ss in groups(first(p[:L,ids])):
            ix=ids[ss]
            if ell==L:continue
            k=ell+1;h=k+ell
            assert h<=L
            a=p[:L,ix]
            d=recip(a[ell:h]) if ell else I[a[:1]]
            assert d[0].all()
            t[n+ell:n+h,ix]=d
            # x^h (P' + W) = x^ell d + d^2 P.
            b=mul(sq(d[0]),a)
            for i,c in enumerate(d[1:],1):b[2*i:]^=mul(a[:L-2*i],sq(c))
            b[ell:h]^=d
            assert not b[:h].any()
            p[:L-h,ix]=b[h:]^w[:L-h,ix]
            w[:L-h,ix]=a[:L-h]
            off[ix]+=h
            stats['block_'+str(h)]+=len(ix)
    return t,off

def parity_invert(t):
    M,N=t.shape
    s=np.zeros_like(t);off=np.zeros(N,np.int32)
    f=blank(36,N);g=blank(35,N);f[0]=1
    for n in range(M):
        ids=np.flatnonzero(off==n)
        if not len(ids):continue
        a,b=wc(n)
        for ell,ss in groups(first(t[n:,ids])):
            ix=ids[ss];L=M-n
            final=(ell==L)
            h=L if final else 2*ell+1
            lhs=blank(h,len(ix))
            if not final:
                d=t[n+ell:n+h,ix];assert d[0].all()
                lhs[ell:]=recip(d) if ell else I[d]
            A=f[:a,ix]
            c=sq(A);leading=I[c[0]]
            assert leading.all()
            for j in range(h):
                # P[j]=[x^(n+j)]F^2 S. Recover the moment of this parity.
                i=n+j
                target=lhs[j].copy()
                if a>1:
                    target^=plus1(mul(c[1:],s[i-2::-2][:a-1,ix]),0)
                s[i,ix]=mul(leading,target)
            if final:continue
            w=plus(prod(A,d),sh(g[:b,ix],ell+1))
            step=n+h
            r,k=wc(step)
            f[:r,ix]=w;g[:k,ix]=sh(A,ell)
            off[ix]=step
    return s,off

def run(name,fast):
    rows=data6()[COHORTS[name]]
    if name=='weighted' and fast:rows=rows[-256:]
    stats=Counter();hashes=Hs('raw_quotients','moments','degree')
    for pos,u in pieces(rows,4096):
        raw=u[:70]
        t,k=product_tape(raw,stats)
        y,w=transfer(raw,Counter())
        eq(t,y);eq(k,w)
        x,m=parity_invert(t);eq(m,k);eq(x,raw)
        if fast:eq(t,get_tape(raw,Counter()))
        for z,val in zip(hashes.values(),(t,x,m//2)):z.update(canonical_bytes(val))
    h=hexes(hashes)
    if not fast:
        old=read(R9/'receipts'/'stieltjes.json')['VERIFIED']['cohorts'][name]
        for k in ('raw_quotients','moments'):assert h[k]==old['hashes'][k]
        assert stats==old['stats']
        assert h['degree']==read(R9/'receipts'/'lookahead.json')['VERIFIED']['cohorts'][name]['hashes']['support']
    print('VERIFIED',name,len(rows),h['raw_quotients'],flush=True)
    return dict(rows=len(rows),hashes=h,stats=dict(stats),failed=0)
def main():
    check7()
    q='--fast' in sys.argv
    out={name:run(name,q) for name in ('historical','directed','weighted')}
    finish9('parity',dict(cohorts=out,
             scope='Word arithmetic. No look-ahead flags transmitted. Product extractor, projective reference and parity restoration.'),
             dict(ordinary_only_dot_terms_including_current=sum(i//2+1 for i in range(70)),
                missing=['presentation of the consumed moments','coherent long blocks','gates, width and HMR','weighted terminal'],
                gate_T=None,peak_Q=None,HMR=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
