# SPDX-License-Identifier: Apache-2.0
"""Independent projective ordinary and odd-block transfer for the fixed 70 words.
Leading quotient and inverse use no floating arithmetic. Only a word reference.
"""
from stieltjes import *

def transfer(raw,stats):
    M,N=raw.shape
    # Residual R=u/v. Truncate only after the actual quotient is applied.
    u=raw.copy();v=np.zeros_like(u);v[0]=1
    t=np.zeros_like(u);off=np.zeros(N,np.int32)
    for n in range(M):
        ids=np.flatnonzero(off==n)
        if not len(ids):continue
        L=M-n
        for ell,ss in groups(first(u[:L,ids])):
            ix=ids[ss]
            if ell==L:continue
            k=ell+1;b=L-ell;h=2*ell+1;assert h<=L
            a=u[ell:L,ix]
            z=v[:b,ix]
            assert a[0].all() and z[0].all()
            d=ag.solve(z[:k],a[:k],k) if ell else mul(z[:1],I[a[0]])
            assert d[0].all()
            t[n+ell:n+h,ix]=d
            for i,c in enumerate(d):z[i:]^=mul(a[:b-i],c)
            assert not z[:k].any()
            u[:L-h,ix]=z[k:];v[:L-h,ix]=a[:L-h]
            off[ix]+=h
            stats['block_'+str(h)]+=len(ix)
    assert not (off&1).any()
    return t,off

def untape(t,steps):
    # Inverse via convergents from the last block toward the first.
    M,N=t.shape
    u=np.zeros_like(t);v=np.zeros_like(t);v[0]=1
    # The experiment keeps a recomputed list only to group work on the CPU.
    # No external block labels are supplied.
    off=np.zeros(N,np.int32)
    col=[]
    for n in range(M):
        ids=np.flatnonzero(off==n)
        if not len(ids):continue
        for ell,ss in groups(first(t[n:,ids])):
            ix=ids[ss]
            if ell==M-n:continue
            assert n+2*ell<M
            off[ix]+=2*ell+1
            col.append((n,ell,ix))
    eq(steps,off)
    for n,ell,ix in reversed(col):
        # R = x^ell v / (d v + x^(ell+1)u).
        old=v[:,ix]
        k=M-n;d=t[n+ell:n+2*ell+1,ix]
        z=mul(old[:k],d[0])
        for a in range(1,len(d)):z[a:]^=mul(old[:k-a],d[a])
        z[ell+1:]^=u[:k-ell-1,ix]
        v[:k,ix]=z
        u[:ell,ix]=0
        u[ell:k,ix]=old[:k-ell]
    return ag.solve(u,v,M)
def main():
    check7()
    q='--fast' in sys.argv
    out={}
    for name in ('historical','directed','weighted'):
        src=data6()[COHORTS[name]]
        if q and name=='weighted':src=src[-256:]
        stats=Counter();hashes=Hs('raw_quotients','moments','degree')
        for pos,s in pieces(src,4096):
            t,m=transfer(s[:70],stats)
            original=untape(t,m)
            eq(s[:70],original)
            if q:eq(t,get_tape(s[:70],Counter()))
            for z,val in zip(hashes.values(),(t,original,m//2)):z.update(canonical_bytes(val))
        h=hexes(hashes)
        if not q:
            old=read(R9/'receipts'/'stieltjes.json')['VERIFIED']['cohorts'][name]
            for k in ('raw_quotients','moments'):assert h[k]==old['hashes'][k]
            assert stats==old['stats']
            assert h['degree']==read(R9/'receipts'/'lookahead.json')['VERIFIED']['cohorts'][name]['hashes']['support']
        print('VERIFIED',name,len(src),h['raw_quotients'],flush=True)
        out[name]=dict(rows=len(src),stats=dict(stats),hashes=h,failed=0)
    finish9('transfer',dict(cohorts=out,
              scope='Independent rational-pair transfer and inverse over the entire raw series. Physical storage not yet compressed.'),
              dict(missing=['in-place extraction using bounded space','conditional controls and HMR','terminal circuit'],
                gate_T=None,peak_Q=None,HMR=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
