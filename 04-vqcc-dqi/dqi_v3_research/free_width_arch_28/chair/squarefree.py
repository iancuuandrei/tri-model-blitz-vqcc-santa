# SPDX-License-Identifier: Apache-2.0
"""Reversed 70-moment orientation. The archived S3 is a word-level oracle.
All weighted and exceptional inputs, including any singular lanes, are retained.
"""
from clip import *
from functools import cache
import gc
@cache
def factors():
    # Compute gains directly from the public quadratic places. Check the
    # product against the interpolation polynomial constructed by the oracle.
    z=np.arange(4096,dtype=np.int32);s=A.sq(z)^z
    M=np.ones_like(z)
    for delta in A.S3_PLACES:M=mul(M,A.sq(s^delta))
    t=np.zeros_like(z)
    for c in A.s3_tables()[1][::-1]:t=mul(t,z)^int(c)
    eq(M,t)
    z70=np.ones_like(z);q35=z70.copy()
    for _ in range(35):
        q35=mul(q35,s^2048);z70=mul(z70,A.sq(z))
    assert M.all() and q35.all() and z70[1:].all()
    gp=mul(z70,I[M]);ga=mul(gp,I[q35])
    return gp,ga
def make_A(x,raw):
    # This is an external input oracle, never an unpaid circuit step.
    a=x.copy()
    for start in range(0,len(x),1024):
        k=slice(start,start+1024)
        d,p=x[k,:36].T.astype(np.int32),x[k,36:].T.astype(np.int32)
        h=A.br.change(A.port.hmatrix(),raw[k].T[::-1].astype(np.int32))
        val=A.br.timesq(p,35)^A.br.prod(h,d)
        assert not val[35:].any()
        a[k,36:]=val[:35].T
    return a
def convert(t,control=False):
    k=t.copy();e=[];cnt=Counter()
    for start in range(0,len(t),2048):
        v=t[start:start+2048].T.astype(np.int32)
        failed,reason,z=A.s3_diagnose_and_convert(v[:36],v[36:],not control)
        if not control:k[start:start+len(failed),36:]=z.T
        cnt.update(reason)
        for i in np.flatnonzero(failed):e.append([start+int(i),reason[i]])
    return k if not control else None,e,dict(cnt)
def incidences(k,oracle,mode,errors):
    cells,count,n,src=oracle
    assert n==len(k)
    factor=factors()[mode]
    bad=np.zeros(n,bool)
    for a,_ in errors:bad[a]=True
    hits=0;bad_roots=0
    for x in range(1,4096):
        w=cells[x,:count[x]]
        if not len(w):continue
        z=int(I[x]);ids=w>>12;amp=(w&4095).astype(np.int32)
        t=k[ids].T.astype(np.int32)
        def val(c):
            v=np.zeros(len(ids),np.int32)
            for a in c[::-1]:v=mul(z,v)^a
            return v
        assert not val(t[:36]).any()
        miss=bad[ids]
        y=mul(factor[z],val(t[36:]))
        # The word oracle places a zero sentinel on failed lanes.
        eq(y[~miss],amp[~miss]);assert not y[miss].any()
        hits+=len(ids);bad_roots+=int(miss.sum())
    assert hits==int(count.sum())
    return dict(incidences=hits,unresolved_incidences=bad_roots,
                checked_incidences=hits-bad_roots,failed_on_regular=0)
def main():
    q='--fast' in sys.argv
    x,raw,oracle,support=witness(q);n=len(x)
    h=first(x[:,:36].T.astype(np.int32))
    w=n-1337
    _,before,bc=convert(x,True)
    sel=np.array([i for i,_ in before],dtype=np.int32)
    assert np.isin(np.flatnonzero(h>=2),sel).all()
    print('VERIFIED direct',bc,'weighted',int((sel<w).sum()),'h>=2',int((h[:w]>=2).sum()),flush=True)
    stats={}
    layers=A.build_padding_family()
    for m,tag in enumerate(('P','A')):
        t=x if m==0 else make_A(x,raw)
        u,dist=padded(t,layers)
        k,errors,reasons=convert(u)
        print('VERIFIED words',tag,n,reasons,errors[:6],flush=True)
        a=incidences(k,oracle,m,errors)
        pm=check(t,u,layers,876)
        stats[tag]=dict(input_sha=sha(t),padded_sha=sha(u),output_sha=sha(k),
             factor_sha=sha(factors()[m].astype(np.uint16)),failures=errors,
             failed_weighted=sum(i<w for i,_ in errors),reasons=reasons,adapter=pm,**a)
        if not m:assert sha(t)==sha(x)
        else:assert stats['P']['failures']==errors
        print('VERIFIED incidence',tag,a,flush=True)
        del t,u,k;gc.collect()
    finish('transfer',dict(rows=n,weighted_rows=w,raw_sha=sha(raw),support_sha=oracle[3],
        direct_reasons=bc,direct_failed_weighted=int((sel<w).sum()),direct_failed_total=len(sel),
        direct_h_at_least_two=int((h[:w]>=2).sum()),histogram=dist,variants=stats),
        scope='Isolated gates for each adapter, S3 and entry relation checked on words. No claim for singular lanes.')
if __name__=='__main__':main()
