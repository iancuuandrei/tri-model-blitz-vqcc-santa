# SPDX-License-Identifier: Apache-2.0
"""Terminal map using one weighted reciprocal in the locator algebra.
A lifted polynomial with modulus FA is called D. Its derivative is fixed
in the two calls. The original scaling remains on D. The core is involutive.
This is a word reference. No low-width Euclidean inverter is assumed.
"""
from local6 import *
from astra_exit import check as end
F=end.F

def audit_padding():
    x=np.arange(1,4096,dtype=np.int32)
    for k,f in enumerate(F):
        v=x*0
        for c in f[::-1]:v=mul(x,v)^c
        assert v.all() and len(f)==36-k and f[-1,0]==1
        assert (f[0,0]==0)==(k%2==0)
        if k>=2:
            q,r=stress.divide(F[k-2],f)
            assert len(q)==3 and not r.any()
    return len(x)*len(F)

def detect(D):
    # A has exactly k nonzero rational roots. Only the even pad contains
    # zero. Along each parity the public F form a divisibility chain.
    k=np.where(D[0]!=0,35,34)
    for top in (35,34):
        pending=np.flatnonzero(k==top)
        for t in range(top-2,-1,-2):
            if not len(pending):break
            _,r=stress.divide(D[:,pending],F[t])
            pending=pending[~r.any(axis=0)]
            k[pending]=t
    return k

def reciprocal(A,D,Q):
    # W= D' Q mod A. Return W^{-1} mod A. A, W are not assumed monic.
    k=len(Q)
    if not k:return Q.copy()
    W=divide_one(prod(lift(D[1::2]),Q),A)[1]
    result=blank(k,A.shape[1])
    # The standard two-row quotient recurrence returns F*A/g and
    # F*g/W (mod A in the second coordinate after division by F).
    for ix,g,U,V in end.transpose(A,W,F[k]):
        assert len(g)==1 and g[0].all()
        eq(mul(U,g[0]),D[:,ix])
        v,padrem=stress.divide(V,F[k]);assert not padrem.any()
        result[:,ix]=mul(v,I[g[0]])
    one=divide_one(prod(W,result),A)[1] if k>=2 else prod(W,result)
    assert (one[0]==1).all() and not one[1:].any()
    return result

def emit(z):
    out=blank(71,z.shape[1])
    for k,sub in groups(degree_code(z[1:])):
        a,b,e=ag.decode(z[:,sub],k);assert not e.any()
        A=a[::-1];D=prod(F[k],A)
        Y=reciprocal(A,D,b[::-1])
        out[:36,sub]=D
        if k:out[36:,sub]=prod(F[k],Y)
    return out

def recover(out):
    z=blank(71,out.shape[1])
    for k,sub in groups(detect(out[:36])):
        D,K=out[:36,sub],out[36:,sub]
        A,ar=stress.divide(D,F[k])
        Y,yr=stress.divide(K,F[k])
        assert not ar.any() and not yr.any()
        B=reciprocal(A,D,Y)
        z[:2*k+1,sub]=ag.encode(A[::-1],B[::-1],B[:0])
    return z

def main():
    fast='--fast' in sys.argv
    pads=audit_padding()
    source=read(HERE6/'astra_exit'/'receipt.json')['VERIFIED']
    out={};native=hashlib.sha256()
    for name in ('weighted','historical','directed'):
        stats=collections.Counter();tags=Hs('raw','D_K','carrier_without_U','gauge_normal')
        for pos,v in batches6(name,4096 if not fast else 512):
            z,k=end.finish_raw(v)
            y=emit(z)
            eq(y[35],z[0]);eq(k,detect(y[:36]))
            eq(z,recover(y))
            D=mul(y[:36],I[y[35]])
            pk=stress.divide(prod(end.P2,y[36:]),D)[1]
            if name!='directed':
                native.update(canonical_bytes(stress.divide(prod(end.U,pk),D)[1]))
            for h,a in zip(tags.values(),(z,y,pk,ag.unscale(z))):h.update(canonical_bytes(a))
            stats['rows']+=len(k);stats['empty']+=pop(k==0)
            stats['padded']+=pop(k<35);stats['full_degree']+=pop(k==35)
            if fast:break
        hs=hexes(tags)
        if not fast:
            for field in ('raw','carrier_without_U','gauge_normal'):
                assert hs[field]==source['cohorts'][name]['sha256'][field],(name,field)
        out[name]=dict(**stats,hashes=hs,failed=0)
        print('VERIFIED',name,stats,flush=True)
    if fast:return
    assert native.hexdigest()==source['native_K76_sha']
    done6('involution',dict(cohorts=out,pad_root_evaluations=pads,native_checks=102414,
         native_K76_sha=native.hexdigest(),scope='Reversible logical map (A,B) to (D,K) and back. K is the interpolant of w, zero on the padding. Original carrier reconstructed using public U and P², for validation only.'),
         dict(Q=None,gate_T=None,HMR=None,new_score=None,net_saving=None,build=False,
          missing=['Oblivious weighted reciprocal and selector','Mask change for w','Cost and width of all gate paths']))
if __name__=='__main__':main()
