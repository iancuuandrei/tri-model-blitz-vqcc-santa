# SPDX-License-Identifier: Apache-2.0
"""A raw Laurent window, with the whole nullspace retained through the terminal port.
All arrays are classical references. In particular S and S^T are not in-place gates.
"""
from dual_solver17 import *
import importlib.util
def factor():
    p=ROOT10/'neon_factor'/'check.py'
    tag=read(ROOT10/'COUNCIL.json')['neon_factor']
    assert tag['replayed'] and digest(p)==tag['script_sha256']
    spec=importlib.util.spec_from_file_location('dqi_frobenius',p)
    q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
    return q
nf=factor()

def syl(a,b,v):
    return prod(b,v[0::2])^prod(a,v[1::2])
def syl_t(a,b,v):
    w=blank(34,len(v[0]))
    w[::2]=prod(b[::-1],v)[17:34]
    w[1::2]=prod(a[::-1],v)[17:34]
    return w
def apply_pair(a,b,y,u):
    # S J S^T = [[0,H],[H,0]] when S takes the two inputs interleaved.
    w=syl(a,b,syl_t(a,b,np.vstack((y,u)))[::-1])
    return w[17:],w[:17]

def window(D):
    # u_j is the coefficient of X^{-j-1} in 1/D. Start with u_1,..,u_34.
    # From a window starting at r compute one starting at 2r.
    w=blank(34,len(D[0]));w[-1]=I[D[-1]]
    for _ in range(11):
        w=syl_t(D[::2],D[1::2],sq(w))
    return w

def encode_raw(D,P):
    x=ref.sqrt_table[D];a=x[::2];b=x[1::2];p=ref.sqrt_table[P]
    T=mul(p[-1],I[b[-1]]);U=p[:34:2]^mul(b[:17],T);V=p[1:34:2]
    w=window(D)
    sig=w[:33]
    a1=prod(sig,U[::-1])[16:33];b1=prod(sig,V[::-1])[16:33]
    L=blank(35,len(T));L[:34:2]=b1;L[1:34:2]=a1;L[-1]=T
    return dw.apply(D,L),L,w

def reverse_raw(D,K):
    # Does not need the low zero count, the selected branch, or K mod D_true.
    x=ref.sqrt_table[D];a=x[::2];b=x[1::2]
    z=ref.sqrt_table[K[::-1]]
    L=ag.solve(z[:34],x[::-1],34)
    T=z[-1]^plus1(mul(a[1:],L[1:34:2]),0)
    U,V=apply_pair(a,b,L[1:34:2],L[:34:2])
    P=blank(35,len(T));P[:34:2]=sq(U^mul(b[:17],T));P[34]=sq(mul(b[17],T))
    P[1:34:2]=sq(V)
    return P,np.vstack((L,T))

def run(src,quick):
    D=src[:36];P=src[36:71];K0=src[71:]
    b=D.shape[1];r0=first(D);s=r0//2
    K,L,w=encode_raw(D,P)
    P2,L2=reverse_raw(D,K)
    eq(P,P2);eq(L,L2)
    a=ref.sqrt_table[D[::2]];bb=ref.sqrt_table[D[1::2]]
    # The complete (unprojected) matrix action, checked independently.
    expected=ag.solve(nf.frob_S_mod_D(D)[::-1],D[::-1],34)
    eq(expected,w)
    projected=L.copy()
    projected[:34]*=(np.arange(34)[:,None]>=2*s[None,:])
    eq(dw.apply(D,projected),K0)
    for h,idx in groups(r0):
        eq(rem(K[:,idx]^K0[:,idx],D[h:,idx]),blank(35-h,len(D[0,idx])))
    changed=(L!=projected).any(axis=0)
    # Independent freedom of the entire 2s-dimensional nullspace.
    rnd=np.random.default_rng(763010+int(b))
    eps=rnd.integers(0,4096,size=(35,b),dtype=np.int32)
    eps[np.arange(35)[:,None]>=2*s[None,:]]=0
    lift=dw.apply(D,L^eps)
    P3,L3=reverse_raw(D,lift)
    eq(P,P3);eq(L^eps,L3)
    for h,idx in groups(r0):
        eq(rem(K[:,idx]^lift[:,idx],D[h:,idx]),blank(35-h,len(D[0,idx])))
    test=rnd.integers(0,4096,size=(34,b),dtype=np.int32)
    l,r=apply_pair(a,bb,test[:17],test[17:])
    eq(l,nf.bezout_apply_words(bb,a,test[:17]));eq(r,nf.bezout_apply_words(bb,a,test[17:]))
    return K,L,dict(rows=b,shift_positive=pop(s>0),noncanonical=pop(changed),
      changed_K=pop((K!=K0).any(axis=0)),free_prefix_field_coordinates=int(2*sum(s)),failed=0)
def main():
    check7();quick='--fast' in sys.argv
    rows,p=dw.data()
    start=0;report={}
    for name,length in (('historical',14),('directed',664),('weighted',102400)):
        take=512 if quick and name=='weighted' else length
        stat=Counter();hh=Hs('D_Kraw','L_raw','D_Kcanonical')
        for pos in range(start,start+take,2048):
            sl=slice(pos,min(pos+2048,start+take))
            d=rows[sl,:36].T.astype(np.int32);P=p[sl].T.astype(np.int32)
            k=rows[sl,71:].T.astype(np.int32)
            K,L,r=run(np.vstack((d,P,k)),quick);stat.update(r)
            for h,z in zip(hh.values(),(np.vstack((d,K)),L,np.vstack((d,k)))):h.update(canonical_bytes(z))
        start+=length;hs=hexes(hh)
        report[name]=dict(counts=dict(stat),hashes=hs)
        if not quick:assert hs['D_Kcanonical']==read(R9/'receipts'/'dual35.json')['VERIFIED']['cohorts'][name]['hashes']['all_D_K']
        print('VERIFIED',name,dict(stat),flush=True)
    finish10('no_projection',dict(cohorts=report,scope='Raw unprojected Laurent window. Exact physical values at nonzero support and return on words. Random additional kernel offsets.'),
             dict(build=False,new_score=None,net_saving=None,full_Q=None,full_T=None,
              missing=['in-place nonlinear access to the 34 active words','physical traversal and scratch','global tests']))
if __name__=='__main__':main()
