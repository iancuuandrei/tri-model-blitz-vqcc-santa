# SPDX-License-Identifier: Apache-2.0
"""A shared monic (denominator, cofactor) interface to S3, no original L on decode.
All arithmetic in this file is on words. The binary pad transition is charged separately."""
from core import *
from lifting import convergents,series,rational
from direct import special
from bridge import padding,rebase
import importlib.util
def member(tag):
    spec=importlib.util.spec_from_file_location('member_'+tag,ROOT/tag/'check.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
front=member('astra_lift')
s3=member('astra_s3')
eq=s3.eq
def encode_generator(l):
    lam,beta=l[-1],l[-2]
    d=mul(l[1::2],I[lam])
    q=(mul(l[::2],lam)^mul(l[1::2],beta))
    assert not q[-1].any()
    n=front.flip(d,q[:-1])
    return series(n[::-1],d[::-1],34)
def recover(s,lam,beta,f):
    """No L, pivot history, cofactor, leading chart or sample mask is passed in."""
    l=np.full((36,len(lam)),-1,np.int32)
    for ids,n,d,paux,q in convergents(s,17):
        assert len(d)==18 and len(q)==17
        a=d[::-1];b=mul(a,beta[ids])
        b[:-1]^=mul(q[::-1],I[lam[ids]])
        l[:,ids]=stress.flat(b,mul(a,lam[ids]))
    assert (l>=0).all()
    return l,s3.bezout(l,f)
def decode_block(d,n):
    l=S[d];u=S[n];lam,beta=l[-1],l[-2]
    s=encode_generator(l)
    dual,missing=s3.getdual(l)
    eq(s,s3.series(l[1::2],dual[1::2],34))
    h,y=s3.entry(l,u)
    a=l[1:35:2].copy();b=l[:34:2].copy();b[0]^=1
    out=s3.hankel(s,np.concatenate((np.stack((a,b)),y)))
    hi=mul(out[0],I[lam]);lo=out[1]^mul(hi,beta);lo[-1]^=I[lam]
    encoded=np.vstack((lo,hi))
    eq(encoded,s)
    recovered,payload=recover(encoded,lam,beta,out[2:])
    eq(recovered,l);eq(payload,y)
    w=s3.pack(recovered,h,out[2:])
    inv=s3.inverse_at_H(recovered)
    eq(s3.back(recovered,w,inv),u)
    rm=s3.mon(l)
    eq(s3.mod(plus(prod(s3.der(l),w),prod(s3.H,u)),rm),np.zeros_like(w))
    return sq(w),missing,s
def checks(src,ref):
    native=ref is not None
    h=[hashlib.sha256() for _ in range(6)]
    def eat(i,*blocks):h[i].update(np.vstack(blocks).T.astype('<u2').tobytes())
    stats=collections.Counter()
    U=poly(p.v.U)
    for i in range(0,len(src),2048):
        sl=slice(i,i+2048)
        x=src[sl].T.astype(np.int32)
        nz,dz=rational(x,35)
        d=dz[::-1];n=nz[::-1]
        da,na,val=rebase(d,n)
        eat(0,d[:-1],n);eat(1,da[:-1],na)
        ka,jump,s=decode_block(da,na)
        eat(2,ka);eat(3,s)
        stats['new_missing']+=pop(jump)
        stats['new_max_gap_sum']=max(stats['new_max_gap_sum'],int(jump.max()))
        if native:
            dx=ref[sl,:36].T.astype(np.int32);nx=ref[sl,36:].T.astype(np.int32)
            kx,oldjump,sx=decode_block(dx,nx)
            eat(4,kx);eat(5,sx)
            stats['native_missing']+=pop(oldjump)
            stats['both_missing']+=pop((jump!=0)&(oldjump!=0))
        for a0 in np.unique(val):
            a=int(a0);ix=val==a
            dk=d[a:,ix];nk=n[a:,ix]
            fa=poly(list(padding(a)))
            if a:
                assert not s3.mod(ka[:,ix],fa).any()
            if native:
                # The physical #76 pair uses a different padding and U. Compare on
                # every true root via polynomial congruences, also check both pads.
                f0=poly(p.pad(35-a));u=dx[-1,ix]
                eq(mul(prod(dk,f0),u),dx[:,ix])
                if a:assert not s3.mod(kx[:,ix],f0).any()
                if a<35:
                    eq(s3.mod(mul(prod(U,prod(nk,f0)),u),prod(dk,f0)),nx[:,ix])
                    eq(s3.mod(prod(U,ka[:,ix]),dk),s3.mod(kx[:,ix],dk))
            if a==35:assert not ka[:,ix].any()
            stats['equal_active_slots']+=(35-a)*pop(ix)
            stats['changed_padding']+=int(tuple(p.pad(35-a))!=padding(a))*pop(ix)
        stats['rows']+=len(val)
        if i==0:print('VERIFIED compact DQ at S3',native,dict(stats),flush=True)
    stats=dict(stats,raw_DN_sha=h[0].hexdigest(),converted_DN_sha=h[1].hexdigest(),
               alternate_output_sha=h[2].hexdigest(),alternate_s_sha=h[3].hexdigest(),
               K76_sha=h[4].hexdigest() if native else None,native_s_sha=h[5].hexdigest() if native else None,
               generator_errors=0,payload_errors=0,modular_errors=0)
    return stats
def main():
    src=np.load(ROOT/'tmp'/'S.npy',allow_pickle=False,mmap_mode='r')
    gold=read(ROOT/'receipts'/'bridge.json')['VERIFIED']
    assert sha(src)==gold['source_hash']
    ref=data()
    fast='--fast' in sys.argv
    if fast:src=np.vstack([src[::101][:1000],src[-14:]])
    directed=np.column_stack([s for _,_,s in special()]+[np.zeros((70,1),np.int32)]).T.astype(np.uint16)
    tests=checks(directed,None)
    full=checks(src,ref)
    print('VERIFIED algebraic cross',full,flush=True)
    if fast:return
    assert tests['rows']==631 and full['rows']==102414
    for v,w in ((tests,gold['directed']),(full,gold['local'])):
        for name in ('raw_DN_sha','converted_DN_sha'):assert v[name]==w[name]
    assert full['K76_sha']==read(ROOT/'astra_s3'/'receipt.json')['VERIFIED']['out_K76']
    assert full['native_missing']==409
    store('cross',dict(VERIFIED=dict(
        scope='Algebra only. The 34 moments and lambda,beta replace L. Recover L by a degree-17 Pade cofactor, then recover both RHS. Checked with two different pads/scales.',
        weighted=102400,historical=14,source_hash=sha(src),native_hash=sha(ref),local=full,directed=tests,
        member_check_sha={t:digest(ROOT/t/'check.py') for t in ('astra_s3','astra_lift')}),
        PROJECTED=dict(front_T=None,S3_T=None,peak_Q=None,HMR=None,new_score=None,net_saving=None,build=False)))
if __name__=='__main__':main()
