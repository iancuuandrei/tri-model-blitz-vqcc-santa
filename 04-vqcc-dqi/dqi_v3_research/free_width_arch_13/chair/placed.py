# SPDX-License-Identifier: Apache-2.0
"""A fixed quadratic-place coefficient tape made directly from the 70 moments.
The extractor is word arithmetic, not free input to a score. All branches
are replayed from the raw words; the tested gate boundary starts at tape.
"""
from pathlib import Path
import sys
ROOT13=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT13.parent/'free_width_arch_12'/'chair'))
from deferred import *
from exceptional import eval_q,lift
from full_path import no_scratch,powers,trace_masks,scan
from dense_scan import reference
def finish13(k,v,p):
    assert not p['build'] and p['net_saving'] is None and p['new_score'] is None
    if '--fast' in sys.argv:return
    q=ROOT13/'receipts'/(k+'.json')
    doc=dict(VERIFIED=v,PROJECTED=p)
    if '--replay' in sys.argv:assert read(q)==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',k,digest(q),flush=True)

def getbridge():
    path=ROOT12/'max_bridge'/'check.py'
    tag=read(ROOT12/'COUNCIL.json')['max_bridge']
    assert tag['replayed'] and tag['script_sha256']==digest(path)
    spec=importlib.util.spec_from_file_location('dqi_qbridge',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
br=getbridge()

@cache
def hmatrix():
    # Matrix of H = floor(q^35 * sum_i S_i X^(-1-i)).
    a=br.timesq(br.unit(1),35)[:,0]
    h=blank(70,70)
    for i in range(70):h[:70-i,i]=a[i+1:]
    return h
@cache
def initial():return br.splitq(hmatrix(),35)
def ext(u,v):
    a,b=u;x,y=v
    return np.stack((mul(a,x)^mul(2048,mul(b,y)),mul(a,y)^mul(b,x^y)))

def extraction(S,fail=None):
    # F V + q G U = 1. P=F U, W=G V. d=(P mod q)^(-1).
    # q P' = d + d^2 P + q W, W'=P. The high grid carry is b^2 * conjugate(P_i).
    n=S.shape[1];t=blank(70,n)
    P=br.change(initial(),S).reshape(35,2,n).transpose(1,0,2)
    W=np.zeros_like(P)
    active=np.ones(n,bool);ok=active.copy()
    for i in range(35):
        nz=P[:,0].any(axis=0)
        gap=active&~nz&P.any(axis=(0,1))
        if fail is not None:fail[gap]=i+1
        ok[gap]=False;active&=nz
        d=blank(2,n)
        if nz.any():d[:,nz]=mp.reciprocal(P[:,0,nz])
        t[2*i:2*i+2]=d
        if i==34:break
        b=sq(d[1])
        aa=np.vstack((sq(d[0])^mul(b,2048),b))
        Y=ext(aa[:,None,:],P[:,1:])^W[:,:P.shape[1]-1]
        Y[0]^=mul(b,P[0,:-1]^P[1,:-1]);Y[1]^=mul(b,P[1,:-1])
        Y[:,:,~active]=0
        W,P=P,Y
    return t,ok

def synth_word(t):
    n=t.shape[1];F=br.unit(n);G=blank(0,n)
    for i in range(35):
        a,b=t[68-2*i:70-2*i]
        cold=(a|b)==0
        assert (F[-1,cold]==1).all() and not F[:-1,cold].any() and not G[:,cold].any()
        H=br.timesq(G)
        H[:-1]^=mul(a,F);H[1:]^=mul(b,F)
        H[-1,cold]=1;F[-1,cold]=0
        F,G=H,F
    assert eval_q(F).any(axis=0).all()
    return F,G

def recover(d,a):
    # Read only d and a. Compute a/d in the t chart, reconstruct the full H.
    x=br.change(br.basis('jet',36,35),d).reshape(35,2,-1)
    y=br.change(br.basis('jet',35,35),a).reshape(35,2,-1)
    assert x[0].any(axis=0).all()
    u=mp.reciprocal(x[0])
    for i in range(35):
        y[i]=ext(u,y[i])
        if i+1<35:y[i+1:]^=br.emul(x[1:35-i],y[i])
    z=np.bitwise_xor.accumulate(y,axis=0)
    return br.change(br.inverse_basis('input',70),z.reshape(70,-1))

@cache
def factors():
    x=np.arange(4096,dtype=np.int32)
    q=sq(x)^x^2048;assert q.all()
    m=q.copy()
    for _ in range(5):m=sq(m)
    return mul(mul(m,sq(q)),q)

@cache
def factor(x):return int(factors()[x])

def main():
    check7();quick='--fast' in sys.argv
    data,P=dw.data()
    start=0;counts={}
    if not quick:fp=(ROOT13/'tmp'/'placed.bin').open('wb')
    for name in ('historical','directed','weighted'):
        actual=data6()[COHORTS[name]]
        l=len(actual);take=np.arange(l)
        if quick and name=='weighted':take=np.arange(0,l,79)
        ct=Counter();hh=Hs('tape','DP','DK','raw','restored')
        for ix in range(0,len(take),2048):
            sample=take[ix:ix+2048]
            raw=actual[sample,:70].T.astype(np.int32)
            t,ok=extraction(raw)
            ct['rows']+=len(sample);ct['supported']+=pop(ok);ct['rejected']+=pop(~ok)
            t=t[:,ok];s=raw[:,ok]
            if not len(t[0]):continue
            mask=sample[ok]+start
            d,a=synth_word(t);assert d[-1].all();got=recover(d,a);eq(got,s)
            # Original denominator times its new scale.
            dd=data[mask,:36].T.astype(np.int32)
            lam=mul(d[-1],I[dd[-1]]);eq(d,mul(dd,lam))
            pp=mul(P[mask].T,lam)
            H=br.change(hmatrix(),s)
            num=br.timesq(pp,35)^prod(H,d)
            assert not num[35:].any()
            eq(num[:35],a)
            ct['roots']+=int((35-first(d)).sum())
            ct['idle']+=int(first(d).sum())
            _,_,K=word_core(d,a)
            out=np.vstack((d,K));src=np.vstack((d,a))
            for hb,z in zip(hh.values(),(t,src,out,s,got)):hb.update(canonical_bytes(z))
            if not quick:fp.write(np.ascontiguousarray(np.vstack((t,src,K,s[[0,11,45,69]])).T,dtype='<u2').tobytes())
        start+=l
        counts[name]=dict(counts=dict(ct),hashes=hexes(hh))
        print('VERIFIED',name,dict(ct),flush=True)
    if quick:return
    fp.close()
    assert counts['weighted']['counts']['supported']==102400
    assert counts['weighted']['counts']['roots']==3178965
    finish13('placed',dict(cohorts=counts,fixture=digest(ROOT13/'tmp'/'placed.bin'),factor_sha=sha(factors()[None,:]),
                          scope='Word round trip S to tape to d,a to S. Numerator a=Q^35 P mod D. A unit digit at every active clock is required.'),
          dict(build=False,new_score=None,net_saving=None,missing=['physical tape preparation','nonunit digits and exceptional terminal pivots','full monitoring and qualification']))
if __name__=='__main__':main()
