# SPDX-License-Identifier: Apache-2.0
"""Independent quotient-domain check for the original #76 S1/S2 pair.
Supports are used only by the independent oracle. The dense phase uses D,N
and public weights only. No executable circuit or gas estimate."""
from pathlib import Path
import math,sys,hashlib
HERE35=Path(__file__).resolve().parents[1]
A32=HERE35.parent/'s3_scalar_01/chair'
assert hashlib.sha256((A32/'front.py').read_bytes()).hexdigest()=='564848adc7d58058c05bd56562cc6a86f843b24cf673769056c1eaf672e80160'
sys.path.insert(0,str(A32))
from front import *
def result(name,data,proj=None):
    if '--fast' in sys.argv:return
    q=HERE35/'receipts'/(name+'.json')
    doc=dict(VERIFIED=data,PROJECTED=dict(build=False,net_saving=None,new_score=None,
        full_T=None,full_Q=None,official_run=False,upload=False,**(proj or {})))
    b=json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)
    if '--replay' in sys.argv:assert read(q)==json.loads(b)
    else:q.write_text(b+'\n',encoding='utf-8')
    print('VERIFIED',name,digest(q),flush=True)
def weights():
    j=np.arange(36,dtype=np.float64)
    off=np.sqrt(j[1:]*(4096-j[1:]))
    v=np.diag(j*(64/math.sqrt(2016*2080)))+np.diag(off,1)+np.diag(off,-1)
    _,vec=np.linalg.eigh(v)
    p=vec[:,-1]**2
    return p/p.sum()
def eval_poly(a,x):
    z=np.zeros_like(x)
    for c in a[::-1]:z=mul(z,x)^c
    return z
def masks():
    # A full random field mask subject to no restriction at nonzero points.
    # Lambda interpolates the effective weights over all 4095 nonzero x.
    rng=np.random.default_rng(0x3500DCBA)
    coeff=rng.integers(0,4096,4095,dtype=F.Z)
    x=np.arange(4096,dtype=F.Z)
    u=np.array(P.build_76_tables()['U_eval'],dtype=F.Z)
    w=mul(x,u)
    assert w[1:].all()
    raw=eval_poly(coeff,x)
    masks=mul(raw,w)
    return coeff,raw,masks,w
def rational(x,res):
    n=x.shape[1];t=x.shape[0]
    D=zeros(1,n);D[0]=1;N=zeros(0,n)
    for i in range(t):
        aux=mul(D,res[i])
        aux[:i]^=mul(N,x[i]);aux[1:]^=N
        d=zeros(i+2,n)
        d[1:]=D;d[:-1]^=mul(D,x[i])
        D,N=d,aux
    return D,N
def check_directed(d,n):
    # All coefficients live; no model input other than D,N.
    # Directly certify the rational remainder where no support is used.
    x=zeros(35,d.shape[1]);x[1]=1;y=x
    for _ in range(12):
        t=zeros(69,d.shape[1]);t[::2]=sq[y]
        y=rem(t,d)[0]
    return np.any(rem(prod(y^x,n),d)[0]!=0,axis=0)
def arrays(fast):
    tape=np.load(old(6)/'tmp/tape.npy',mmap_mode='r',allow_pickle=False)
    rng=np.random.default_rng(0x76D310)
    hist=np.bincount(rng.choice(36,size=102400,p=weights()),minlength=36)
    pos=0
    for k,m in enumerate(hist):
        for p in range(0,int(m),4096):
            b=min(4096,int(m)-p)
            xx=P.EXP[np.stack([rng.choice(4095,size=k,replace=False) for _ in range(b)]).T]
            ee=rng.integers(1,4096,(k,b),dtype=np.int32)
            x=tape[pos:pos+b,:70]
            sl=slice(0,2 if fast else None)
            v=P.moments_batch(xx[:,sl],ee[:,sl])
            eq(x[sl],v)
            yield pos,k,xx[:,sl].astype(F.Z),ee[:,sl].astype(F.Z),v
            pos+=b
    assert pos==102400
def dense(d,n,mask):
    # First 4095 Laurent coefficients of N/D around infinity.
    # Polynomial quotient G in ascending order has coeff 0=0 and
    # coeff 4095-j = moment j. Verify all 4131 product coefficients.
    s=divide(n[::-1],d[::-1],4095)
    z=zeros(4096,d.shape[1]);z[1:]=s[::-1]
    check=prod(z,d)
    check[4096:]^=n;check[1:36]^=n
    assert not check.any()
    dot=np.bitwise_xor.reduce(mul(mask[:,None],s),axis=0)
    return dot,z
def check(fast):
    mask,lam,probe,w=masks()
    h=Counter();stats=Counter();dg=hashlib.sha256();trace=np.array([P.gf_trace12(i) for i in range(4096)],dtype=np.uint8)
    hist={};coll=[];dg2=hashlib.sha256();dcols=[];ncols=[];targets=[]
    for name,i,x in chunks(fast):
        if name=='weighted':continue
        reason,d,n,_,_=P.run_76_batch(x.T.astype(np.int32))
        ok=[j for j,z in enumerate(reason) if not z]
        bad=check_directed(d[:,ok].astype(F.Z),n[:,ok].astype(F.Z))
        assert not bad.any()
        hist[name]=dict(rows=len(reason),s1_dropped=len(x)-len(ok),accepted=len(ok),rational_remainder_failures=int(bad.sum()))
    for pos,k,x,e,v in arrays(fast):
        reasons,d,n,_,_=P.run_76_batch(v.T.astype(np.int32))
        assert not any(reasons)
        size=x.shape[1]
        d=d.astype(F.Z);n=n.astype(F.Z)
        assert np.all(d[-1]) and x.all() and e.all()
        assert np.all(np.diff(np.sort(x,axis=0),axis=0)!=0)
        res=mul(e,w[x])
        tiny,sparse=rational(x,res)
        # Equality of rational functions, including arbitrary padding.
        eq(prod(d,sparse),prod(n,tiny))
        r,pad=rem(d,tiny)
        assert not r.any()
        eq(prod(pad,sparse),n)
        assert not eval_poly(d,x).any()
        dx=zeros(35,size);dx[::2]=d[1::2]
        dp=eval_poly(dx,x)
        assert dp.all()
        eq(eval_poly(n,x),mul(dp,res))
        actual=np.bitwise_xor.reduce(mul(probe[x],e),axis=0)
        expected=np.bitwise_xor.reduce(mul(lam[x],res),axis=0)
        eq(actual,expected)
        dg.update(canon(actual));dg2.update(trace[actual].tobytes())
        if k not in h or not h[k]:
            use=min(size,1 if fast else 5)
            dcols.append(d[:,:use]);ncols.append(n[:,:use]);targets.append(actual[:use])
        stats['phase_ones']+=int(trace[actual].sum())
        stats['unscaled_mismatches']+=int((actual!=np.bitwise_xor.reduce(mul(lam[x],e),axis=0)).sum())
        stats['padded']+=int(k<35)*size
        stats['root_count']+=size*k
        stats['slots']+=size*(35+k)
        stats['rows']+=size;h[k]+=size
        if not (pos%4) and pos%8==0:print('VERIFIED',k,pos,stats['rows'],flush=True)
    D=np.hstack(dcols);N=np.hstack(ncols)
    idx=check_directed(D,N);assert not idx.any()
    t,g=dense(D,N,mask)
    eq(t,np.hstack(targets))
    dg3=sha(g)
    broken=N.copy();broken[0]^=1
    bad=check_directed(D,broken)
    assert bad.any() and not bad.all()
    return dict(weighted=dict(stats),historical_and_directed=hist,weight_histogram={str(k):v for k,v in h.items()},
          mask_sha=sha(mask),public_weight_sha=sha(probe),dot_sha=dg.hexdigest(),parity_sha=dg2.hexdigest(),
          seed=0x3500DCBA,sample_seed=0x76D310,dense_selected=D.shape[1],dense_coeff_sha=dg3,mutated_nondivisible=int(bad.sum()),
          dense_coeff_tests=4131*D.shape[1],rational_failures=0,root_value_failures=0)
if __name__=='__main__':
    quick='--fast' in sys.argv
    doc=check(quick)
    print('VERIFIED',doc)
    result('domain',doc,dict(scope='Word-level identity and dense Laurent control. A direct coefficient calculation is not a gate implementation or a qualified score.'))
