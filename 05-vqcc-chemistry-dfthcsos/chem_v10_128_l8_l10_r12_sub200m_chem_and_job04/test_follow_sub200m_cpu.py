# SPDX-License-Identifier: Apache-2.0
"""Native NumPy CPU-only checks. No CUDA runtime or torch import."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from follow_sub200m_gpu import *
import tempfile,psutil
def check(q,profiles):
    report=audit(q,profiles)
    for k,(r,masks) in profiles.items():
        z=q[:,5*k:5*k+5]^q[:,5*k-5:5*k]
        for start in range(0,len(q),16):
            bank=z[start:start+16].copy()
            for bit in (1,2,4,8):
                ix=np.flatnonzero(np.arange(len(bank))&bit)
                bank[ix]^=bank[ix^bit]
            for a in masks:
                if a<len(bank):assert not bank[a].any()
        mix=z^z[np.arange(len(z))%16]^z[np.arange(len(z))//16*16]^z[0]
        rows=np.unpackbits(mix,axis=1)
        n=0
        for i in range(rows.shape[1]):
            take=np.flatnonzero(rows[n:,i])
            if not len(take):continue
            j=take[0]+n
            rows[[n,j]]=rows[[j,n]]
            rows[n+1:]^=rows[n+1:,i,None]*rows[n]
            n+=1
        assert n==report[k]['rank']<=r
    return report

def test():
    rng=np.random.default_rng(128)
    p=parse_profile('{"14":[12,12],"9":[16,10],"8":[14,8],"1":[20,[1,5,12,15]]}',None,None,None)
    logs=[]
    for n in (1,15,16,17,76,1473,1501,1588,1714):
        x=rng.uniform(-32,31,(n,75))
        c=rng.integers(2,size=((n+15)//16,5),dtype='u1')[np.arange(n)//16]
        x+=64*np.tile(c.astype(float),(1,15))
        m=rng.random(x.shape)
        q=project(x,words(x,c),m,p)
        assert np.array_equal(carrier(q),np.tile(c,(1,15)))
        logs.append(dict(n=n,ranks=check(q,p)))
        ds={k:depths(r,m[:,5*k:5*k+5]) for k,(r,_) in p.items()}
        assert soft_parity(q.astype(float),p,ds)==0.
        q[0,5]^=1
        if n>1:assert soft_parity(q.astype(float),p,ds)>0.
    single={1:(20,tuple(range(1,16)))}
    q=np.zeros((17,75),'u1')
    q[:,5:10]=rng.integers(0,32,(17,5))
    check(project(q.astype(float),q,np.ones_like(q,float),single),single)
    z=np.arange(-128.,129.)
    assert np.array_equal(smooth_bits(z),((z.astype(int)[:,None]>>np.arange(7))&1))
    e=np.array([[0,i] for i in range(1,76)])
    u=rng.normal(size=(84,76))
    u/=np.linalg.norm(u,axis=1)[:,None]
    x=encode(u,e)[0]
    assert np.max(abs(abs(np.sum(decode(x,e)*u,axis=1))-1))<2e-14
    w=rng.normal(0,.01,(2,4,3))
    o=rng.normal(.1,.01,(2,3))
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
        path=Path(d)
        np.save(path/'tree.npy',e)
        q=words(x)
        rows=decode(q.astype(float),e)
        atomic(path/'candidate.npz',W=w,H2_I=o+w.sum(1),tree_edges=e,angle_words=q,brot=7,U=rows[76:].reshape(2,4,76))
        a,_,b,h,_=input_arrays(path/'candidate.npz',path/'tree.npy',{})
        assert np.array_equal(a,q) and np.array_equal(b,w) and np.allclose(h,o)
        atomic(path/'state.npz',w=w,edges=e,carrier=np.zeros((8,5),'u1'),theta=x[76:]*STEP,bits=7,frozen=np.zeros((8,75),bool))
        a,_,b,h,_=input_arrays(path/'state.npz',path/'tree.npy',dict(base=np.diag(np.arange(76.)),d=np.ones(D)))
        assert np.allclose(a[76:],x[76:]) and np.array_equal(w,b) and h.shape==o.shape
        mirror(path,path/'test_copy')
        assert sha(path/'state.npz')==sha(path/'test_copy/state.npz')
    y=factors(rows[76:].reshape(2,4,76),w)
    args=(y,w,rows[:76],np.diag(np.linspace(-.9,1,76)),3.)
    st,res,j,g,l=snap_eval(o,*args,True)
    h=2e-5
    worst=np.zeros(3)
    for d in np.eye(o.size):
        f=snap_eval(o.ravel()+h*d,*args)
        b=snap_eval(o.ravel()-h*d,*args)
        fd=np.array([(f[k]-b[k])/(2*h) for k in ('e1','gap','lambda_eff')])
        exact=np.array([1000*d@j@res/np.linalg.norm(res),d@g,d@l])
        worst=np.maximum(worst,abs(fd-exact))
    assert np.all(worst<[2.e-5,1.e-7,1.e-7]),worst
    assert 'torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']==''
    peak=psutil.Process().memory_info()
    return dict(passed=True,profiles=logs,gradient_max_abs=worst.tolist(),rss=getattr(peak,'peak_wset',peak.rss))
if __name__=='__main__':
    result=test()
    print(json.dumps(result))
    Path(__file__).with_name('smoke.json').write_text(json.dumps(result,indent=2))
