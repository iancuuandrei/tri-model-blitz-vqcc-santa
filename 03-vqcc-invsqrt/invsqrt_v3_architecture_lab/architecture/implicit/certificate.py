"""Independent exact reference, arithmetic, transcript and phase checks."""
from inverse import *
import hashlib

def bounds(a,x):
    return [min(a[0],int(x.min())),max(a[1],int(x.max()))]

def verify():
    hist=np.zeros(8,np.int64)
    ranges={}
    sl=1<<62
    max_ratio=0.
    sol=json.loads((ROOT/'explore.json').read_text())[5]['sol']
    delta=np.array(sol['delta'],dtype=np.int64)
    table=(((np.arange(256)[:,None]>>np.arange(8))&1)@np.pad(delta,(0,7)).reshape(5,8).T).T
    wh=hashlib.sha256()
    for i in range(0,N,65536):
        x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
        k,n,q,d,g=inputx(x)
        assert np.all((8*q)**2<=n) and np.all(n<(8*q+8)**2)
        D,z,a,K,R,T,r,pre,post=first(g,d,True)
        assert np.array_equal(z,2*((32*g)//d)+1)
        assert np.array_equal(a,64*g-z*d)
        assert np.all((-d<=a)&(a<d)) and np.all((-8*d<=R)&(R<8*d))
        for j,y in enumerate(pre):assert np.array_equal(y,wrap(y,max(15-j,10)))
        for j,y in enumerate(post):assert np.array_equal(y,wrap(y,12-j))
        gg,zz,kk,last,ov,err=restore(D,d)
        assert np.array_equal(g,gg) and np.array_equal(z,zz)
        assert np.array_equal(K,kk) and np.array_equal(r,last)
        assert np.array_equal(undo(D,d,zz,last),g)
        assert ((r<0)==((D&1)!=0)).all()
        hist+=np.bincount(ov,minlength=8)
        for key,val in dict(z=z,correction=K,residual_before=a,residual_after=R,
                       tail=T,final_remainder=r,overlap=ov,rounding_error=err,output=D).items():
            ranges[key]=bounds(ranges.get(key,[1<<61,-(1<<61)]),val)
        # Re-evaluate the exact circular phase error in 2^-64 turns.
        w=finish(x,D)
        wh.update(w.astype('<i8').tobytes())
        target,tol=reference(x)
        diff=((w.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)-target).view(np.int64)
        for j in range(5):diff+=table[j,(w>>(8*j))&255]
        slack=tol-np.abs(diff)
        if int(slack.min())<sl:
            sl=int(slack.min());worst=int(x[slack.argmin()])
        max_ratio=max(max_ratio,float((np.abs(diff)/tol).max()))
    assert sl>0 and int(hist.sum())==N
    price=33/4*(.56*math.log2(2**64*33/(math.pi*sl))+5.3)+.25
    out=dict(inputs=N,phase_failures=0,inverse_failures=0,overflows=0,
        min_slack=sl,worst_slack_x=worst,max_error_over_tolerance=max_ratio,
        ranges=ranges,overlap_histogram=hist.tolist(),observable_sha256=wh.hexdigest(),
        angles_delta=sol['delta'],phase_charge=price,other_assumed=987,
        strict_first_budget_at_36=58000/36-987-price)
    print({k:v for k,v in out.items() if k!='angles_delta'})
    (ROOT/'certificate.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':verify()

