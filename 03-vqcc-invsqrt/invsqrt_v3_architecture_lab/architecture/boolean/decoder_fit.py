"""Calibrate the reversible nine-digit reinterpretation and verify new intervals."""
from synthesis import *

def fold(x):
    return np.minimum(np.where(x>=0,x,~x),128)
def reenter(D,d,trace=False):
    E=~D
    v=-(D&1)
    for j in range(9):
        a=2*((E>>(j+1))&1)-1
        w=(d+(1<<(7-j)))>>(8-j) if j<8 else d
        v+=a*w
        if trace:
            assert np.array_equal(v>=0,a>0)
            assert np.array_equal(wrap(v,j+3),v)
    return v
def tune(tab=None):
    lower=np.full((129,2),-10000)
    upper=np.full((129,2),10000)
    phase=read(BASE/'domain9.json')['angles_delta']
    lut=(((np.arange(256)[:,None]>>np.arange(8))&1)@np.pad(np.array(phase,dtype=np.int64),(0,7)).reshape(5,8).T).T
    worst=1<<62;ratio=0;h=hashlib.sha256()
    for x in test_batches():
        k,n,q,d,g=inputx(x)
        D,z,a,K,R,T,r,_,_=first9(g,d,True,rule() if tab is None else tab)
        assert np.all((-16*d<=R)&(R<16*d))
        assert not ((z==1)&(R<0)).any()
        assert np.array_equal((~D)>>10,(z>>1)-(R<0))
        v=reenter(D,d,True)
        b=(~D)>>10
        index=fold(b),((~D)>>9)&1
        deviation=2*(a+2*(R<0)*d)-v
        # Need -8 <= chi - deviation <= 7 so rounding to a multiple
        # of 16 recovers the true value from its known bottom bits.
        np.maximum.at(lower,index,deviation-8)
        np.minimum.at(upper,index,deviation+7)
        from model import finish
        w=finish(x,D)
        h.update(w.astype('<i8').tobytes())
        target,tol=reference(x)
        err=((w.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)-target).view(np.int64)
        for t in range(5):err+=lut[t,(w>>(8*t))&255]
        slack=tol-np.abs(err)
        if int(slack.min())<worst:worst=int(slack.min());arg=int(x[slack.argmin()])
        ratio=max(ratio,float((np.abs(err)/tol).max()))
        assert worst>0,(worst,arg)
    print('margin',worst,arg,'conflicts',np.sum(lower>upper),flush=True)
    return lower,upper,dict(min_slack=worst,worst_x=arg,max_error_over_tolerance=ratio,
        inputs=N,phase_failures=0,observable_sha256=h.hexdigest(),delta=phase,
        charge=33/4*(.56*math.log2(2**64*33/(math.pi*worst))+5.3)+.25)

def raw(tab=None):
    # The sign of b affects the small high-digit adjustment.
    lower=np.full((512,2),-10000)
    upper=np.full((512,2),10000)
    for x in test_batches():
        k,n,q,d,g=inputx(x)
        D,z,a,K,R,T,r,_,_=first9(g,d,True,rule() if tab is None else tab)
        v=reenter(D,d,True)
        index=((~D)>>10)&511,((~D)>>9)&1
        deviation=2*(a+2*(R<0)*d)-v
        np.maximum.at(lower,index,deviation-8)
        np.minimum.at(upper,index,deviation+7)
    return lower,upper

if __name__=='__main__':
    lo,hi,phase=tune()
    save('phase.json',phase)
    lo,hi=raw()
    assert np.all(lo<=hi)
    np.savez(HOME/'limits.npz',lo=lo,hi=hi)
    b=wrap(np.arange(512),9)
    for ct in range(3,8):
        chi=((3*(2*b+1)**2+128)>>8)[:,None]+ct*np.where(b[:,None]<0,-1,1)*np.arange(2)
        print(ct,int(np.sum((chi<lo)|(chi>hi))),int(np.max(lo-chi)),int(np.max(chi-hi)))

