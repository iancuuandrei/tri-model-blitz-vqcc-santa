"""Inverse using only the final code D, the odd divisor d and small residues."""
from packed import *
def decode3(D,d,trace=False,tbl=None):
    E=~D
    b=E>>10
    e=E&1023
    rho=((b&3)*(d&3))&3
    u=2*b+1
    adjustment=16 if tbl is None else 21
    chi=((3*u*u+32)>>6)+adjustment*np.where(u>0,1,-1)*(e>>9)
    # The high product b*d is never required; its residue modulo 4 suffices.
    packed=(2*e+1)*d+128*chi+2048*rho+4096
    W=packed>>13
    v=4*W-rho
    s=(v>=d).astype(np.int64)
    a=2*v-(1+2*s)*d
    z=u+2*s
    # Only two low bits of the correction enter the residue.
    tab=rule() if tbl is None else tbl
    i=np.minimum((np.abs(z)*tab.shape[0])>>8,tab.shape[0]-1)
    j=((a+512)*tab.shape[1])>>10
    k=(d-256)>>4
    low2=(((3*(z&511)**2+64)>>7)+np.sign(z)*(tab[i,j,k]&3))&3
    total=low2+(((d>>6)+1)>>1)
    for l in range(8):
        addend=(d<<(l-6)) if l>=6 else ((d+(1<<(5-l)))>>(6-l))
        total+=((E>>(l+1))&1)*(addend&3)
    mid=(-total)&3
    if trace:return s,mid,(u,rho,chi,packed,W,v,a,z,low2)
    return s,mid
def audit():
    hist=np.zeros(8,np.int64); low=1<<62;high=-(1<<62);limits=[]
    for i in range(0,N,65536):
        x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
        _,_,_,d,g=inputx(x)
        D,z,a,K,R,T,r,_,_=first9(g,d,True)
        s,mid,registers=decode3(D,d,True)
        u,rho,chi,packed,W,v,ar,zr,low2=registers
        E=~D;b=E>>10
        err=8192*g-(2*E+1)*d-128*chi
        low=min(low,int(err.min()));high=max(high,int(err.max()))
        assert np.array_equal(((b*d)>>2)+W,g)
        assert np.array_equal(R<0,s)
        assert np.array_equal(mid,(r>>1)&3)
        assert np.array_equal(z,zr) and np.array_equal(a,ar)
        assert np.array_equal(low2,(K>>1)&3)
        # Reconstruct the start of the actual adjoint using only D and d.
        last=4*((D&1)*-2)+2*mid+((d>>6)&1)
        assert np.array_equal(last,r)
        initial=unroll(D,d,zr,last)
        assert np.array_equal(initial,R)
        assert np.array_equal(undo_head(zr,ar,d),g)
        hist+=np.bincount(4*s+mid,minlength=8)
        if not limits:limits=[[1<<61,-(1<<61)] for _ in registers]
        for pair,t in zip(limits,registers):
            pair[:]=min(pair[0],int(t.min())),max(pair[1],int(t.max()))
    data=dict(inputs=N,mismatches=0,min_error=low,max_error=high,
        half_step=4096,nearest_margin=4096-max(-low,high),aux_histogram=hist.tolist(),
        limits=dict(zip(['u','rho','chi','packed','W','v','a','z','K_half_mod4'],limits)))
    assert data['nearest_margin']>0
    print(data)
    (ROOT/'decoder.json').write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':audit()

