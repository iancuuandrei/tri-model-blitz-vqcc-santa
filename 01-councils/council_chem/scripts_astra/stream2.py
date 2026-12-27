"""Algebraic streaming compiler. Each product can encode two disjoint low positions, with
arbitrary high coefficients. Solve partial fan constraints jointly on the true cumulative chain.
Counts are constructive upper bounds, no KMB or simulator. The actual choice to omit bits
must independently survive the Hamiltonian check."""
from piggy2 import *
def signed(q,e,J,d):
    tags=np.array([3,5,6,9,10,12,17,18][:J])
    a=(np.arange(len(q))>>d)[:,None]
    lab=((a&tags)==tags).astype(int)
    z=q.copy();s=np.zeros((len(q),76),int)
    for k in range(74,-1,-1):
        p,c=e[k]
        u=(q[:,k]*(1-2*(s[:,p]^s[:,c])))%128
        flip=(u>>6)^((u>>5)&1)^lab[:,k%J]
        z[:,k]=u^(flip<<6)
        s[:,p]^=flip
    assert np.max(abs(abs(np.sum(decode(z,e)*decode(q,e),axis=1))-1))<2e-12
    return z,lab
def solve_one(values,need,h):
    # The indicator for each of the two positions is free from the selector.
    # Return true fan decomposition (one bit per source) and the emitted Boolean vectors.
    lines=[(1<<h)-1,((1<<h)-1)<<h]
    outputs=[0]*len(values);fans=[0]*len(values)
    for j in sorted(range(len(values)),key=lambda t:-need[t].bit_count()):
        c=need[j]
        span={}
        for i,v in enumerate(lines):
            a=v&c;x=1<<i
            while a:
                s=a.bit_length()
                if s not in span:
                    span[s]=(a,x);break
                u,y=span[s];a^=u;x^=y
        a=values[j]&c;fan=0
        while a:
            if a.bit_length() not in span:break
            u,y=span[a.bit_length()];a^=u;fan^=y
        if a:
            fan=1<<len(lines);lines.append(values[j])
        v=0
        for i in range(len(lines)):
            if (fan>>i)&1:v^=lines[i]
        assert not ((v^values[j])&c)
        fans[j]=fan;outputs[j]=v
    return lines,fans,outputs
def mux(A,J,q,e,D,sel,verbose=True):
    d={1024:4,512:3,1727:5}[A];L=1<<d;H=math.ceil(A/L)
    q,lab=signed(q[:A],e,J,d)
    allow=D[:A].copy()
    allow[allow==6]=5 # preserve b6 via b5 for these words
    K=math.ceil(75/J)
    out=np.zeros_like(q); prev=np.zeros((A,J),int)
    Dhi=H-1-(H-1).bit_length()
    prep=K*(Dhi+L-3)-(75-J)
    width=sel+7*J+Dhi+d-1
    assert width<=128
    pcount=[];actual=np.arange(A);hi=actual>>d;pos=actual&(L-1)
    for k in range(K):
        start=k*J;m=min(J,75-start);keep=m if k else 0
        goal=np.zeros_like(prev);goal[:,:m]=q[:,start:start+m]
        drop=np.zeros_like(prev);drop[:,:m]=allow[:,start:start+m]
        req=((np.arange(6)>=drop[:,:,None])).reshape(A,J*6).astype(np.uint8)
        delta=(((goal^prev)[:,:,None]>>np.arange(6))&1).reshape(A,J*6).astype(np.uint8)
        # Truth-table replay: high-only correction included explicitly for every used product.
        read=np.zeros((A,J*6),np.uint8)
        paid=0
        for t in range(L//2):
            ix=np.concatenate([np.arange(H)*L+2*t,np.arange(H)*L+2*t+1])
            ok=ix<A
            cols=np.zeros((2*H,J*6),np.uint8);care=np.zeros_like(cols)
            cols[ok]=delta[ix[ok]];care[ok]=req[ix[ok]]
            lines,fans,outputs=solve_one(packed(cols.T),packed(care.T),H)
            paid+=len(lines)-2
            # Verify that a single product per new row suffices. Outside the pair
            # both indicators are zero, so the pure high correction cancels identically.
            z=np.array([[(v>>i)&1 for i in range(H*2)] for v in lines],np.uint8)
            h0=z[:,:H];h1=z[:,H:]
            f0=np.concatenate([h0,h0],axis=1);f1=np.concatenate([h1,h1],axis=1)
            p0=np.r_[np.ones(H,np.uint8),np.zeros(H,np.uint8)]
            check=((f0^(1-p0))&(f1^p0))^(f0&f1)
            assert np.array_equal(check,z)
            fan=np.array([[(v>>i)&1 for i in range(len(lines))] for v in fans],np.uint8)
            data=((check.T@fan.T)&1)
            assert packed(data.T)==outputs
            read[ix[ok]]=data[ok]
        assert not np.any((read^delta)&req)
        dv=np.sum(read.reshape(A,J,6).astype(int)<<np.arange(6),axis=2)
        dv|=(((dv>>5)&1)^((goal>>6)^((goal>>5)&1))^((prev>>6)^((prev>>5)&1)))<<6
        curr=dv^prev
        assert np.array_equal(curr^dv,prev)
        assert not curr[:,m:].any()
        assert np.array_equal((curr[:,:m]>>6)^((curr[:,:m]>>5)&1),lab[:,:m])
        if keep:assert np.array_equal((prev[:,:keep]>>6)^((prev[:,:keep]>>5)&1),lab[:,:keep])
        pcount.append(paid)
        out[:,start:start+m]=curr[:,:m];prev=curr
    assert not np.any((out^q)>>allow) and np.array_equal(out[:76],q[:76])
    total=prep+sum(pcount)
    if verbose:
        print('stream A J width prep products price exact max changed',A,J,width,prep,sum(pcount),total,
              prep+K*J*6*(L//2),np.count_nonzero(out^q),'per',pcount)
        for R,C in ([(13,32)] if A==1727 else [(26,16)] if A==512 else [(10,41),(13,32),(26,16)]):
            th,Q,*_=cell(R,127,C,7,J,show=False)
            print('price @47',R,47*Q*(th+2*total),flush=True)
    return out,total
if __name__=='__main__':
    q,e,w,h=get()
    D=np.vstack([np.zeros((76,75),int),alloc(h,.10)])
    if '--full' in sys.argv:
        M,A,g0=raw()
        for ep in (.0,.02,.1):
            drop=np.vstack([np.zeros((76,75),int),alloc(h,ep)]) if ep else np.zeros_like(q)
            out,c=mux(1727,5,q,e,drop,11)
            print('eps & full raw e2',ep,loss(build(decode(out[76:],e),w),M),flush=True)
    else:
        for A in (1024,512):
            for J in (5,6,7,8):mux(A,J,q,e,D,12)
    peak()
