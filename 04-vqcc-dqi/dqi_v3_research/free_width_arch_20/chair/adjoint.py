# SPDX-License-Identifier: Apache-2.0
"""One 12-bit temporary and three products for a masked adjoint pair.
Adapted from the column identities of R15/grid and R15/two_words.
First distribute the shared product to the odd lane. Then extend it
to the even component, use that complete component, and measure once.
No simultaneous storage of the two product outputs.
"""
from controls import *
from pivot import xorprod,payprod,bitpack

def adjoint(s,m,tag,q_wire,V,dst,nf,d,trans):
    assert trans
    high=tag=='high';n=len(V);L=n-1
    rn=max(0,16-m) if high else nr.r_cap(m-1)
    first=max(int(high),L-rn) if nf is not None else n
    assert len(dst)==n+1-2*int(high)
    a,b=q_wire
    def use(i,x):
        if i<first:
            nr.add(s,x,V[i]);return
        if i==L:z=nf
        else:
            (t,),end=forest(s,d,[m-(n-i)])
            z,finish=both_set(s,nf,t)
        s.x(z);nr.cadd(s,z,x,V[i]);s.x(z)
        if i!=L:finish();end()
    def single(a,b,i):
        if i<first:xorprod(s,a,b,V[i]);return
        x=s.alloc(12)
        xorprod(s,a,b,x);use(i,x)
        ms=s.hmr(x);payprod(s,a,b,ms);s.settle(ms)
    if high:
        assert first>=2
        single(b,dst[0],1)
    for i in range(2*int(high),n,2):
        j=i-2*int(high)
        x=s.alloc(12)
        if i+1==n:
            xorprod(s,a,dst[j],x);xorprod(s,b,dst[j+1],x)
            use(i,x);pay_coordinate(s,q_wire,dst,i,high,s.hmr(x))
            break
        # p1=(a+b)y1, p0=a(y0+y1), p2=b(2048 y0+y2).
        nr.add(s,b,a);xorprod(s,a,dst[j+1],x);nr.add(s,b,a)
        use(i+1,x)
        nr.add(s,dst[j+1],dst[j]);xorprod(s,a,dst[j],x);nr.add(s,dst[j+1],dst[j])
        use(i,x)
        pay_coordinate(s,q_wire,dst,i,high,s.hmr(x))
        y,end=nr.hold(s,dst[j:j+3],(2048,0,1))
        single(b,y,i+1);end()

def packed(s,w,reverse):
    return controls(s,w,reverse,conv=partial(through_fast,adjoint=adjoint))

def full_basis():
    # All d, both nf and a basis for the tensor q * target.
    # Check against R15's independent reference plans on the same wires.
    proof=[]
    for m in range(2,18):
        high=m>9
        n=19-m if high else m-1
        length=n+1-2*int(high)
        tag='high' if high else 'full'
        lanes=16*(2 if m!=17 else 1)*24*12*length
        p=np.arange(lanes,dtype=np.int32)
        qi=p%24;yi=p//24%(12*length)
        noise=np.random.default_rng(907+m)
        a=np.zeros((2+n+length,lanes),dtype=np.int32)
        a[qi//12,p]=1<<(qi%12)
        a[2:2+n]=noise.integers(0,4096,(n,lanes),dtype=np.int32)
        a[2+n+yi//12,p]=1<<(yi%12)
        selectors=bitpack(p//(24*12*length))[:5]
        start=pack(a)+selectors
        wires=[list(range(i*12,(i+1)*12)) for i in range(len(a))]
        d=list(range(12*len(a),12*len(a)+4));nf=d[-1]+1 if m!=17 else None
        def trial(fn,regs):
            z=g.ExactGateSim(start,lanes,regs,871)
            def run():fn(z,m,tag,wires[:2],wires[2:2+n],wires[2+n:],nf,d,True)
            run();mid=z.v[:len(start)];t=z.t_count()
            z.cz(0,wires[2][-1],z.one);phase=z.v[0]&z.v[wires[2][-1]]
            run()
            assert z.phase==phase and z.v[:len(start)]==start
            z.check_clean();assert z.hmr_checked_lanes==lanes*z.next_mid
            return mid,dict(T=t,Q=z.peak,signs=z.hmr_checked_lanes)
        x,ref=trial(stack_conv,18)
        y,curr=trial(adjoint,18)
        assert x==y and curr['Q']<=889
        proof.append(dict(m=m,n=n,rows=lanes,ref=ref,current=curr))
    delta=sum(r['ref']['T']-r['current']['T'] for r in proof)
    print('VERIFIED adjoint tensor evaluations',sum(r['rows'] for r in proof),'T saved',delta,flush=True)
    return proof
if __name__=='__main__':
    rows=full_basis()
    ans=study(packed,'--fast' in sys.argv)
    if ans is not None:finish20('adjoint',dict(**ans,basis=rows))
