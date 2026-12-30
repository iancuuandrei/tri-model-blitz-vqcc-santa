"""Form the 12th-row signed remainder using a 21-bit projection and one
temporary AND. The actual division body is emitted and reversed. Construction
of the projection, B(v), retention of B7/B8 and endpoint conversion are numeric.
"""
from bridge12 import tables12,select12
from center import *
def signed_projection():
    c=blank(35,list(range(21))+list(range(22,34)))
    c.tag('SIGN')
    a,b,r=32,33,20
    # r XOR ((B7 XOR B8) AND (r XOR B8))
    c.cx(b,a);c.cx(b,r)
    t=c.alloc()[0];assert t==21
    c.and_compute(a,r,t)
    c.cx(b,a);c.cx(b,r);c.cx(r,t)
    return c,c.rev(c.ops)

def measure(model,limit):
    d0=257+2*v
    base=(1<<27);B=32768
    db=cache()
    lo=np.full(128,1<<30,np.int64);hi=-lo
    for x in batches():
        data=db[x[0]-1:x[-1]]
        p=data['p'].astype(np.int64)^np.maximum(data['k'].astype(np.int64)-7,0)
        j=data['q'].astype(np.int64)-128
        np.minimum.at(lo,j,corr(p));np.maximum.at(hi,j,corr(p))
    lower=np.maximum(64,(base+hi)//(d0<<12))
    upper=np.minimum(127,1+(base+lo)//(d0<<12))
    assert np.all(lower<=upper)
    # Minimum pointwise |B|, hence also the minimum worst case over the allowed centers.
    Q=np.clip((B+(d0>>1))//d0,lower,upper)
    shift=B-Q*d0
    assert np.all((-256<=shift)&(shift<=255))
    assert np.all(np.abs(shift)==np.minimum(abs(B-lower*d0),abs(B-upper*d0)))
    c,rv=body(35);sg,invsg=signed_projection()
    back,th,_=tables12()
    maxratio=0.;peak=0;high=set();overflow=set();word_hash=hashlib.sha256()
    for x in batches(limit):
        data=db[x[0]-1:x[-1]]
        k=data['k'].astype(np.int64);q=data['q'].astype(np.int64);j=q-128
        d=2*q+1;p=data['p'].astype(np.int64)^np.maximum(k-7,0)
        w0=W[(p>>6)+4096]
        # No U register. The fine numerator emits its own carry.
        h=p>>11
        fine=2*(p&2047)+3*w0
        z=fine&4095
        carry=fine>>12
        hsum=h+shift[j]+carry
        R=(hsum<<12)+z
        projection=R&((1<<21)-1)
        assert np.all((R>=-(d<<12))&(R<(d<<12)))
        assert np.array_equal(R,corr(p)+(shift[j]<<12))
        peak=max(peak,int(np.max(abs(R))))
        maxratio=max(maxratio,float(np.max(abs(R)/(d<<12))))
        overflow.update(j[(R<-(1<<20))|(R>=(1<<20))].tolist())
        # Test all gate operations of sign extension and the subsequent 19 rows.
        s=K.Sim(len(x),35,seed=int(x[0])+481)
        s.set_word(range(21),projection)
        s.set_word(range(22,29),j);s.set_word(range(29,32),np.minimum(k,7))
        def stage_b():
            s.set_word([32,33],shift[j]>>7)
        stage_b()
        start=s.q.copy()
        s.run(sg.ops)
        assert np.array_equal(s.get_word(range(22),True),R)
        # Removal and reinsertion of the two supplied coefficient bits is unpriced.
        s.set_word([32,33],0)
        s.run(c.ops)
        code=s.get_word(range(2,22))^((1<<20)-1)
        y=((Q[j]-1+(code>>19))<<19)|(code&524287)
        reference_y,rem=main(q,corr(p))
        assert np.array_equal(reference_y,y) and np.array_equal(s.get_word([0,1]),rem&3)
        assert not s.q[32:].any()
        sig=((y>>18)&127)<<2 | (j&3)
        target=((j>>2)<<1) | (code>>19)
        high.update(np.unique((sig<<7)|target).tolist())
        word_hash.update(pairroute.observable(y,k).astype('<i8').tobytes())
        s.run(rv)
        assert not s.q[32:].any()
        stage_b()
        s.run(invsg)
        assert np.array_equal(s.q,start) and not s.ang.any() and not s.sign.any()
        # Recover H using only the 21-bit projection, v and common threshold.
        small=s.get_word(range(21))
        r_hi=((small>>12)-shift[j])&255
        z2=small&4095
        cc=select12((r_hi<<12)|z2,th)
        h2=(r_hi-cc)&255
        l2=back[(h2<<12)|z2]
        assert (l2>=0).all() and np.array_equal(((h2<<11)+l2),p&524287)
    sigs=len({r>>7 for r in high})
    assert len(high)==sigs
    if limit==N:assert word_hash.hexdigest()==model['phase_word_sha256']
    return dict(checked=limit,wrong_output=0,restore_errors=0,phase_word_sha256=word_hash.hexdigest(),
      equivalent_words=True,peak_abs_R=peak,max_R_ratio=maxratio,endpoint_keys=sigs,conflicts=len(high)-sigs,
      Q_min=int(Q.min()),Q_max=int(Q.max()),B_min=int(shift.min()),B_max=int(shift.max()),B=shift.tolist(),
      two_centers_before_range_clamp=int((((base+hi)//(d0<<12))<1+(base+lo)//(d0<<12)).sum()),
      two_centers=int((lower<upper).sum()),projection_overflows=sorted(overflow),
      sign_gates=sg.toffolis_exp()+sg.toffolis_exp(invsg),body_gates=c.toffolis_exp()+c.toffolis_exp(rv),
      not_priced=['fine output and carry','21-bit projection including the B adder',
                  'B generation and cleanup','endpoint conversion at 35 qubits'])

def run():
    model=read(HERE/'bridge12.json')
    old=W.copy();quick='--quick' in sys.argv
    try:
        W[:]=np.load(HERE/'W12.npy')
        res=measure(model,8192 if quick else N)
        print({k:v for k,v in res.items()if k!='B'},flush=True)
        if not quick:save('fuse.json',res)
    finally:W[:]=old
if __name__=='__main__':run()

