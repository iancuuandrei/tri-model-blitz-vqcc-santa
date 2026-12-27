"""A signed, in-place polynomial realization by translating centered dyadic cells.
Expands each integer difference in the squarefree polynomial ring mod a power of 2.
No x-addressed operations and no residual inverse table. Count, do not serialize.
"""
from r3_numeric import *
from r2_bound import mc
def plan(tag):
    a=tag[0]=='4';degree=int(tag[2]);cut=2 if a else 0
    w=22 if a else 20;g=1 if a else 2;Q=34 if a else 35
    def F(p,r):
        if a:return n4(p,2*r,degree,cut)[0]>>2
        return 2*p+((poly(p,degree)+512)>>10)-1
    rset=range(4) if a else range(1)
    out=[];total=0
    for j in range(cut,w):
        size=1<<(w-j);width=j+g;mod=1<<width
        work=np.empty((len(rset),size),np.int32)
        # Address u is offset binary in the active high register.
        for start in range(0,size,BS):
            t=np.arange(start,min(start+BS,size),dtype=np.int64)
            child=(t<<j)-(1<<(w-1))+((1<<(j-1)) if j else 0)
            parent=((t|1)<<j)-(1<<(w-1))
            for r in rset:work[r,start:start+len(t)]=(F(child,r)-F(parent,r))&(mod-1)
        original=work.copy()
        pcount=np.bitwise_count(np.arange(size,dtype=np.uint32)).astype(np.int8)
        # Mixed integer differences of address and passenger bits. No quantum coeff bus.
        flat=work.reshape(-1)
        for t in range(int(len(flat)).bit_length()-1):
            b=flat.reshape(-1,2,1<<t)
            b[:,1]-=b[:,0]
            b[:,1]&=mod-1
        # A nonzero integer coefficient is emitted in a signed power-of-two expansion.
        # Dirty ladder MCX(k) controls on the monomial AND lower target bits.
        hist=np.zeros((width,30),np.int64)
        for r in rset:
            for start in range(0,size,BS):
                z=work[r,start:start+BS].astype(np.int64)
                n=pcount[start:start+BS]+r.bit_count()
                for b in range(width):
                    one=(z&1)!=0
                    hist[b]+=np.bincount(n[one],minlength=30)
                    z=(z+((z&3)==3))>>1
        # Invert the transform modulo the physical word to check every coefficient.
        for t in reversed(range(int(len(flat)).bit_length()-1)):
            b=flat.reshape(-1,2,1<<t)
            b[:,1]+=b[:,0];b[:,1]&=mod-1
        assert np.array_equal(work,original)
        # Each signed digit z mod 4 = 3 is -1 with carry to the next bit.
        count=0;direct=0
        for b,hist_b in enumerate(hist):
            for controls,n in enumerate(hist_b):
                if not n:continue
                direct+=int(n)*sum(mc(controls+t,Q) for t in range(width-b))
                # Up to three clean work lines. Optionally factor a shared prefix of controls.
                # clean AND products kept until after the increment then measured for free.
                count+=int(n)*min(k+sum(mc(controls-k+t,Q) for t in range(width-b)) for k in range(1+min(3,max(0,controls-1))))
        out.append(dict(j=j,width=width,monomial_digits=int(hist.sum()),products=count,direct=direct))
        total+=count
        del work,original,b,flat,pcount
    # j=0,1 for A are affine. Start with low two bits minus 2, sign extend negative.
    delta=[int(F(np.array([0]),r)[0]) for r in rset]
    assert len(set(delta))==1 and delta[0] in (-1,0)
    final=sum(mc(t,Q) for t in range(w+g)) if delta[0]==-1 else 0
    # B drops a known sign extension after this decrement; A appends r unchanged.
    stats=Counter()
    for start in range(-(1<<(w-1)),1<<(w-1),BS):
        P=np.arange(start,min(start+BS,1<<(w-1)),dtype=np.int64)
        for r in rset:
            y=F(P,r)
            assert np.all(np.diff(y)>=1)
            ranges(stats,step=np.diff(y))
            if start>-(1<<(w-1)):
                gap=int(y[0]-F(P[:1]-1,r)[0]);assert gap>=1
                stats['step_max']=max(stats['step_max'],gap)
    assert stats['step_max']<=1<<g
    return dict(model=tag,Q=Q,controls_free=Q-(30+g),rows=out,price=2*(total+final),final=final,step=stats,peak=peak())
if __name__=='__main__':
    d={}
    for tag in ('4p6L2','4p3L2','6p4','6p3'):
        d[tag]=plan(tag)
        print(tag,{k:v for k,v in d[tag].items() if k!='rows'},flush=True)
        Path('r3_ladder.json').write_text(json.dumps(d,indent=2)+'\n')