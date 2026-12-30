"""Domain check on exact integer arithmetic, and conditional GF(2) lower bounds."""
from design import *
from rank import rank
from recurrence import KW,chosen
def witness():
    x=np.arange(1,65537,dtype=np.int64)
    x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
    k,n,q,d,g=inputx(x)
    D,t,rows=solve(g,d,record=True,**KW)
    assert not t.any()
    base=[(k,4),(q&127,7),(np.ones_like(k),1)]
    pre=base+[(g,15)];end=base+[(D,19)]
    mid=[];partial=[];mixed=[];before_cube=[]
    for i,((s,r),(_,rr)) in enumerate(zip(rows,rows[1:])):
        j=5-i;width=j+17
        mid.append((rr,width))
        sign=np.where(r>=0,1,-1)
        if i<7:
            m=s>>(j+13)
            lin=r-sign*d*(1<<(j+6))
            partial.append((lin,width))
            if j==0:
                before_cube=[(lin-3*(4*m*sign+1),width)]
            # Exposed intermediate value in the two-operand realization.
            if i==0: mixed.append((lin,width))
            elif j>=0:
                mixed.append((lin-sign*(((8*m+3*sign)%(1<<(6-j)))<<(2*j)),width))
            else:mixed.append((lin-sign*(m%16)*2,width))
    z=rows[7][0]//2048
    slope=[(d*16+((3*z+2)>>2),14)]
    rin,rout=rank(pre),rank(end)
    outside=987+chosen['sol']['charge']
    def floor(extra):
        r=rank(pre+end+mid+extra);lb=2*r-rin-rout
        return dict(union_rank=r,forward_min=r-rin,reverse_min=r-rout,lower=lb,score_floor=36*(outside+lb))
    core=slope+before_cube
    result=dict(sample=len(x),unique_x=int(len(np.unique(x))),seed=42,first=512,
        pre=rin,end=rout,strict_limit=58000/36-outside,
        raw=floor([]),plus_frozen_slope=floor(slope),
        plus_pre_cube=floor(core),split=floor(core+partial),mixed=floor(core+mixed),
        one_extra_mixed=[floor(core+[a]) for a in mixed],
        note='Same clean Q36 endpoints. Assumes specified columns are exposed in both directions. Other costs and phase fixed.')
    print('conditional lower bounds',result,flush=True)
    (HERE/'certificate.json').write_text(json.dumps(result,indent=2)+'\n')

def full():
    margin=2**62;worst=0;worstratio=0
    lim=[N,-N];ext=[N,-N];rmin=N;rmax=-N;hi=0
    delta=np.array(chosen['sol']['delta'],np.int64)
    lut=(((np.arange(256)[:,None]>>np.arange(8))&1)@np.pad(delta,(0,7)).reshape(5,8).T).T
    for i in range(0,N,65536):
        x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
        k,n,q,d,g=inputx(x)
        D,t,rows=solve(g,d,record=True,**KW)
        assert not t.any()
        Z=(rows[7][0]//2048+127)//2
        lim=[min(lim[0],int(Z.min())),max(lim[1],int(Z.max()))]
        assert np.all((Z>=31)&(Z<=95))
        slope=16*d+((3*(2*Z-127)+2)>>2)
        assert np.array_equal(slope,(64*q+3*Z-158)>>1)
        ext=[min(ext[0],int(slope.min())),max(ext[1],int(slope.max()))]
        rmin=min(rmin,int(D.min()));rmax=max(rmax,int(D.max()))
        P=second(D,d);U=(2*P+1)^np.array([0,1,3])[np.maximum(0,k-7)]
        y,r=main(q,U)
        assert np.all((U>=-(1<<19))&(U<1<<19)&(y>=1<<25)&(y<1<<26))
        retrieved=(r^(y>>7)^(y>>6)^(q>>5)^(q>>1)^(((y>>6)^(y>>5))&(q^(q>>1))))&1
        assert np.array_equal(retrieved,U&1) and np.array_equal(retrieved,(k<8).astype(np.int64))
        w=observable(y,k)
        target,tol=reference(x)
        z=((w.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)-target).view(np.int64)
        for j in range(5):z+=lut[j,(w>>(8*j))&255]
        slack=tol-np.abs(z)
        assert slack.min()>0
        if slack.min()<margin:margin=int(slack.min());worst=int(x[slack.argmin()])
        worstratio=max(worstratio,float(np.max(abs(z)/tol)))
        hi+=int(np.sum(k>=8))
    assert margin==chosen['sol']['min_slack']
    report=dict(inputs=N,phase_errors=0,range_errors=0,scale_flag_errors=0,
        wrap_errors=0,Z_range=lim,slope_range=ext,D_range=[rmin,rmax],scale_ge_8=hi,
        min_slack=margin,min_slack_x=worst,max_ratio=worstratio)
    print(report,flush=True)
    (HERE/'numeric.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':witness();full()

