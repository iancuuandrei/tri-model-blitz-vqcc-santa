"""One output digit at a time. No word-sized partial sums of d, curvature or cubic.
Only the next carry (0..4) passes between columns in each curved step.
"""
from design import *
from recurrence import KW
from rank import rank
def columns(g,d,mode='binary',trace=False,width_group=1):
    r=g<<6;s=np.zeros_like(g)
    checkpoints=[];digits=[];car=[];mx=0
    for j in range(5,-13,-1):
        a=np.where(r<0,-1,1)
        t=s+(a<<(j+12))
        width=j+17
        if j>=-1:
            m=s>>(j+13)
            neg=(a==1).astype(np.int64)
            # Original row aims to subtract a*(d*2^(j+6)+4m*2^(2j)
            # + (8m+3a)*2^(2j) + a*cubic). Complementation converts subtraction
            # to addition. Each bit is consumed at its own column.
            if j==0:
                # The actual emitted circuit uses the same folded 6-bit law.
                v=a*2*cubic(t,d,5,2)
            else:v=np.zeros_like(r)
            sh=max(0,2*j)
            A=m if j==-1 else m<<2
            B=(m<<1)+a if j==-1 else (m<<3)+3*a
            digit=r&((1<<sh)-1);cr=np.zeros_like(r)
            runs=(width_group[5-j] if isinstance(width_group,list) else
                  [min(width_group,width-i) for i in range(sh,width,width_group)])
            assert sum(runs)==width-sh
            i=sh
            for bits in runs:
                mask=(1<<bits)-1
                x=((r>>i)&mask)^(mask*neg)
                y=((d<<(j+6))>>i)&mask
                low=(A>>(i-sh))&mask
                high=(B>>(i-sh))&mask
                h=(v>>i)&mask
                u=x+y+low+high+h+cr
                digit|=((u&mask)^(mask*neg))<<i
                if i+bits<width:
                    cr=u>>bits
                    if trace:
                        mx=max(mx,int(cr.max()))
                        if mode=='binary':car.append((cr,3))
                        if mode=='flags':
                            for k in range(1,5):car.append(((cr>=k).astype(np.int64),1))
                i+=bits
            r=wrap(digit,width)
            if trace:digits.append((r,width))
        else:
            k=-j-2
            inc=(slope+(1<<(k-1)))>>k if k else slope
            r=wrap(r-a*inc,width)
        if j==-1:
            slope=16*d+((3*(t>>11)+2)>>2)
        if trace:checkpoints.append((r,width))
        s=t
    D=-s-(r>=0)
    if trace:return D,checkpoints,car,slope,mx
    return D

def receipts():
    x=np.arange(1,65537,dtype=np.int64)
    x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
    k,n,q,d,g=inputx(x)
    rows=[]
    for enc in ['binary','flags']:
        D,R,C,m,mx=columns(g,d,enc,True)
        desired,t,ref=solve(g,d,record=True,**KW)
        assert np.array_equal(D,desired)
        for (r,w),(_,target) in zip(R,ref[1:]):assert np.array_equal(r,target)
        pre=[(k,4),(q&127,7),(np.ones_like(k),1),(g,15)]
        end=pre[:-1]+[(D,19)]
        all0=pre+end+R+[(m,14)]
        r=rank(all0+C);rr=rank(pre+end+R+C)
        rows.append(dict(encoding=enc,max_carry=mx,rank=r,minimum=2*r-rank(pre)-rank(end),
                         minimum_without_slope=2*rr-rank(pre)-rank(end),
                         only_forward_with_carries=r+rank(all0)-rank(pre)-rank(end)))
        print(rows[-1],flush=True)
    (HERE/'column_bound.json').write_text(json.dumps(rows,indent=2)+'\n')

def full():
    sizes=[1,3,6]
    for i in range(0,N,65536):
        x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
        k,n,q,d,g=inputx(x)
        ref,t=solve(g,d,**KW)
        for size in sizes:
            val=columns(g,d,width_group=size)
            assert np.array_equal(val,ref)
    (HERE/'column_domain.json').write_text(json.dumps(dict(inputs=N,widths=sizes,D_mismatches=0),indent=2)+'\n')
    print('All inputs match',flush=True)
if __name__=='__main__':receipts();full()

