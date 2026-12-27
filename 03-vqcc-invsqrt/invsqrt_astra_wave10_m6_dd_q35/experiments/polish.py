# SPDX-License-Identifier: Apache-2.0
"""Search single Walsh changes with an adaptive active set on the complete domain."""
from window import *
from angles import scatter
def polish(m,neg,rule,rule3,L,cb,f2):
    D=Data(m,neg,rule,5,f2,0)
    D.base['main']=rule3
    D.L=L;D.pre=0
    base=derive(m,L,1,cb)
    tests=[]
    for off in range(-9,10):
        H=values(dict(base,bias=base['bias']+off)).astype(np.int32)
        for code in permutations([1,2,3]):
            D.c=sum(x<<(2*i) for i,x in enumerate(code))
            if D.stage(H,255):continue
            e=((D.w[:255].astype(np.uint64)<<28)-D.target[:255]).view(np.int64)
            q=abs(e)/D.tol[:255]
            tests.append((float(q.max()+.5*(q**6).mean()**(1/6)),abs(off),off,D.c))
    seen=set()
    pool=[]
    for merit,_,off,c in sorted(tests):
        if off in seen:continue
        seen.add(off)
        if len(seen)>6:break
        D.c=c
        H=values(dict(base,bias=base['bias']+off)).astype(np.int32)
        if D.stage(H):continue
        v=fit(D.w,D.target,D.tol,threshold=-10**10)
        pool.append((-v,off,c,H,fit.delta))
        print('score',m,neg,rule,rule3,L,off,c,v,flush=True)
    if not pool:return
    score,off,D.c,H,z=min(pool,key=lambda r:r[0])
    def calibrate(H):
        e=((D.w.astype(np.uint64)<<28)-D.target).view(np.int64)
        return D.tol-abs(e+scatter(D.w,z))
    s=[]
    for delta in [-2,0,2]:
        if D.stage(H+delta):
            u=(D.p*2+(H+delta)[(D.p>>(L-1))+len(H)//2])
            bad=(u>=1<<(26-m))|(u< -(1<<(26-m)))
        else:bad=None
        slack=calibrate(H)
        if bad is not None:slack[bad]=-10**16
        lo=np.full(len(H),2**60,dtype=np.int64)
        np.minimum.at(lo,(D.p>>(L-1))+len(H)//2,slack)
        s.append(lo)
    t=np.arange(-len(H)//2,len(H)//2)
    raw=np.full(len(t),base['bias']+off,dtype=np.int64)
    for i,k in base['terms'].items():raw+=k*((np.bitwise_count((t&i).astype(np.uint32))&1).astype(int))
    best=[]
    for i in range(1,len(H)):
        if i.bit_count()>3:continue
        parity=np.bitwise_count((t&i).astype(np.uint32))&1
        for sign,extra in [(1,0),(-1,0),(1,-1),(-1,1)]:
            dx=(raw+sign*parity.astype(int)+extra>>2)-(raw>>2)
            sl=np.where(dx==0,s[1],np.where(dx>0,s[2],s[0]))
            best.append((-int(sl.min()),int(np.maximum(0,25000000-sl).sum()),i,sign,extra))
    code=[0]+[(D.c>>(2*i))&3 for i in range(3)]
    result=-score
    for rank,(_,_,i,sign,extra) in enumerate(sorted(best)[:16]):
        cfg=dict(base,bias=base['bias']+off+extra,terms=base['terms'].copy())
        cfg['terms'][i]=cfg['terms'].get(i,0)+sign
        H=values(cfg).astype(np.int32)
        if D.stage(H):continue
        v=fit(D.w,D.target,D.tol,threshold=result)
        if v>result:
            result=v
            row=dict(D.base,L=L,pre=0,code=code,off=off+extra,cb=cb,term=i,diff=sign,margin=v)
            print('improved',rank,row,flush=True)
            if v>0:
                with open('tmp/polished.ndjson','a') as f:f.write(json.dumps(row)+'\n')
        if result>40000000:break
if __name__=='__main__':
    m=int(sys.argv[1])
    if m==7:
        for j in [(1,0,9,8,6,1),(0,9,9,8,6,2),(1,0,9,7,6,1),(0,9,9,7,6,2)]:polish(m,*j)
    else:
        for j in [(1,0,9,7,8,2),(0,0,9,7,8,2),(1,0,9,8,8,2)]:polish(m,*j)
