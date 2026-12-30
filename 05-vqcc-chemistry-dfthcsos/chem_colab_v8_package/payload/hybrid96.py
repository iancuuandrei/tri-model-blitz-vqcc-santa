# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
# Modified by Astra 96. Extracted math and symbolic functions. See NOTICE.
import numpy as np,ctypes as ct,io
from pathlib import Path
HERE=Path(__file__).parent
import bank_solver82 as bank
import sym26 as n26
import itertools
from scipy.optimize import linear_sum_assignment,milp,LinearConstraint,Bounds
def ptr(a):return ct.c_void_p(a.ctypes.data) if a is not None else None
def masks(d,L):
    # 30 payload channels. Prioritize signed high bits while covering all L local modes.
    base={30:[0,0,0,1,2,3],60:[0,0,1,2,4,5],80:[0,1,1,3,4,7],120:[0,1,3,6,7,7],
          160:[1,3,7,7,7,7],186:[3,6,7,7,7,7]}[d]
    p=np.zeros((30,9),dtype='i4')
    for ch in range(30):
        z=base[ch%6]+int(d==186 and ch==0)
        p[ch,0]=z
        for t in range(z):
            p[ch,t+1]=n26.pattern(n26.ORDER[(t+(ch//6)*3+ch%6)%L])
    assert p[:,0].sum()==d
    return p
def pack(q):return q.astype(np.int64)@(1<<np.arange(0,35,7,dtype=np.int64))
def localproof(x,y,info):
    # Recover coefficients directly from measured deltas, including the 1-row tail.
    a,b=pack(x),pack(y)
    n=len(a)
    h=(n+31)//32
    assert np.all(((x^y)>>6)==(((x^y)>>5)&1))
    data=(a^b).tolist()
    hi=[0]*h
    terms=[]
    for ch,(axis,row) in enumerate(zip(n26.PHYS,info['masks'])):
        masks=row[1:1+row[0]]
        codes={n26.mix(masks,i):i for i in range(1<<len(masks))}
        assert len(codes)==1<<len(masks)
        f=[0]*len(masks);g=[0]*len(masks)
        for j in range(h):
            chunk=data[32*j:32*j+32]
            target=sum(((item>>next(n26.ones(axis)))&1)<<i for i,item in enumerate(chunk))
            if len(chunk)==1:hi[j]^=axis*target;continue
            for offset in range(2):
                v=target^(offset*((1<<len(chunk))-1))
                if (v&65535) in codes and (v>>16) in codes:
                    hi[j]^=offset*axis
                    u0,u1=codes[v&65535],codes[v>>16]
                    for i in n26.ones(u0):f[i]|=1<<j
                    for i in n26.ones(u0^u1):g[i]|=1<<j
                    break
            else:raise ValueError((ch,j,'not local'))
        for i,p in enumerate(masks):terms.append((f[i],p|(p<<16),g[i],p<<16,axis))
    c=n26.Circuit('hmr').build(hi,[0]*32,terms,n)
    stream=io.BytesIO()
    rec=n26.record(stream,'local',c,a,b)
    rank=n26.rk([sum((data[j+i]^data[j])<<(35*(j//16)) for j in range(0,n-15,16)) for i in range(1,16)])
    assert len(terms)==info['d'] and rank<=info['L']
    rec.update(L16=rank,d_budget=len(terms),short_bank_rows=(n-1)%16+1)
    return c.ops,rec
def schedule(e,H,n,variant,kind):
    # Reverse topological elimination. Each paired slot prefers the softer
    # split for the even member. Sum of minimum stiffness prices endpoint choice.
    left=list(range(75)); rows=[]
    def sinks():
        return [i for i in left if not np.isin(e[i],e[[j for j in left if j>i]]).any()]
    def cost(i,j):
        a,b=H[:,i],H[:,j]
        m=np.minimum(a,b)
        return (m**(1. if variant==0 else .76)).sum()
    key=lambda i:H[:,i].sum()
    while len(rows)<n:
        can=sinks()
        count=min(2,n-len(rows),len(can)//10)
        if count:
            pairs=list(itertools.combinations(can,2))
            x=np.array([cost(i,j) for i,j in pairs])
            mat=np.array([[float(i in pair) for pair in pairs] for i in can])
            model=milp(x/x.mean(),integrality=np.ones(len(x)),bounds=Bounds(0,1),
                constraints=[LinearConstraint(mat,0,1),LinearConstraint(np.ones((1,len(x))),5*count,5*count)],
                options={'presolve':True,'threads':1})
            assert model.success
            chosen=sorted((pairs[i] for i in np.flatnonzero(model.x>.5)),key=lambda t:cost(*t))
            # Distribute hard/soft pair prices across the 5-bit lanes.
            for k in range(count):
                group=chosen[k::count]
                oriented=[tuple(sorted(t,key=key,reverse=True)) for t in group]
                rows.append([*map(list,zip(*oriented))])
            for i,j in chosen:left.remove(i);left.remove(j)
        else:
            even=[];odd=[]
            for _ in range(5):
                i=min(sinks(),key=key);left.remove(i);even.append(i)
            for i in even:
                j=min(sinks(),key=lambda j:cost(i,j));left.remove(j);odd.append(j)
            rows.append([odd[::-1],even[::-1]])
    order=np.array(left+[j for g in rows[::-1] for l in g for j in l])
    inv=order.argsort()
    assert np.array_equal(order[inv],np.arange(75))
    for i,j in itertools.combinations(range(75),2):
        if set(e[i])&set(e[j]):assert inv[i]<inv[j]
    return order
def conditional(q,h):
    n=len(q)
    lib=ct.CDLL(str(HERE/('local92.dll' if __import__('os').name=='nt' else 'local92.so')))
    dest=np.empty((n,5,64),'f4')
    target=np.ascontiguousarray(bank.signed(q),'f8')
    h=np.ascontiguousarray(h,'f8')
    lib.make_cost(n,1,ptr(target),ptr(h),ptr(dest))
    return dest
def bounds(n):
    return [(0,76)]+[(s,s+127) for s in range(76,n,127)]
def local_finish(y,h,d):
    t=np.arange(64)
    vals=h[:,0,:,None]*(bank.signed(t)-y[:,0,:,None])**2+h[:,1,:,None]*(bank.signed(t^d[...,None])-y[:,1,:,None])**2
    root=vals.argmin(-1)
    return np.stack((root,root^d),axis=1)
def local_perm(y,h,cost,order,mask,rng,attempt):
    n,dep=y.shape[:2]
    price=np.empty((n,dep,5,6),'f4')
    a,b=y[:,:,0],y[:,:,1]
    for bit in range(6):
        def distance(v):
            l=v%(1<<bit)
            return np.minimum(l+1,(1<<bit)-l)
        v=np.minimum(h[:,:,0]*distance(a)**2,h[:,:,1]*distance(b)**2)
        price[:,:,:,bit]=np.where(((a.astype(int)^b.astype(int))>>bit)&1,-1.,1.)*(v*1.e6)**(.7 if not attempt else .44)
    lib=ct.CDLL(str(HERE/('swaps92.dll' if __import__('os').name=='nt' else 'swaps92.so')))
    lib.swaps(n,dep,127,ptr(price),ptr(mask),ptr(order),5,int(rng.integers(1<<28)))
    native=ct.CDLL(str(HERE/('local92.dll' if __import__('os').name=='nt' else 'local92.so')))
    ds=[np.zeros((n,5),'i4') for k in range(dep)]
    costs=[np.ascontiguousarray(cost[:,k]) for k in range(dep)]
    for s in range(12):
        for k in range(dep):
            native.optimize(n,1,ptr(costs[k]),ptr(order),ptr(mask),ptr(ds[k]),s)
        if 2<=s<10:
            for i,j in bounds(n):
                bill=np.zeros((j-i,j-i),'f8')
                for k,delta in enumerate(ds):
                    block=np.empty_like(bill)
                    native.matrix(j-i,1,ptr(costs[k][i:]),ptr(delta[i:]),ptr(block))
                    bill+=block
                _,source=linear_sum_assignment(bill.T)
                order[i:j]=source+i
    return ds
def combos(v):
    x=np.array([0],'u4')
    for s in v:x=np.r_[x,x^np.uint32(s)]
    return np.ascontiguousarray(x,'u4')
