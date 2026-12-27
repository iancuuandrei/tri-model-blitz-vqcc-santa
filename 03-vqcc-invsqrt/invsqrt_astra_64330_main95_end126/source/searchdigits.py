import numpy as np, itertools
from prefix import compact, solve, anf
from logic import factors
def sample():
    v=np.repeat(np.arange(128,dtype=np.int64),256)
    u=np.tile(np.arange(-128,128,dtype=np.int64)*4096,128)
    d=257+2*v
    use=(u<=(1<<27)//(d-1)+16)&(u+4095>=-(1<<27)//(d+1)-16)
    v,d,u=v[use],d[use],u[use]
    bits={f'v{i}':v>>i&1 for i in range(7)}
    acc=(1<<27)+u
    for t in range(18,10,-1):
        bits[f'w{t+9}']=(acc>=0).astype(np.int64)
        bits[f'r{t}']=acc>>23&1
        acc-=np.where(acc>=0,d<<t,-(d<<t))
    return bits
def combine(bits):
    out={}
    for mask in range(1,1<<len(bits)):
        out[mask]=np.bitwise_xor.reduce([x for j,x in enumerate(bits) if mask>>j&1],axis=0)
    return out
def parent(x):
    return [x^i if (i^x)<i else i for i in range(1,8)]
def probe():
    b=sample()
    const=[b[k] for k in ('v3','v2','w22')]
    a=combine([b['v'+str(j)] for j in (6,5,4)])
    z=combine([b['w'+str(j)] for j in (25,24,23)])
    for h in range(1,8):
        S=[i for i in a if not (i&h).bit_count()%2]
        x=next(i for i in a if (i&h).bit_count()%2)
        for k in z:
            rem=const+[a[i] for i in S[:2]]
            if compact(rem,z[k]^a[x]) is None:continue
            f=anf(rem,z[k]^a[x])
            print('first',h,S,x,k,max(map(len,f)),len(f),f if max(map(len,f))<=2 else '')
    for name in ['w25','w24','w23','v6','v5','v4','v3','v2','w22']:
        controls=[k for k in ('v6','v5','v4','v3','v2','w22','w25','w24','w23') if k!=name]
        for j in range(1,len(controls)+1):
            good=[]
            for g in itertools.combinations(controls,j):
                f=anf([b[k] for k in g],b[name],2)
                if f:good.append((len(factors(f)[1]),g,f))
            if good:print(name,min(good));break
if __name__=='__main__':probe()
