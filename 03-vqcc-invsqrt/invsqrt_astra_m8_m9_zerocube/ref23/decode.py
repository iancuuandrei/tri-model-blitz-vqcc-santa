# SPDX-License-Identifier: Apache-2.0
"""Build the lift care sets as finite relations, avoiding sampling."""
from search import *
from dataclasses import dataclass

def config(file):
    return json.loads(Path(file).read_text())

def coefficients(cfg):
    m,cr=cfg['s'][:2]
    if 'terms' not in cfg:return table(m,cr,cfg['L'],cfg['g'],cfg['off'],cfg['par'])
    from lift import evaluate
    n=26-m-cfg['L'];p=np.arange(-(1<<n),1<<n,dtype=np.int64)<<(cfg['L']-1)
    return evaluate(p,cfg)-2*p,cfg['terms'],cfg['bias']

def data(cfg):
    m,cr=cfg['s'][:2]
    b=27-m
    L=cfg['L']
    H=coefficients(cfg)[0]
    T=np.arange(-(1<<(b-L-1)),1<<(b-L-1),dtype=np.int32)
    # Range for the true centered square root and delta/d, expanded by 10 units.
    if cr:lo=-(1<<27)//((2<<m)+1)-10;hi=-lo
    else:
        d=(2<<m)+1
        lo=-((1<<26)*(2*d+1)//(d*d))-10
        hi=((1<<26)*(2*d-1)//(d*d))+10
    # Clamp to the true arithmetic output range, proved separately against the divisor sweep.
    p=np.arange(lo&~1,hi+1,2,dtype=np.int32)
    U=p+H[(p>>L)+len(H)//2].astype(np.int32)
    ok=(U>=-(1<<(b-1)))&(U<1<<(b-1))
    u=U[ok]
    t=p[ok]>>L
    c=(u>>L)-t
    assert np.all((u&1)==(t&1))
    # Retain both ends of each 1/8 low interval.
    key=((t.astype(i64)<<16)+((c&2047)<<4)+((u>>(L-4))&15))
    keep=np.r_[True,key[1:]!=key[:-1]]
    return t[keep],c[keep],u[keep],b,L

def project(D,stage,j,keep,nc=14):
    t,c,U,b,L=D
    e=b-L
    val=t+(c&((1<<stage)-1)) if stage<12 else t+c
    # signed range stays in bounds for nonnegative monotonic corrections
    assert val.min()>=-(1<<(e-1)) and val.max()<1<<(e-1)
    f=(val^(val>>20))
    z=c>>j&1
    for cnt in range(1,nc+1):
        for lo in range(5):
            for signed in (0,1):
                hi=cnt-lo-signed
                if hi<1 or hi>=e:continue
                idx=f>>(e-1-hi)
                seq=['f'+str(i) for i in range(e-1-hi,e-1)]
                if signed:
                    idx=idx*2+(val<0)
                    seq=['s']+seq
                if lo:
                    idx=(idx<<lo)|((U>>(L-lo))&((1<<lo)-1))
                    seq=['l'+str(i) for i in range(L-lo,L)]+seq
                for bit in keep:
                    idx=idx*2+(c>>bit&1)
                    seq=['c'+str(bit)]+seq
                out=np.full(1<<len(seq),-1,np.int8)
                out[idx]=z
                if np.all(out[idx]==z):
                    return seq,out
    return None

def analyze(cfg):
    D=data(cfg);t,c,u,b,L=D
    print(cfg['s'],L,'C',int(c.min()),int(c.max()),len(t),flush=True)
    for j in range(1,int(c.max()).bit_length()+1):
        for keep in ([[0]] if j==1 else [[0,1]]+([[3]] if j>3 else [])):
            v=[]
            for stage in ([16] if j==1 else [j,j+1]):
                r=project(D,stage,j,keep)
                v.append((len(r[0]),r[0],int(np.count_nonzero(r[1]>=0))) if r is not None else 'NONE')
            print(j,keep,v,flush=True)
if __name__=='__main__':
    for job in sys.argv[1:]:
        analyze(config(job))

