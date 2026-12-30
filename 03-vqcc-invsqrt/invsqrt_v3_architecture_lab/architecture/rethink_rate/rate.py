"""Mixed units for the nonlinear correction of the two linear dividers."""
import sys,os,math,json,hashlib
from pathlib import Path
from functools import lru_cache
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
HERE=Path(__file__).resolve().parent
A=HERE.parent
Z=A/'chair/fusion36'
sys.path[:0]=[str(A/'new_linear'),str(A/'next'),str(A/'paircost'),str(A/'direct'),str(Z)]
import numpy as np
from screen import N,tapered,second,main,reference,wrap,inputx
from fit import fit
import pairroute
from exception import offset
from rank import rank
def save(f,data):
    (HERE/f).write_text(json.dumps(data,indent=2)+'\n')
def read(f):return json.loads(Path(f).read_bytes())
def batches(last=N):
    for i in range(0,last,65536):
        yield np.arange(i+1,min(i+65536,last)+1,dtype=np.int64)
def raw(x):
    k,n,q,d,g=inputx(x)
    return k,q,second(~tapered(g,d,5,12,5)[0],d)
def cache():
    f=HERE/'test_inputs.npy'
    if f.exists():return np.load(f,mmap_mode='r')
    db=np.empty(N,dtype=[('k','u1'),('q','u1'),('p','i4'),('target','u8'),('tol','i8')])
    for x in batches():
        k,q,p=raw(x)
        t,tol=reference(x)
        t-=offset(x).astype(np.uint64)<<61
        row=db[x[0]-1:x[-1]]
        row['k']=k;row['q']=q;row['p']=p;row['target']=t;row['tol']=tol
    np.save(f,db);return db

def virtual(p,b=6,depth=0,clock=0):
    # Return the nonlinear part in U/3 units, with implicit 2^22
    # fine bits. For depth=0 use the full square of the bin midpoint.
    v=((p>>b)<<b)+(1<<(b-1))
    if depth==0:sq=(v*v)>>4
    else:
        z=lambda i:(v>>18)&1 if i==1 else (~v>>(19-i))&1
        sq=1024<<22
        for i in range(1,20-b):
            for j in range(i+1,min(depth+1-i,20-b)):
                sq=sq-((z(i)^z(j))<<(34-i-j))
    if clock:v=((v>>(19-clock))<<(19-clock))+(1<<(18-clock))
    cu=(5*v*v*v)//(3<<30)
    return sq+cu
def quantize(p,b=6,stride=3,depth=0,clock=0,bias=0,style='odd'):
    f=22
    val=virtual(p,b,depth,clock)
    target=3*val+(1<<f)+(bias<<(f-4))
    r=(p>>b)&1
    if style=='odd':
        z=(target+((stride//2)<<f)+(1<<(f-1)))//(stride<<f)
        h=(stride*z&~1)+r
    elif style=='exact':
        z=(target+(stride<<(f-1)))//(stride<<f)
        h=z*stride
    elif style=='even':
        assert not stride&1
        z=(target+(stride<<(f-1))-(r<<f))//(stride<<f)
        h=z*stride+r
    elif style=='binary':
        h=((target+((1-r)<<f))>>(f+1))*2+r
    else:raise ValueError(style)
    return 2*p+h
@lru_cache(None)
def tables(b=6,stride=3,depth=0,clock=0,bias=0,style='odd'):
    t=np.arange(-(1<<(18-b)),1<<(18-b),dtype=np.int64)
    p=t<<b
    return quantize(p,b,stride,depth,clock,bias,style)-2*p
def evaluate(db,h,b,code=(0,1,2)):
    w=np.empty(len(db),np.int64);e=np.empty(len(db),np.int64)
    bad=0;worst=0
    for i in range(0,len(db),65536):
        a=db[i:i+65536]
        k=a['k'].astype(np.int64);q=a['q'].astype(np.int64)
        p=a['p'].astype(np.int64)^np.array(code)[np.maximum(0,k-7)]
        u=2*p+h[(p>>b)+(1<<(18-b))]
        y,r=main(q,u)
        w0=pairroute.observable(y,k)
        w[i:i+len(a)]=w0
        e[i:i+len(a)]=((w0.astype(np.uint64)<<28)-a['target']).view(np.int64)
        bad+=int(np.sum((y<1<<25)|(y>=1<<26)|(u<-(1<<19))|(u>=(1<<19))|((u^p)<0)))
    return w,e,bad

def metrics(db,kw,solve=True):
    h=tables(**kw);b=kw['b']
    w,e,bad=evaluate(db,h,b)
    tol=db['tol'];s=tol-abs(e)
    z=dict(kw=kw,range_errors=bad,plain=int(np.sum(s<=0)),slack=int(s.min()),
           worst=int(s.argmin()+1),ratio=float((abs(e)/tol).max()))
    if solve:z.update(fit(w,e,tol))
    return z
def sample():
    db=cache()
    ix=np.r_[np.arange(512),np.random.default_rng(42).integers(512,N,65536-512)]
    for b in (6,7):
        for style,stride in [('binary',2),('even',6),('exact',3),('odd',3)]:
            k=dict(style=style,b=b,stride=stride)
            r=metrics(db[ix],k,False)
            print(k,r['plain'],r['range_errors'],r['ratio'],flush=True)
if __name__=='__main__':sample()
