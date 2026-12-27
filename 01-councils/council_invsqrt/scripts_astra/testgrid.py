from root3 import *
def estimate(x,kw,variants):
    m=kw.get('m',6);L=kw.get('L',25);c=kw.get('c',3)
    k,d,z,p,_,y=run(x,**kw)
    tar=1/np.sqrt((x<<(2*k)).astype(float))*(2**(L+9-m))*c
    ref=(tar*d/(1<<(9-m)) if False else tar*d)-(c<<L)
    sh3=36-(9-m)-L-(c-1).bit_length()
    yr=tar*(2**sh3)
    for i,(cut,mode,bias,r3,f3) in enumerate(variants):
        C=center(p,c,L,bias,cut,mode)
        u=2*p+C
        v,r=div(d,m,(c<<L)+u,25-sh3,sh3,f3,r3)
        E=(v-yr)*(2**24/yr)
        yield i,np.max(np.abs(E)),np.sum(np.abs(E)>1),np.max(np.abs(u-ref))
def scan(params,vs,full=False):
    for kw in params:
        val=np.zeros((len(vs),3))
        for x in chunks() if full else [np.arange(1,50000),np.arange(50000,N,101)]:
            for i,err,n,spread in estimate(x,kw,vs):
                val[i,0]=max(val[i,0],err)
                val[i,1]+=n
                val[i,2]=max(val[i,2],spread)
        print(kw,sorted([(float(round(err,5)),int(n),vs[i],float(round(f,4))) for i,(err,n,f) in enumerate(val)])[:10],flush=True)
if __name__=='__main__':
    vs=[(cut,mode,bias,r3,f3) for cut,mode in [(0,0),(10,3),(11,3),(10,1)] for bias in (0,1,2) for r3,f3 in [(0,0),(0,1),(4,1)]]
    scan([{},dict(f=4),dict(f=5,f2=3),dict(f=4,f2=3),dict(f=5,r2=0),dict(m=7,F=14,f2=2),dict(m=5,F=14,f2=3),dict(m=6,c=2,e=1,L=26,F=15,f=5,f2=2)],vs)