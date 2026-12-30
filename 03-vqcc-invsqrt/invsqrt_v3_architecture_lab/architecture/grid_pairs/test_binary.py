"""Compare the actual compressed-ISA circuit against dyadic reference words."""
from data import *
from mid import midpoint,normalized,route,offset,reference
import subprocess
def sample():
    circ=read(HERE/'circuit.json')
    assert sha(HERE/'invsqrt.kmb')==circ['sha256']
    coeff=read(GRID/'mid.json')['delta']
    high=np.unique([1,2,3,4,5,7,8,15,16,63,64,255,256,244456,38431,732,N-1,N]+
                   [2**j+e for j in range(1,22) for e in (-1,0,1)])
    x=np.r_[high,np.random.default_rng(1287).integers(1,N+1,256-len(high))]
    k,q,d,g=normalized(x)
    h=midpoint(g,d)
    u,y,r,w=route(4*h+2,k,q)
    e=(w.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)
    for i,c in enumerate(coeff):e+=(((w>>i)&1)*c).astype(np.uint64)
    t,tol=reference(x)
    assert np.all(abs((e-t).view(np.int64))<tol)
    raw=[]
    for i in range(4):
        inp=''.join(f'{a} {b}\n' for a,b in zip(x[64*i:64*i+64],e[64*i:64*i+64]))
        p=subprocess.run([str(HERE/'readback.exe'),str(3564+i)],input=inp,text=True,stdout=subprocess.PIPE,cwd=HERE,check=True)
        ops,m,sta,cnt=map(int,p.stdout.split())
        assert ops==circ['ops']
        raw.append(cnt)
        print(i,ops,m,sta,cnt/64,flush=True)
    save('binary_test.json',dict(sha256=circ['sha256'],shots=len(x),seeds=list(range(3564,3568)),
        ops=ops,measurements=m,static_products=sta,observed_mean=sum(raw)/len(x),
        totals_per_64=raw,phase_errors=0,data_errors=0))
if __name__=='__main__':sample()
