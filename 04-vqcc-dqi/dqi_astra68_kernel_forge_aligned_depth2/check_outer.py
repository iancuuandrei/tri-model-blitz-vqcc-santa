"""Replay the literal emitted CNOT/CCX network bit-sliced on every input."""
import safety
from pathlib import Path
import sys,json,time,random,hashlib
import wires
sys.modules['kickmix']=wires
wd=Path(__file__).resolve().parent
sys.path.insert(0,str(wd/'clean'))
if '--patched' in sys.argv:sys.path.insert(0,str(wd/'patched'))
import kernel68 as k
class Recording:
    def __init__(self):self.ops=[]
    def ccx(self,i,j,q):self.ops.append((i,j,q));assert len({i,j,q})==3
    def cx(self,i,q):self.ops.append((i,q));assert i!=q

def record(d,m):
    src=d*(m+2);n=src+d*m*2
    b=Recording()
    words=[list(range(i,i+d))for i in range(0,n,d)]
    t=k.outer(b,words[:m],words[m:m+2],[words[m+2+i:m+4+i]for i in range(0,2*m,2)])
    assert sum(len(op)==3 for op in b.ops)==t
    assert max(max(op)for op in b.ops)==n-1
    assert all((i<src or j>=src) if len(op)==2 else (i<src and op[1]<src<=j) for op in b.ops for i,j in [(op[0],op[-1])])
    return src,n,b.ops,t
def replay(ops,w):
    for op in ops:
        if len(op)==2:w[op[1]]^=w[op[0]]
        else:w[op[2]]^=w[op[0]]&w[op[1]]
def mul(x,y,d):
    P={3:11,4:19,6:67}[d]
    v=[0]*(2*d-1)
    for i,a in enumerate(x):
        for j,b in enumerate(y):v[i+j]^=a&b
    for i in reversed(range(d,2*d-1)):
        for j in range(d):
            if (P>>j)&1:v[i-d+j]^=v[i]
    return v[:d]
def check(d,m):
    src,n,ops,T=record(d,m)
    # No target controls any source or any AND. The response to arbitrary
    # changes in dirty inputs is linear and has this identity matrix.
    dirt=[0]*src+[1<<i for i in range(n-src)]
    Y=dirt.copy();replay(ops,Y);assert Y==dirt
    step=1<<min(src,17);all1=(1<<step)-1
    low=[all1//((1<<(1<<i))+1)<<(1<<i)for i in range(step.bit_length()-1)]
    rng=random.Random(6800+10*d+m)
    for offset in range(0,1<<src,step):
        x=low+[all1 if (offset>>i)&1 else 0 for i in range(len(low),src)]
        y=[rng.getrandbits(step)for _ in range(n-src)]
        w=x+y;replay(ops,w)
        assert w[:src]==x
        expected=[]
        for i in range(m):
            for j in range(m,m+2):
                expected+=mul(x[d*i:d*(i+1)],x[d*j:d*(j+1)],d)
        assert w[src:]==[p^q for p,q in zip(y,expected,strict=True)]
    return dict(degree=d,rows=m,columns=2,CCX=T,CX=len(ops)-T,inputs=1<<src,value_errors=0,dirty_basis=n-src,restoration_errors=0,
        phase_errors=0,ancillas=0,B_extra=0,HMR=0,local_wires=n,trace_sha256=hashlib.sha256(json.dumps(ops).encode()).hexdigest())
if __name__=='__main__':
    data=[]
    for d,m in [(3,2),(4,2),(4,3),(6,2)]:
        row=check(d,m);print(row,flush=True);data.append(row)
    Path('outer_checks.json'if '--patched' not in sys.argv else 'patch_checks.json').write_text(json.dumps(data,indent=2)+'\n')
