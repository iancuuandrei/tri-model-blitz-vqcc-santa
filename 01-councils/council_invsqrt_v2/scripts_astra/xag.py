"""A simple gate-exact XOR/AND compiler. Each node uses two clean parity
buffers, CCX into a fresh qubit, undo buffers. After readout, erase nodes
in reverse topological order by the same two parities and HMR + CZ if m.
No fanout assumptions or uncharged Toffolis. Bit 0 in affine forms is 1."""
from common import *
def const(v,w):return [(v>>i)&1 for i in range(w)]
def ext(v,w,signed=False):
    return v[:w]+[v[-1] if signed else 0]*max(0,w-len(v))
class Graph:
    def __init__(self,n):
        self.ins=[2<<i for i in range(n)]
        self.gates=[]
        self.memo={}
    def prod(self,x,y):
        if x&~1==0:return y if x else 0
        if y&~1==0:return x if y else 0
        if x==y:return x
        if x==y^1:return 0
        a,b=sorted([x&~1,y&~1])
        extra=(y if x&1 else 0)^(x if y&1 else 0)^((x&y)&1)
        if (a,b) not in self.memo:
            self.memo[a,b]=2<<(len(self.ins)+len(self.gates))
            self.gates.append((a,b))
        return self.memo[a,b]^extra
    def add(self,a,b,cin=0):
        assert len(a)==len(b)
        res=[]
        for i,(u,v) in enumerate(zip(a,b)):
            res.append(u^v^cin)
            if i+1<len(a):cin^=self.prod(u^cin,v^cin)
        return res
    def pile(self,cols):
        res=[]
        for i,C in enumerate(cols):
            if i+1<len(cols):
                while len(C)>1:
                    a=C.pop(); b=C.pop(); c=C.pop() if C else 0
                    s=a^b^c
                    u=c^self.prod(a^c,b^c)
                    if u:cols[i+1].append(u)
                    if s:C.append(s)
            z=0
            for b in C:z^=b
            res.append(z)
        return res
    def mul(self,a,b,w,sa=False,sb=False,bias=0,cut=0,square=False):
        cols=[[] for _ in range(w)]
        for i,u in enumerate(a):
            if not u:continue
            for j,v in enumerate(b):
                if not v or (square and i>j):continue
                k=i+j+int(square and i!=j)
                if k>=w or k<cut:continue
                val=self.prod(u,v)
                if (sa and i==len(a)-1) ^ (sb and j==len(b)-1):
                    bias-=1<<k
                    val^=1
                if val:cols[k].append(val)
        for k in range(w):
            if bias>>k&1:cols[k].append(1)
        return self.pile(cols)
    def mux(self,c,a,b):
        return [v^self.prod(c,u^v) for u,v in zip(a,b)]
    def live(self,out):
        todo=0
        for v in out:todo|=v
        for i in reversed(range(len(self.gates))):
            if todo>>(len(self.ins)+1+i)&1:
                a,b=self.gates[i];todo|=a|b
        return [i for i in range(len(self.gates)) if todo>>(len(self.ins)+1+i)&1]
    def budget(self,out,external=0):
        live=self.live(out)
        h=len(live); q=len(self.ins)+external+h+2
        return dict(CCX=h,HMR=h,CZ_if=h,Q=q,n_inputs=len(self.ins),outputs=len(out),extra_wires=external,buffers=2)
    def freeze(self,out):
        def idx(v):
            r=[]
            while v:
                b=v&-v; v-=b; r.append(b.bit_length()-1)
            return tuple(r)
        self.plan=[(len(self.ins)+1+i,idx(self.gates[i][0]),idx(self.gates[i][1])) for i in self.live(out)]
        self.out=[idx(t) for t in out]
    def simulate(self,inputs,out,NX):
        if not hasattr(self,'plan'): self.freeze(out)
        assert len(inputs)==len(self.ins)
        bits=[(1<<NX)-1]+inputs+[0]*len(self.gates)
        def par(idx):
            v=0
            for j in idx:v^=bits[j]
            return v
        for j,a,b in self.plan:bits[j]=par(a)&par(b)
        result=[par(t) for t in self.out]
        # independent coefficient for every HMR outcome, at the exact retirement cut
        for j,a,b in reversed(self.plan):
            debt=bits[j]; bits[j]=0
            assert not (debt^(par(a)&par(b)))
        return result
def pack(xs,w):
    return [int.from_bytes(np.packbits((xs>>j)&1,bitorder='little'),'little') for j in range(w)]
def replay(g,inputs,out,expect):
    xi=[]
    for xs,w in inputs:xi.extend(pack(xs,w))
    bits=g.simulate(xi,out,len(expect))
    assert bits==pack(expect,len(out)), 'XAG output mismatch'
