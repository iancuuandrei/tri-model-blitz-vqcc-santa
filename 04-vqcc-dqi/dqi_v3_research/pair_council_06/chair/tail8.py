# SPDX-License-Identifier: Apache-2.0
"""Complete last-three-level transfer from the local GF(8) locator projection.
Amplitudes are always in GF(4096) in the original basis. No field embedding is assumed.
"""
from labels8 import Labels,anf,eval_anf,read9,pack,sha,load,save,sys,np,psutil,mul,unpack,HOME,price
from tail import power,THREE_HALVES
from check import terms
from functools import lru_cache
from contextlib import contextmanager,ExitStack
from collections import Counter
import time
def bits(x):
    return [i for i in range(x.bit_length()) if x>>i&1]
def forward_terms():
    # Multiply a three-bit polynomial with each of four three-bit chunks, then reduce.
    out=[]
    for base in (0,3,6,9):
        z=[1<<(2*i) for i in range(3)]
        for i in range(3):
            for j in range(i+1,3):
                w=1<<(i+j);z[i]^=w;z[j]^=w
                u=(1<<i)|(1<<j)
                out.append((u,u<<base,mul(w,1<<base)))
        for i,t in enumerate(z):out.append((1<<i,1<<(i+base),mul(t,1<<base)))
    return out
FORWARD=forward_terms()
INVS=[power(i,4094) for i in range(8)]
ANF=anf(INVS,3)
INVERSE=[]
for f,c in terms:
    alpha=sum(((f&ANF[k]).bit_count()&1)<<(k-1) for k in range(1,8))
    if alpha:INVERSE.append((alpha,f,c))
def verify():
    assert len(terms)==42 and len(FORWARD)==24
    for v in range(8):
        m=sum(int((v&k)==k)<<(k-1) for k in range(1,8))
        for t,x,y in [(FORWARD,v,v),(INVERSE,m,INVS[v])]:
            for i in range(12):
                z=0
                for a,b,c in t:
                    if (a&x).bit_count()%2 and b>>i&1:z^=c
                assert z==mul(y,1<<i)
@lru_cache(None)
def compiled(coeff):
    ops=[]
    for a,b,c in coeff:
        i,*x=bits(a);j,*y=bits(b);k,*z=bits(c)
        j+=7;k+=19
        prep=[(p,i) for p in x]+[(p+7,j) for p in y]+[(k,p+19) for p in z]
        ops.append((i,j,k,prep,prep[::-1]))
    return ops
FWD_PLAN=compiled(tuple(FORWARD))
INV_PLAN=compiled(tuple(INVERSE))
@lru_cache(None)
def hmr_terms(inverse):
    # Independent bilinear table between the actual monomial wires and the output word.
    dirs=ANF[1:] if inverse else [1,2,4]
    payments=[[] for i in range(12)]
    for i,c in enumerate(dirs):
        for j in range(12):
            for k in bits(mul(c,1<<j)):payments[k].append((i,j))
    return payments
class Eight(Labels):
    def linear_product(self,ctrl,x,y,inv=False):
        assert len(set(ctrl+x+y))==len(ctrl)+24
        W=ctrl+[None]*(7-len(ctrl))+x+y
        for i,j,k,prep,undo in (INV_PLAN if inv else FWD_PLAN):
            for a,b in prep:self.cx(W[a],W[b])
            self.ccx(W[i],W[j],W[k])
            for a,b in undo:self.cx(W[a],W[b])
    def paid_transfer(self,i,d,split):
        x=self.G[i];y=self.alloc(12)
        with ExitStack() as stack:
            w={1:d[0],2:d[1],4:d[2]}
            for m in (3,5,6,7):
                low=m&-m
                w[m]=stack.enter_context(self.and_bit(w[low],w[m^low]))
            mons=[w[k] for k in range(1,8)]
            self.linear_product(mons if split else d,x,y,inv=split)
            # Swap to restore the public wire layout. Only the temporary is measured.
            for src,dst in zip(x,y,strict=True):
                self.cx(src,dst);self.cx(dst,src);self.cx(src,dst)
            u=d if split else mons
            for z,t in zip(y,hmr_terms(not split),strict=True):
                self.measure(z)
                for k,l in t:self.pay(u[k],x[l])
                self.finish_measure()
    @contextmanager
    def conditional_bits(self,i,j,e,delta=True):
        # If delta is requested: 1 for inactive and x_i + x_j for active.
        # Otherwise: zero for inactive, x_i for active. Only the local three low bits are read.
        a=self.X[i];b=self.X[j];t=self.alloc(3)
        def transform():
            if delta:
                for z in range(3):self.cx(b[z],a[z])
                self.x(a[0])
        transform()
        for z in range(3):self.ccx(e,a[z],t[z])
        transform()
        if delta:self.x(t[0])
        yield t
        if delta:self.x(t[0])
        transform()
        for z in range(3):self.remove_and(t[z],e,a[z])
        transform()
    def newton8(self,split):
        edges=[(i,j) for j in range(1,35) for i in range(j-1,max(-1,j-8),-1)]
        assert len(edges)==217
        for i,j in (reversed(edges) if split else edges):
            with self.same_prefix(i,j,3) as e:
                if not split:self.add_scaled(self.G[i],self.G[i+1],e)
                if j-i==7:
                    self.controlled_const(self.G[i],7,e,split)
                else:
                    with self.conditional_bits(i,j,e) as d:self.paid_transfer(i,d,split)
                if split:self.add_scaled(self.G[i],self.G[i+1],e)
        self.mark("newton8")
    def mono8(self,split):
        pairs=[(i,j) for i in range(33,-1,-1) for j in range(i+1,min(i+7,35))]
        for i,j in (reversed(pairs) if split else pairs):
            with self.same_prefix(i,j,3) as e:
                if j-i==6:
                    with self.and_bit(e,self.X[i][0]) as bit:self.add_scaled(self.G[j],self.G[j-1],bit)
                else:
                    with self.conditional_bits(i,j,e,False) as d:self.linear_product(d,self.G[j],self.G[j-1])
        self.mark("monomial8")
    def run(self,depth,split):
        assert depth==9
        if split:self.labels(True);self.mono8(True);self.newton8(True)
        else:self.newton8(False);self.mono8(False);self.labels(False)
        s=self.stats();s["segments"]=self.segments
        assert s["Q"]<=876 and s["HMR_lanes_checked"]==self.n*s["ops"]["HMR"]
        charge_scale=(len(INVERSE) if split else len(FORWARD))
        assert self.segments['newton8']['T']==(217-28)*(8+12+3+4+charge_scale)+28*(8+12+12)
        assert self.segments['monomial8']['T']==sum((35-d)*(8+3+24) for d in range(1,6))+29*(8+1+12)
        assert self.segments['locator8']['T']==8007
        return [[self.v[j] for j in w] for w in self.X+self.G],s

def main():
    verify()
    fast='--fast' in sys.argv
    data,a=read9(fast);n=len(data)
    local=pack(a);expected=pack(data)
    out,down=Eight(local,n).run(9,True)
    if out!=expected:
        got=unpack(out,n);i=int(np.where(got!=data)[0][0])
        raise AssertionError((i,got[i].tolist(),data[i].tolist()))
    print("VERIFIED depth9 down",n,down['T'],down['Q'],flush=True)
    back,up=Eight(out,n).run(9,False)
    assert back==local
    for split,src,bill in ((True,local,down),(False,out,up)):
        trial=[[v&((1<<64)-1) for v in w] for w in src]
        small,part=Eight(trial,64).run(9,split)
        for key in ['ledger_sha256','T','Q','ops']:assert bill[key]==part[key]
    print("VERIFIED depth9 up",n,up['T'],up['Q'],flush=True)
    if fast:return
    save("tail8.json",dict(scope="Depth 9 local polynomial interface, ordered raw pairs and inverse. No earlier levels.",
        weighted=102400,directed=n-102400,forward=down,inverse=up,T_both=down['T']+up['T'],
        HMR_weighted=(down['ops']['HMR']+up['ops']['HMR'])*102400,sha_leaves=sha(data),
        sha_frontier=sha(a),errors=0,unpaid_HMR=0,peak_RSS_bytes=psutil.Process().memory_info().peak_wset))
if __name__=="__main__":main()
