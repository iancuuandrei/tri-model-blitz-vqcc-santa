# SPDX-License-Identifier: Apache-2.0
"""Shared adjacent equality tests in sliding intervals, for the power basis and the F8 tower."""
from tail8 import Eight,INVERSE,FORWARD,compiled,bits
from tail import power,apply,price
from labels8 import m8,p8,anf,raised
from fixtures9 import read9
from fixtures import HOME,pack,load,save,sys,sha,np,psutil,matrix_ops,unpack
from tower import samples
from contextlib import ExitStack
from functools import lru_cache

def productF8(x,v):
    return sum(m8(x,(v>>j)&7)<<j for j in (0,3,6,9))
def const8(x,n):
    if not x:return 0
    return raised(x,n)
IV=[const8(x,6) for x in range(8)]
IC=anf(IV,3)
assert IC[-1]==0
def ctrl_inv(mask):
    return sum(((mask&IC[i]).bit_count()&1)<<(i-1) for i in range(1,7))
def prod_terms(inv):
    out=[]
    for base in (0,3,6,9):
        z=[1<<(2*i) for i in range(3)]
        for i in range(3):
            for j in range(i+1,3):
                w=1<<(i+j);z[i]^=w;z[j]^=w
                u=(1<<i)|(1<<j)
                out.append((ctrl_inv(u) if inv else u,u<<base,p8(w)<<base))
        for i,t in enumerate(z):out.append((ctrl_inv(1<<i) if inv else 1<<i,1<<(i+base),p8(t)<<base))
    assert len(out)==24
    return out
def short_terms():
    # 3-by-2 convolution. ax, by, (a+b)(x+y), az and bz in each component.
    out=[]
    for base in (0,3,6,9):
        for a,b,w in [(1,1,3),(2,2,6),(3,3,2),(1,4,4),(2,4,8)]:
            out.append((a,b<<base,p8(w)<<base))
    return out
def pay8(inverse):
    basis=IC[1:7] if inverse else [1,2,4]
    tab=[[] for i in range(12)]
    for i,c in enumerate(basis):
        for j in range(12):
            for k in bits(productF8(c,1<<j)):tab[k].append((i,j))
    return tab
PAYS=[pay8(False),pay8(True)]
TENSORS=[prod_terms(False),prod_terms(True),short_terms()]
PLANS=[compiled(tuple(t)) for t in TENSORS]
def proof():
    for x in range(8):
        mask=sum(int((x&k)==k)<<(k-1) for k in range(1,7))
        for choice in range(3):
            if choice==2 and x>=4:continue
            u=mask if choice==1 else x
            for j in range(12):
                r=0
                for a,b,w in TENSORS[choice]:
                    if (a&u).bit_count()%2 and b>>j&1:r^=w
                assert r==productF8(IV[x] if choice==1 else x,1<<j)
@lru_cache(None)
def companion8(c):
    assert 2<=c<8
    cols=[raised(c,i%3)<<(i//3*3) for i in range(12)]
    ex=matrix_ops(lambda v:cols[v.bit_length()-1])
    local=apply(raised(c,3),ex[::-1])
    assert local in (3,5)
    for x in range(8):
        t=apply(x,ex[::-1]);w=((t<<1)&7)^(local if t&4 else 0)
        assert apply(w,ex)==m8(c,x)
    return ex,1 if local==3 else 2

class Rolling(Eight):
    aligned=False
    def sweep(self,split,from_right,limit):
        # The edge interval is public. An active edge means all prefix boundaries in it agree.
        # Reverse math order for splitting, recompute conjunctions and pay them independently.
        points=list(range(1,35)) if from_right else list(range(33,-1,-1))
        saved={}
        for p in (reversed(points) if split else points):
            v=list(range(p-1,max(-1,p-1-limit),-1)) if from_right else list(range(p,min(34,p+limit)))
            for old in list(saved):
                if old not in v:self.bound(old,saved.pop(old))
            for q in v:
                if q not in saved:saved[q]=self.bound(q)
            with ExitStack() as stack:
                h=[saved[v[0]]]
                for q in v[1:]:h.append(stack.enter_context(self.and_bit(h[-1],saved[q])))
                idx=list(range(1,len(h)+1))
                for d in (reversed(idx) if split else idx):
                    i,j=(p-d,p) if from_right else (p,p+d)
                    yield i,j,h[d-1]
        for q in saved:self.bound(q,saved[q])
    def newton8(self,split):
        for i,j,e in self.sweep(split,True,7):
            if not split:self.add_scaled(self.G[i],self.G[i+1],e)
            if j-i==7:self.controlled_const(self.G[i],7,e,split)
            else:
                with self.conditional_bits(i,j,e) as d:self.paid_transfer(i,d,split)
            if split:self.add_scaled(self.G[i],self.G[i+1],e)
        self.mark("newton8")
    def mono8(self,split):
        for i,j,e in self.sweep(split,False,6):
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
        charge_scale=24 if self.aligned else (len(INVERSE) if split else len(FORWARD))
        assert s["segments"]['newton8']['T']==self.est_newton(charge_scale)
        assert s["segments"]['monomial8']['T']==self.est_monomial()
        assert s["segments"]['locator8']['T']==8007
        return [[self.v[j] for j in w] for w in self.X+self.G],s
    def est_newton(self,c):
        return 34*15+(217-34)+(217-28)*(12+3+4+c)+28*(12+12)
    def est_monomial(self):
        return 34*15+(189-34)+sum((35-d)*(3+24) for d in range(1,6))+29*13

class Tower(Rolling):
    aligned=True
    def controlled_const(self,w,c,ctrl,rev):
        ex,tap=companion8(c)
        for i,j in ex[::-1]:self.cx(w[i],w[j])
        for k in (0,3,6,9):
            def fix():self.ccx(ctrl,w[k],w[k+tap])
            if rev:fix()
            for j in ((1,2) if rev else (2,1)):self.ctrl_swap(ctrl,w[k+j-1],w[k+j])
            if not rev:fix()
        for i,j in ex:self.cx(w[i],w[j])
    def linear_product(self,ctrl,x,y,inv=False):
        assert len(set(ctrl+x+y))==len(ctrl)+24
        W=ctrl+[None]*(7-len(ctrl))+x+y
        for i,j,k,prep,undo in PLANS[2 if len(ctrl)==2 else int(inv)]:
            for a,b in prep:self.cx(W[a],W[b])
            self.ccx(W[i],W[j],W[k])
            for a,b in undo:self.cx(W[a],W[b])
    def paid_transfer(self,i,d,split):
        x=self.G[i];y=self.alloc(12)
        with ExitStack() as stack:
            w={1:d[0],2:d[1],4:d[2]}
            for m in (3,5,6):
                low=m&-m;w[m]=stack.enter_context(self.and_bit(w[low],w[m^low]))
            mons=[w[k] for k in range(1,7)]
            self.linear_product(mons if split else d,x,y,inv=split)
            for src,dst in zip(x,y,strict=True):
                self.cx(src,dst);self.cx(dst,src);self.cx(src,dst)
            u=d if split else mons
            for z,t in zip(y,PAYS[int(not split)],strict=True):
                self.measure(z)
                for k,l in t:self.pay(u[k],x[l])
                self.finish_measure()
    def newton8(self,split):
        for i,j,e in self.sweep(split,True,7):
            if not split:self.add_scaled(self.G[i],self.G[i+1],e)
            if j-i==7:self.controlled_const(self.G[i],7,e,split)
            elif j-i==6:
                # The only nonzero sources with this gap have a difference of 6 or 7.
                c=m8(7,IV[6])
                if not split:self.controlled_const(self.G[i],6,e,False)
                self.cx(self.X[i][0],self.X[j][0])
                with self.and_bit(e,self.X[j][0]) as bit:self.controlled_const(self.G[i],c,bit,split)
                self.cx(self.X[i][0],self.X[j][0])
                if split:self.controlled_const(self.G[i],6,e,True)
            else:
                with self.conditional_bits(i,j,e) as d:self.paid_transfer(i,d,split)
            if split:self.add_scaled(self.G[i],self.G[i+1],e)
        self.mark("newton8")
    def mono8(self,split):
        for i,j,e in self.sweep(split,False,6):
            if j-i==6:
                with self.and_bit(e,self.X[i][0]) as bit:self.add_scaled(self.G[j],self.G[j-1],bit)
            else:
                with ExitStack() as stack:
                    d=[stack.enter_context(self.and_bit(e,u)) for u in self.X[i][:2 if j-i>=4 else 3]]
                    self.linear_product(d,self.G[j],self.G[j-1])
        self.mark("monomial8")
    def est_newton(self,c):
        return 34*15+(217-34)+160*(12+3+3+24)+29*(12+25)+28*(12+12)
    def est_monomial(self):
        return 34*15+(189-34)+99*(3+24)+61*(2+20)+29*13

def main():
    proof();fast='--fast' in sys.argv
    rows=[]
    for cls in (Rolling,Tower):
        data,a=(samples(fast) if cls.aligned else read9(fast));n=len(data)
        local=pack(a);expected=pack(data)
        out,down=cls(local,n).run(9,True)
        assert out==expected
        back,up=cls(out,n).run(9,False)
        assert back==local
        for split,src,bill in ((True,local,down),(False,out,up)):
            trial=[[v&((1<<64)-1) for v in w] for w in src]
            small,part=cls(trial,64).run(9,split)
            for key in ['ledger_sha256','T','Q','ops']:assert bill[key]==part[key]
        print('VERIFIED',cls.__name__,n,down['T'],up['T'],down['Q'],up['Q'],flush=True)
        rows.append(dict(mode=cls.__name__,weighted=102400,directed=n-102400,forward=down,inverse=up,T_both=down['T']+up['T'],
            HMR_weighted=(down['ops']['HMR']+up['ops']['HMR'])*102400,sha_leaves=sha(data),
            sha_frontier=sha(a),errors=0,unpaid_HMR=0))
        del data,a,out,local,expected,back
    if not fast:save("roll.json",dict(scope="Fixed circuit from a local depth-nine state, power and tower alternatives. No prefix-producing gates included.",rows=rows,
        peak_RSS_bytes=psutil.Process().memory_info().peak_wset))
if __name__=="__main__":main()
