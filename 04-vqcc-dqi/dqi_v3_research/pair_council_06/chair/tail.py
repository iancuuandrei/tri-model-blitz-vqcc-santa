# SPDX-License-Identifier: Apache-2.0
"""A complete reversible map between the local last-four-label polynomial nodes and leaves.
No queries to any root/gcd routine from the gate functions. The formula is one circuit for every input.
"""
from fixtures import HOME,R5,load,save,cohort,source,sha,pack,unpack,mul,matrix_ops,sys,np,psutil
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
import hashlib,struct,time,runpy
Machine=runpy.run_path(str(R5/'gemini_geometry'/'check.py'))['BitGateSim']
def price(ops):return sum(ops[k] for k in ('CCX','CCZ','CSWAP'))
def power(x,n):
    t=1
    while n:
        if n&1:t=mul(x,t)
        x=mul(x,x);n>>=1
    return t
THREE_HALVES=mul(3,power(2,4094))
assert mul(2,THREE_HALVES)==3
def apply(v,ops):
    for i,j in ops:v^=((v>>i)&1)<<j
    return v
@lru_cache(None)
def companion(c):
    # Multiplication by c in the power basis (1,c,...,c^11) is a rotation and a single fan-out.
    cols=[power(c,i) for i in range(12)]
    expand=matrix_ops(lambda b:cols[b.bit_length()-1])
    taps=apply(power(c,12),expand[::-1])
    assert taps&1 and taps>1
    for v in range(4096):
        w=apply(v,expand[::-1])
        new=((w<<1)&4095)^(taps if w>>11 else 0)
        assert apply(new,expand)==mul(c,v)
    return expand,[i for i in range(1,12) if (taps>>i)&1]

class Gates(Machine):
    def __init__(self,src,n):
        assert len(src)==70
        super().__init__([v for w in src for v in w],n,n_clean=36,base_live=840)
        words=[list(range(12*i,12*i+12)) for i in range(70)]
        self.X,self.G=words[:35],words[35:]
        self.segments={};self.last=Counter()
    def _ev(self,op,i=65535,j=65535,k=65535):
        self.o[op]+=1
        self.hash.update(struct.pack('<BHHH',self.kinds[op],i,j,k))
    def mark(self,label):
        assert not self.pending and len(self.free)==36 and all(not self.v[t] for t in self.free)
        o=self.o-self.last;self.last=self.o.copy()
        self.segments[label]=dict(T=price(o),HMR=o['HMR'],ops=dict(o))
    def ctrl_swap(self,ctrl,u,v):
        assert len({ctrl,u,v})==3 and not self.spare.intersection((ctrl,u,v))
        w=self.v;z=w[ctrl]&(w[u]^w[v]);w[u]^=z;w[v]^=z
        self._ev('CSWAP',ctrl,u,v)
    @contextmanager
    def and_bit(self,a,b):
        t=self.alloc();self.ccx(a,b,t)
        yield t
        self.remove_and(t,a,b)
    @contextmanager
    def same_prefix(self,i,j,width):
        # Numeric order implies that equality of endpoints covers the entire interval.
        a,b=self.X[i][width:],self.X[j][width:]
        for x,y in zip(a,b,strict=True):self.cx(x,y);self.x(y)
        stack=[b[0]]
        for x in b[1:]:
            u=self.alloc()
            self.ccx(stack[-1],x,u);stack.append(u)
        yield stack[-1]
        for x in b[:0:-1]:
            t=stack.pop();self.remove_and(t,stack[-1],x)
        for x,y in zip(a,b,strict=True):self.x(y);self.cx(x,y)
    def controlled_const(self,w,c,ctrl,rev):
        ex,taps=companion(c)
        for i,j in ex[::-1]:self.cx(w[i],w[j])
        def fix():
            p=w[taps[0]]
            for j in taps[1:]:self.cx(p,w[j])
            self.ccx(ctrl,w[0],p)
            for j in taps[1:]:self.cx(p,w[j])
        if rev:fix()
        for j in (range(1,12) if rev else range(11,0,-1)):self.ctrl_swap(ctrl,w[j-1],w[j])
        if not rev:fix()
        for i,j in ex:self.cx(w[i],w[j])
    def add_scaled(self,z,w,ctrl,shift=False):
        if shift:
            for i,j in DOUBLE:self.cx(z[i],z[j])
        for a,b in zip(z,w,strict=True):self.ccx(ctrl,a,b)
        if shift:
            for i,j in DOUBLE[::-1]:self.cx(z[i],z[j])
    def scale_delta(self,i,j,e,rev):
        # Active nonzero source and gap 2 imply high bit of the local difference is one.
        # Gap 3 then forces local labels 0 and 3. Padded zero sources always remain zero.
        g=self.G[i]
        if j==i+3:
            self.controlled_const(g,3,e,rev)
            return
        a=self.X[i];b=self.X[j]
        def by_high(h):
            if not rev:self.controlled_const(g,2,h,False)
            self.cx(a[0],b[0])
            with self.and_bit(h,b[0]) as bit:self.controlled_const(g,THREE_HALVES,bit,rev)
            self.cx(a[0],b[0])
            if rev:self.controlled_const(g,2,h,True)
        if j==i+2:by_high(e)
        else:
            self.cx(a[1],b[1])
            with self.and_bit(e,b[1]) as h:by_high(h)
            self.cx(a[1],b[1])
    def newton(self,rev):
        # Insert a rightmost factor into the Newton basis of the earlier points.
        edges=[(i,j) for j in range(1,35) for i in range(j-1,max(-1,j-4),-1)]
        for i,j in (reversed(edges) if rev else edges):
            with self.same_prefix(i,j,2) as e:
                if not rev:self.add_scaled(self.G[i],self.G[i+1],e)
                self.scale_delta(i,j,e,rev)
                if rev:self.add_scaled(self.G[i],self.G[i+1],e)
        self.mark('newton')
    def monomial(self,rev):
        # Add y_i * w_j to w_(j-1), in Horner order. A gap of 3 can only have y_i=0.
        pairs=[(i,j) for i in range(33,-1,-1) for j in range(i+1,min(i+3,35))]
        for i,j in (reversed(pairs) if rev else pairs):
            with self.same_prefix(i,j,2) as e:
                for bit in range(2 if j==i+1 else 1):
                    with self.and_bit(e,self.X[i][bit]) as ctrl:
                        self.add_scaled(self.G[j],self.G[j-1],ctrl,bit==1)
        self.mark('monomial')
    def locator(self,rev):
        for i in (range(33,-1,-1) if rev else range(34)):
            with self.same_prefix(i,i+1,2) as e:
                a=self.X[i];b=self.X[i+1]
                def acc():
                    for j in range(2):self.ccx(e,a[j],b[j])
                if not rev:acc()
                with self.and_bit(e,b[1]) as v:
                    if not rev:self.ccx(v,a[0],a[1])
                    with self.and_bit(v,b[0]) as u:self.ccx(u,a[1],a[0])
                    if rev:self.ccx(v,a[0],a[1])
                if rev:acc()
        self.mark('locator')
    def run(self,depth,split):
        if depth==11:
            for j in (range(34,0,-1) if split else range(1,35)):
                with self.same_prefix(j-1,j,1) as e:self.add_scaled(self.G[j-1],self.G[j],e)
            self.mark('two_labels')
        elif depth==10:
            if split:self.locator(True);self.monomial(True);self.newton(True)
            else:self.newton(False);self.monomial(False);self.locator(False)
        else:raise ValueError(depth)
        out=[[self.v[b] for b in w] for w in self.X+self.G]
        stats=self.stats()
        stats['segments']=self.segments
        assert stats['Q']<=876 and stats['HMR_lanes_checked']==self.n*self.o['HMR']
        assert stats['T']==sum(v['T'] for v in self.segments.values())
        if depth==11:assert stats['T']==34*(10+12)
        else:
            newton=34*(9+12+24+2)+33*(9+12+24+1)+32*(9+12+12)
            monomial=34*(9+2*13)+33*(9+13)
            locator=34*(9+6)
            assert stats['T']==newton+monomial+locator
        return out,stats

DOUBLE=matrix_ops(lambda x:mul(2,x))
def local_samples(fast):
    data=cohort(fast)
    if fast:a,b,_=source(data)
    else:
        f=load(HOME/'receipts'/'fixtures.json')
        assert sha(data)==f['sha_pairs']
        a,b=(np.load(HOME/'tmp'/f'{k}.npy',allow_pickle=False) for k in ['h10','h11'])
        assert sha(a)==f['sha_h10'] and sha(b)==f['sha_h11']
    return data,a,b
def run():
    fast='--fast' in sys.argv
    data,a,b=local_samples(fast)
    n=len(data);leaves=pack(data)
    rows=[]
    for depth,state in ((11,b),(10,a)):
        t=pack(state)
        result,split=Gates(t,n).run(depth,True)
        if result!=leaves:
            z=unpack(result,n)
            i=int(np.where(z!=data)[0][0])
            raise AssertionError((depth,i,data[i].tolist(),state[i].tolist(),z[i].tolist()))
        rev,merge=Gates(result,n).run(depth,False)
        assert rev==t and np.array_equal(unpack(rev,n),state)
        for mode,src,bill in ((True,t,split),(False,result,merge)):
            trial=[[v&((1<<64)-1) for v in w] for w in src]
            small,part=Gates(trial,64).run(depth,mode)
            for k in ['ledger_sha256','T','Q','ops']:assert bill[k]==part[k]
        print('VERIFIED',depth,n,split['T'],merge['T'],split['Q'],merge['Q'],split['ops']['HMR'],flush=True)
        rows.append(dict(depth=depth,input_sha256=sha(state),split=split,merge=merge,T_both=split['T']+merge['T'],
            checked_weighted_HMR=102400*(split['ops']['HMR']+merge['ops']['HMR'])))
    if fast:return
    save("tail.json",dict(scope="Two alternative complete fixed circuits from a local coordinate frontier to 35 raw pairs and back. No cost for producing the initial frontier included.",
        weighted=102400,directed=n-102400,sha_leaves=sha(data),rows=rows,value_errors=0,restoration_errors=0,
        unpaid_HMR=0,peak_RSS_bytes=psutil.Process().memory_info().peak_wset))
if __name__=="__main__":run()
