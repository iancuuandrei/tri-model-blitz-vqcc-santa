# SPDX-License-Identifier: Apache-2.0
"""Bit planes on explicit live wires. Invertible CX basis changes are fused.
Each product of linear forms acts once on independent physical source/destination
spaces. Measured values are test oracles, never controls or subsequent operands.
"""
from operator import xor
from functools import reduce
from collections import Counter,defaultdict
from field import *
ZERO=(0,)*12
@memo(None)
def prep(prog):
    return tuple((positions(a),positions(b),positions(z)) for a,b,z in prog if a and z)
@memo(None)
def plan_lin(mat):
    return rows(mat)
def xsum(planes,indices):
    a=planes[indices[0]]
    for i in indices[1:]:a^=planes[i]
    return a
def linear(x,matrix):
    return tuple(xsum(x,p) if p else 0 for p in plan_lin(matrix))
def cf(x,a,d=1):
    return x if a==d==1 else linear(x,const(a,d))
def rank(cols):
    piv={}
    for c in cols:
        while c:
            i=c.bit_length()
            if i not in piv:
                piv[i]=c
                break
            c^=piv[i]
    return len(piv)
assert rank(TO6)==rank(FROM6)==12

def binary(x,prog,k):
    y=[0]*k
    for a,b,z in prep(tuple(prog)):
        v=xsum(x,a)
        if b:v &= xsum(x,b)
        for i in z:y[i]^=v
    return tuple(y)
def mul12(x,y):
    # Each call represents either a product injection or its 12 independent signs.
    return binary(x+y,M12,12)
def plus(x,y):
    return tuple(map(xor,x,y))
def gauss(ch):
    return sum(bool(b) and a!=b for a,b,_ in ch)
def packed(a):
    assert a.dtype==np.uint16
    return [int.from_bytes(np.packbits((v>>j)&1,bitorder='little'),'little')
            for v in a.T for j in range(12)]
def unpacked(planes,n):
    out=np.zeros((n,len(planes)//12),np.uint16)
    for i,b in enumerate(planes):
        dec=np.unpackbits(np.frombuffer(b.to_bytes((n+7)//8,'little'),np.uint8),bitorder='little')[:n]
        out[:,i//12]^=dec.astype(np.uint16)<<(i%12)
    return out

class Machine:
    def __init__(self,a):
        self.n=len(a)
        self.one=(1<<len(a))-1
        self.v=packed(a)+[0]*36
        assert len(self.v)==876
        self.W=[tuple(range(12*i,12*i+12)) for i in range(70)]
        self.free=list(range(875,839,-1))
        self.peak=840
        self.live=set(range(840))
        self.money=defaultdict(Counter)
        self.name='init'
        self.k=self.alloc(6)
        self.p=None
        self.observed=Counter()
        self.pending=0
    def mark(self,label):
        self.name=label
    def count(self,key,n=1):
        self.money[self.name][key]+=n
    def alloc(self,n):
        assert len(self.free)>=n,(self.name,len(self.free),n)
        ids=tuple(self.free.pop() for _ in range(n))
        assert not self.live.intersection(ids) and all(self.v[i]==0 for i in ids)
        self.live.update(ids)
        self.peak=max(self.peak,len(self.live))
        return ids
    def drop(self,w):
        for i in reversed(w):
            assert i in self.live and i>=840 and self.v[i]==0,(self.name,i)
            self.free.append(i)
            self.live.remove(i)
    def get(self,w):
        assert self.live.issuperset(w)
        return tuple(self.v[i] for i in w)
    def put(self,w,v):
        assert self.live.issuperset(w)
        for i,b in zip(w,v,strict=True):self.v[i]=b
    def add(self,w,v):
        assert self.live.issuperset(w)
        for i,b in zip(w,v,strict=True):self.v[i]^=b
    def ccx(self,i,j,k):
        assert i!=j and k!=i and j!=k and {i,j,k}<=self.live
        self.v[k]^=self.v[i]&self.v[j]
        self.count('CCX')
    def cswap(self,a,b,z):
        assert not set(a).intersection(b) and z not in a+b and z in self.live
        assert self.live.issuperset(a+b)
        for i,j in zip(a,b,strict=True):
            c=(self.v[i]^self.v[j])&self.v[z]
            self.v[i]^=c
            self.v[j]^=c
        self.count('CSWAP',len(a))
    def cxmask(self,source,dest,z):
        for a,b in zip(source,dest,strict=True):self.ccx(a,z,b)
    def mc(self,controls,out,negative=()):
        """Target XOR conjunction. Compute and uncompute the AND ladder coherently."""
        assert len(set(controls+(out,)))==len(controls)+1
        assert self.live.issuperset(controls+(out,)) and set(negative)<=set(controls)
        for i in negative:self.v[i]^=self.one
        if not controls:self.v[out]^=self.one
        elif len(controls)==1:self.v[out]^=self.v[controls[0]]
        else:
            tmp=self.alloc(len(controls)-2)
            a=(controls[0],)+tmp
            for i,z in enumerate(tmp):self.ccx(a[i],controls[1+i],z)
            self.ccx(a[-1],controls[-1],out)
            for i in reversed(range(len(tmp))):self.ccx(a[i],controls[1+i],tmp[i])
            self.drop(tmp)
        for i in negative:self.v[i]^=self.one
    def nz(self,w,z):
        self.v[z]^=self.one
        self.mc(w,z,w)
    def eq(self,v,z,lo=0):
        self.mc(self.k[lo:],z,tuple(c for i,c in enumerate(self.k) if i>=lo and not v>>i&1))
    def le(self,v,z):
        """[k <= v] as disjoint aligned prefixes. For a terminal range use complement."""
        if v<0:return
        if v>=35:
            # Degree bounds are required only on the stated domain.
            self.v[z]^=self.one
            return
        start=v+1
        # Both ways exact in the six-bit space.
        if start.bit_count() <= (64-start).bit_count():
            while start:
                tail=start&-start
                start-=tail
                self.eq(start,z,tail.bit_length()-1)
        else:
            self.v[z]^=self.one
            while start<64:
                tail=start&-start
                self.eq(start,z,tail.bit_length()-1)
                start+=tail
    def reflect(self,t,z):
        # If z=1, complement followed by addition of t+2 gives t+1-k mod 64.
        for b in self.k:self.v[b]^=self.v[z]
        for j in range(6):
            if (t+2)>>j&1:
                for i in reversed(range(j,6)):self.mc((z,)+self.k[j:i],self.k[i])
    def measure(self,w):
        record=self.get(w)
        self.put(w,(0,)*len(w))
        self.count('HMR',len(w))
        self.pending+=len(w)
        self.drop(w)
        return record
    def settle(self,old,terms):
        # Each component is the complete coefficient of a separate formal result.
        assert len(old)==len(terms)
        for u,v in zip(old,terms):assert (u^v)==0,self.name
        self.pending-=len(old)
        self.count('signs_checked',len(old))
    def quad(self,w,z,prog):
        assert not set(w).intersection(z)
        val=binary(self.get(w),prog,len(z))
        self.add(z,val)
        self.count('CCX',gauss(prog))
    def inv6(self,w):
        # w is in the split B6 basis. Its two components are already GF(8) words.
        a=self.alloc(3)
        b=self.alloc(3)
        self.quad(w,a,T)
        self.quad(a,b,Z)
        u,v=w[:3],w[3:]
        self.add(u,self.get(v))   # conjugate, relative trace of basis element is 1
        for r in (u,v):
            y=self.alloc(3)
            self.quad(b+r,y,M3)
            self.quad(a+y,r,M3)
            assert not any(self.get(r))
            self.put(r,self.get(y))  # SWAP with a now zero register
            self.put(y,(0,)*3)
            self.drop(y)
        self.quad(b,a,Z)
        self.drop(a)
        self.quad(w,b,T)
        self.drop(b)
    def inv6_xor(self,x,out):
        a,b=self.alloc(3),self.alloc(3)
        self.quad(x,a,T)
        self.quad(a,b,Z)
        self.quad(x+b,out,W)
        self.quad(a,b,Z)
        self.quad(x,a,T)
        self.drop(b)
        self.drop(a)
    def inv12(self,x):
        a,b=self.alloc(6),self.alloc(6)
        self.quad(x,a,N)
        self.inv6_xor(a,b)
        self.put(x,linear(self.get(x),TO6))
        for r in (x[:6],x[6:]):
            y=self.alloc(6)
            self.quad(b+r,y,M6)
            self.quad(a+y,r,M6)
            assert not any(self.get(r))
            self.put(r,self.get(y))
            self.put(y,(0,)*6)
            self.drop(y)
        self.put(x,linear(self.get(x),FROM6))
        self.inv6_xor(b,a)
        self.drop(a)
        self.quad(x,b,N)
        self.drop(b)
    def gated_inverse(self,x,enable,out):
        r=self.alloc(6)
        self.quad(x,r,N)
        self.inv6(r)
        # 12+6+6+2+6=32 wires incl. flags. Gate the 6 inverse norm bits.
        s=self.alloc(6)
        self.cxmask(r,s,enable)
        self.quad(x+s,out,H)
        self.cxmask(r,s,enable)
        self.drop(s)
        self.inv6(r)
        self.quad(x,r,N)
        self.drop(r)
    def start_scalar(self):
        assert self.p is None
        self.p=self.alloc(12)
        self.v[self.p[0]]^=self.one
    def stop_scalar(self):
        self.v[self.p[0]]^=self.one
        self.drop(self.p)
        self.p=None
    def scale(self,items,divide):
        """No scalar copy. Several words may share one reversible inversion pair.
        For reverse value flow multiply by p or p^2, then pay using 1/p.
        """
        p=self.p
        assert not set(p).intersection(i for w,_ in items for i in w)
        if divide:self.inv12(p)
        records=[]
        for w,d in items:
            tmp=self.alloc(12)
            self.add(tmp,mul12(cf(self.get(p),1,d),self.get(w)))
            self.count('CCX',42)
            # Exchange the old and new registers before measurement.
            for i,j in zip(w,tmp):self.v[i],self.v[j]=self.v[j],self.v[i]
            records.append(self.measure(tmp))
        self.inv12(p)
        for (w,d),old in zip(items,records):
            self.settle(old,mul12(cf(self.get(p),1,d),self.get(w)))
        if not divide:self.inv12(p)
    def record(self):
        allops=sum(self.money.values(),Counter())
        assert not self.pending and self.p is None
        assert not any(self.v[840:])
        assert self.live==set(range(846))
        return dict(T=allops['CCX']+allops['CSWAP'],peak_Q=self.peak,ops=dict(allops),
                    categories={k:dict(v) for k,v in sorted(self.money.items())})
    def values(self):
        return unpacked(self.v[:840],self.n)

