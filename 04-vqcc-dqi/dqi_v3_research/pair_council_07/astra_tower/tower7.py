# SPDX-License-Identifier: Apache-2.0
"""Local direct h6 -> h9, fixed gates and no reads of simulated data in the schedule."""
from bitops import *
from cubic import Cardano
SQ6=forms(6,sq)
CSQ=forms(3,lambda x:mul(C,sq(x)))
AS_MULT=tuple((sum(((sq(1<<j)&b).bit_count()&1)<<j for j in range(6)),a,apply(AS,w)>>1) for a,b,w in T6)

class Tower(Cardano):
    def flag(self,e,s,y,old=None):
        # The high difference is read from s at the parent, from both children at the exit.
        hi=s[3:]
        if y is not None:self.add(y[3:],hi)
        with self.neg(hi),self.chain(hi) as same,self.neg([same]):
            if old is None:
                h,=self.get(1);self.ccx(e,same,h)
            else:
                self.pay([old],[((e,same),1)]);h=None
        if y is not None:self.add(y[3:],hi)
        return h
    def quadratic(self,d,r,p,b,x):
        # x ^= shift. d=e*s and r=d^(-1), including zero. z has implicit bit 0 equal to 0.
        z=self.get(5);self.product(r,p,z,AS_MULT)
        tmp=self.get(6)
        self.product(d,z,tmp,tuple((a,b>>1,w) for a,b,w in T6))
        self.mad(b,tmp[:3],x[:3])
        self.pay(tmp[:3],bill(d,z,lambda s,t:mul(s,t<<1)&7))
        y=tmp[3:]
        self.add(y,x[3:])
        # Pick the root with smaller projection. The three top-bit indicators sum to b.
        with self.neg([d[5]]),self.both(d[5],d[4]) as m:
            self.x(d[5])
            terms=[((d[5],y[2]),1),((m,y[1]),1),((b,y[0]),1),
                   ((m,y[0]),1),((d[5],y[0]),1)]
            self.cx(d[5],b);self.cx(m,b)
            k,=self.get(1)
            for u,v in ((d[5],y[2]),(m,y[1]),(b,y[0])):self.ccx(u,v,k)
            self.cx(m,b);self.cx(d[5],b)
            self.mad(k,d,x)
            self.pay([k],terms)
            self.x(d[5])
        self.pay(y,bill(d,z,lambda s,t:mul(s,t<<1)>>3))
        self.pay(z,bill(r,p,lambda v,w:apply(AS,mul(sq(v),w))>>1))
    def amplitude(self,d,r,b,x,g,t,rev):
        if not rev:self.shear(x,t,g)
        if rev:self.mad(b,g,t)
        # With collisions d,r lie in F8. Only the low three bits need masking.
        with self.temp(3,gate(b,d[:3])) as f,self.temp(3,gate(b,r[:3])) as fi:
            for w in (f,fi):self.x(w[0]);self.cx(b,w[0])
            den=f+d[3:];recip=fi+r[3:]
            self.scale(den if rev else recip,recip if rev else den,g)
            for w in (fi,f):self.cx(b,w[0]);self.x(w[0])
        if rev:self.shear(x,t,g)
        if not rev:self.mad(b,g,t)
    def shift(self,e,b,y):
        return gate(b,y[:3])+gate(e,y[3:],[8,16,32])
    @contextmanager
    def tie(self,e,b):
        self.cx(b,e)
        yield e
        self.cx(b,e)
    def fuse(self,e,b,d,p,x,rev):
        # Projection coincidence: the low product stored at the child is p_lo+C*u^2.
        if not rev:
            self.linear(x[3:],p[:3],CSQ)
            with self.tie(e,b) as same:self.mad(same,p[:3],x[:3])
            self.linear(x[3:],p[:3],CSQ)
            self.exchange(p,x,e)
            with self.temp(6,self.shift(e,b,p)) as r, self.tie(e,b) as same:
                self.pay(x,lin(r,SQ6)+bill(d,r,mul)+gate(same,p[:3]))
        else:
            t=self.get(6);self.linear(x,t,SQ6);self.product(d,x,t)
            with self.tie(e,b) as same:self.mad(same,p[:3],t[:3])
            self.exchange(p,t,e)
            self.add(x,t)
            self.linear(x[3:],p[:3],CSQ)
            with self.tie(e,b) as same:self.pay(t[:3],gate(same,p[:3]))
            self.linear(x[3:],p[:3],CSQ)
            self.drop(t[3:])
    def pair(self,e,i,rev):
        p,s=self.D[i:i+2]
        self.label='pair.flags'
        b=self.flag(e,s,p if rev else None)
        if rev:self.apply_terms(s,self.shift(e,b,p))
        with self.temp(6,gate(e,s)) as d:
            self.label='pair.inv_shared'
            with self.inverse(d) as r:
                self.label='pair.locator'
                x=self.get(6)
                if rev:self.apply_terms(x,self.shift(e,b,p))
                else:self.quadratic(d,r,p,b,x)
                self.label='pair.numerator'
                self.amplitude(d,r,b,x,self.G[i],self.G[i+1],rev)
                self.label='pair.locator'
                self.fuse(e,b,d,p,x,rev)
                if rev:
                    self.quadratic(d,r,p,b,x)
                    self.drop(x)
                self.label='pair.inv_shared'
            self.label='pair.flags'
        if not rev:self.apply_terms(s,self.shift(e,b,p))
        self.flag(e,s,None if rev else p,b)
    def windows(self,m,rev,starts=None):
        self.label='boundary'
        active={}  # compile-time map of public edges to currently allocated wire indices
        for i in (range(36-m) if starts is None else starts):
            need=range(max(0,i-1),min(34,i+m))
            for j in list(active):
                if j not in need:self.bound(j,active.pop(j))
            for j in need:
                if j not in active:active[j]=self.bound(j)
            with self.active(active,i,m) as e:
                if m==2:self.pair(e,i,rev)
                elif m==3:self.triple(e,i,rev)
                else:raise ValueError(m)
                self.label='boundary'
        for j in sorted(active):self.bound(j,active[j])
        assert len(self.free)==36
    def pads(self,undo):
        # Make a temporary run of 63 prefixes. On the forward walk P[i+3]==0 implies
        # all ORIGINAL earlier P were zero, so a preceding 63 must be a sentinel.
        # Leave at least three unmarked slots in the zero parent. The gate ignores P[i].
        self.label='padding'
        for i in (range(31,-1,-1) if undo else range(32)):
            zero=self.D[i]+self.X[i+3][6:]
            ones=self.X[i-1][6:] if i else []
            w=self.X[i][6:]
            with self.neg(zero),self.chain((ones+zero)[:-1]) as f:
                for v in w[1:]:self.cx(w[0],v)
                self.ccx(f,zero[-1],w[0])
                for v in w[1:]:self.cx(w[0],v)
    def two_or_three(self,rev):
        self.pads(False)
        self.label='boundary'
        edges={}
        for j in range(1,35):
            need=range(max(0,j-3),min(34,j+1))
            for q in list(edges):
                if q not in need:self.bound(q,edges.pop(q))
            for q in need:
                if q not in edges:edges[q]=self.bound(q)
            end=[edges[j]] if j<34 else []
            # e is the only persistent gate control besides the at most four edge tests.
            if j==1:
                with self.active(edges,0,2) as e:
                    self.pair(e,0,rev);self.label='boundary'
                continue
            def toggle_pair(e):
                with self.neg([edges[j-2]]),self.chain([edges[j-1]]+end) as g:
                    self.ccx(g,edges[j-2],e)
            with self.active(edges,j-2,3) as e:
                if not rev:
                    self.label='triple.isolate'
                    self.isolate(e,j-2,False)
                    self.label='triple.numerator'
                    self.split_num(e,j-2,False)
                else:self.rejoin(e,j-2,True)
                self.label='boundary';toggle_pair(e)
                self.pair(e,j-1,rev)
                self.label='boundary';toggle_pair(e)
                if rev:
                    self.label='triple.numerator'
                    self.split_num(e,j-2,True)
                    self.label='triple.isolate'
                    self.isolate(e,j-2,True)
                else:self.rejoin(e,j-2,False)
                self.label='boundary'
        for q in sorted(edges):self.bound(q,edges[q])
        self.pads(True)
        assert len(self.free)==36
    def full_root_xor(self,d,r,p,x):
        # Used only with the alternative input cut. Sort all six bits, including ties in pi.
        z=self.get(5);self.product(r,p,z,AS_MULT)
        tmp=self.get(6)
        self.product(d,z,tmp,tuple((a,b>>1,w) for a,b,w in T6))
        self.add(tmp,d)
        with self.greater(tmp,d) as k:
            self.add(tmp,d)
            self.add(tmp,x);self.mad(k,d,x)
            self.add(tmp,d)
        self.add(tmp,d)
        self.pay(tmp,bill(d,z,lambda s,t:mul(s,t<<1)))
        self.pay(z,bill(r,p,lambda v,w:apply(AS,mul(sq(v),w))>>1))
    def fixed_blocks(self,rev):
        # The input is different from h6: 0 is a singleton. The blocks (1,2), ...,
        # (33,34) are split at every prefix boundary, and also at each public block edge.
        for i in range(1,35,2):
            self.label='blocks.eq'
            e=self.bound(i)
            p,s=self.D[i:i+2]
            g,t=self.G[i:i+2]
            self.label='blocks.s'
            if rev:self.mad(e,p,s)
            d=self.create(6,gate(e,s))
            self.label='blocks.inv'
            with self.inverse(d) as r:
                self.label='blocks.locator'
                x=self.get(6)
                if rev:self.mad(e,p,x)
                else:self.full_root_xor(d,r,p,x)
                self.label='blocks.numerator'
                if rev:self.mad(e,g,t)
                else:self.shear(x,t,g)
                for w in (d,r):self.cx(e,w[0]);self.x(w[0])
                self.scale(d if rev else r,r if rev else d,g)
                for w in (d,r):self.x(w[0]);self.cx(e,w[0])
                if rev:self.shear(x,t,g)
                else:self.mad(e,g,t)
                self.label='blocks.locator'
                if not rev:
                    self.add(x,s);self.exchange(p,x,e)
                    self.pay(x,gate(e,p,SQ6)+bill(d,p,mul))
                else:
                    v=self.get(6)
                    self.product(d,x,v);self.linear(x,v,SQ6)
                    self.exchange(p,v,e);self.add(x,v);self.drop(v)
                    self.full_root_xor(d,r,p,x);self.drop(x)
                self.label='blocks.inv'
            self.pay(d,gate(e,s)+([] if rev else gate(e,p)))
            self.label='blocks.eq'
            self.bound(i,e)
        assert len(self.free)==36

