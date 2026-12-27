"""Quadratic quotients for isolated zero Hankel pivots."""
from contextlib import contextmanager
from decoder import Decoder


class Lookahead(Decoder):
    @contextmanager
    def select(self, bit, a, b):
        """Temporary multiplexed word. A missing b is zero."""
        t=self.alloc()
        if b is not None:
            self.add(b,a)
        self.gate_word(bit,a,t)
        if b is not None:
            self.add(b,a)
        self.add(a,t)
        yield t
        self.add(a,t)
        m=self.measure(t)
        self.gate_word(bit,a,m,True)
        if b is not None:
            self.gate_word(bit,b,m,True)

    @contextmanager
    def lead(self,u):
        """A missing top word means there may be a two-degree jump."""
        if len(u)==1:
            yield None,u[0]
            return
        with self.zero(u[-1]) as skip:
            # u[-1] is zero whenever the lower word is selected.
            a=self.alloc()
            self.add(u[-1],a)
            self.gate_word(skip,u[-2],a)
            yield skip,a
            self.add(u[-1],a)
            self.gate_word(skip,u[-2],self.measure(a),True)

    def advance(self, j,u,v,h):
        self.tag('new coefficients')
        with self.lead(u) as (_,a), self.zero(a) as z:
            delta=self.alloc()
            for i,b in enumerate(u):
                self.product(b,h[j+i],delta)
            self.completed_delta(u,z,h[j],delta)
            top=self.alloc()
            self.toggle_top(u,z,delta,top)
            second=self.alloc()
            self.toggle_second(u,h,j,z,delta,top,second)
            mask=self.measure(delta)
            self.completed_delta(u,z,h[j],mask,True)
            for i,b in enumerate(u):
                self.product_phase(b,h[j+i],mask)
        delayed=self.measure(h[j])
        h[j]=None
        self.tag('forward recurrence')
        self.quotient(u,v,top,second,h)
        self.orient(u,v+[second],top)
        return v+[second,top],u,delayed

    def quotient(self,u,v,top,second,h):
        """C=V+(p*x+q)U or C=V+(p*x^2+q*x+r)U for a skipped degree."""
        j=len(v)
        if j==0:
            return
        with (self.lead(u) as (skip,a),
              self.select(skip,u[-2],u[-3] if j>1 else None) as b,
              self.reciprocal(a) as g):
            p=self.alloc()
            self.product(top,g,p)
            buf=self.alloc()
            self.add(second,buf)
            self.product(p,b,buf)
            q=self.alloc()
            self.product(buf,g,q)
            self.erase_qbuf(buf,p,b,second)
            with self.quadratic(u,h,skip,g,b,p,q,top,second) as r:
                for i,t in enumerate(v):
                    if i>=2:
                        self.product(r,u[i-2],t)
                    if i:
                        self.product(p,u[i-1],t)
                    self.product(q,u[i],t)
            # q = g*(second+p*b).
            buf=self.alloc()
            self.add(second,buf)
            self.product(p,b,buf)
            self.product_phase(buf,g,self.measure(q))
            self.erase_qbuf(buf,p,b,second)
            self.product_phase(top,g,self.measure(p))

    def erase_qbuf(self,buf,p,b,second):
        m=self.measure(buf)
        self.zvec(second,m)
        self.product_phase(p,b,m)

    @contextmanager
    def quadratic(self,u,h,skip,g,b,p,q,top,second):
        j=len(u)-1
        sq=self.F.sq(self.m)
        with self.moment(u[:-1],h,j+2) as third:
            buf=self.alloc()
            if j>=3:
                self.product(u[-4],p,buf)
            self.product(b,q,buf)
            self.product(top,third,buf,left=sq)
            with self.reciprocal(top) as d:
                self.product(second,d,buf,left=sq)
            raw=self.alloc()
            self.product(g,buf,raw)
            r=self.alloc()
            self.gate_word(skip,raw,r)
            for left,right in ((q,r),(p,r)):
                for x,y in zip(left,right):
                    self.cswap(skip,x,y)
            yield r
            for left,right in ((p,r),(q,r)):
                for x,y in zip(left,right):
                    self.cswap(skip,x,y)
            self.gate_word(skip,raw,self.measure(r),True)
            self.product_phase(g,buf,self.measure(raw))
            m=self.measure(buf)
            if j>=3:
                self.product_phase(u[-4],p,m)
            self.product_phase(b,q,m)
            self.product_phase(top,third,m,left=sq)
            with self.reciprocal(top) as d:
                self.product_phase(second,d,m,left=sq)

    def extra_moment(self,u,a,skip,other,delta):
        """Add [U(0)=0, degree active] * mu(x^j V) to the current moment."""
        j=len(u)-1
        sq=self.F.sq(self.m)
        with (self.reciprocal(a) as g,
              self.select(skip,u[-2],u[-3] if j>=2 else None) as b):
            # For a degree gap two, the needed previous moment is
            # (c + b^2/a)/a^2 instead of b/a^2.
            c=self.alloc()
            self.product(b,g,c,left=sq)
            if j>=3:
                self.add(u[-4],c)
            with self.select(skip,b,c) as x:
                corr=self.alloc()
                self.product(g,x,corr,left=sq)
                self.gate_word(other,corr,delta)
                self.product_phase(g,x,self.measure(corr),left=sq)
            m=self.measure(c)
            if j>=3:
                self.zvec(u[-4],m)
            self.product_phase(b,g,m,left=sq)

    def solve_and_clear(self,j,u,v,h,z,delta,a,skip):
        def solve():
            self.solve_symbol(j,u,h,delta)
            mask=self.measure(delta)
            for i,b in enumerate(u):
                self.product_phase(b,h[j+i],mask)
        if not self.repair or not j:
            solve()
            return
        with self.zero(u[0]) as low:
            self.x(z)
            with self.conjunction([low,z]) as other:
                self.x(z)
                with self.conjunction([low,z]) as stopped:
                    self.extra_moment(u,a,skip,other,delta)
                    for x,y in zip(u,v):
                        self.gate_word(other,y,x)
                    self.cx(stopped,u[0][0])
                    solve()
                    self.cx(stopped,u[0][0])
                    for x,y in zip(u,v):
                        self.gate_word(other,y,x)
                self.x(z)
            self.x(z)

    def retreat(self,j,new,old,h,delayed):
        self.tag('backward recurrence')
        u,v=old,new[:-2]
        second,top=new[-2:]
        self.orient(u,v+[second],top)
        self.quotient(u,v,top,second,h)
        self.tag('reconstruction')
        with self.lead(u) as (skip,a), self.zero(a) as z:
            delta=self.alloc()
            with self.reciprocal(top) as inv:
                self.add(inv,delta)
            self.gate_word(z,second,delta)
            self.toggle_second(u,h,j,z,delta,top,self.measure(second),True)
            self.toggle_top(u,z,delta,self.measure(top),True)
            self.solve_and_clear(j,u,v,h,z,delta,a,skip)
            self.zvec(h[j],delayed)
        return u,v

