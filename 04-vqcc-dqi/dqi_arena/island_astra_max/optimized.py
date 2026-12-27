"""Fused moment and three-tap update networks for the submission."""
from contextlib import contextmanager
from filters import Filters
from lookahead import Lookahead


class Packed(Filters,Lookahead):
    @contextmanager
    def pivot(self,u):
        """[U_j=0] in one bit. Temporarily reuse zero-test work below."""
        flag,=self.alloc(1)
        with self.zero(u[-1]) as z:
            self.cx(z,flag)
        yield flag
        with self.zero(u[-1]) as z:
            self.cx(z,flag)
        self.release([flag])

    def rotate(self,u,skip,reverse=False):
        for i in (reversed(range(min(2,len(u)-1))) if reverse else range(min(2,len(u)-1))):
            for x,y in zip(u[-1-i],u[-2-i]):
                self.cswap(skip,x,y)

    def update(self,u,v,top,second,aux):
        """Apply quotient taps with one polynomial evaluation tensor."""
        j=len(v)
        if not j:
            return
        with self.pivot(u) as skip:
            self.rotate(u,skip)
            with self.reciprocal(u[-1]) as inv:
                p=self.alloc()
                self.product(top,inv,p)
                buf=self.alloc()
                self.add(second,buf)
                self.product(p,u[-2],buf)
                q=self.alloc()
                self.product(buf,inv,q)
                self.erase_qbuf(buf,p,u[-2],second)
                if j>=3:
                    self.product(u[-4],p,aux)
                self.product(u[-2],q,aux)
                raw=self.alloc()
                self.product(inv,aux,raw)
                r=self.alloc()
                self.gate_word(skip,raw,r)
                for left,right in ((q,r),(p,r)):
                    for x,y in zip(left,right):
                        self.cswap(skip,x,y)
                self.rotate(u,skip,True)
                self.convolution(u,[q,p,r],v)
                self.rotate(u,skip)
                for left,right in ((p,r),(q,r)):
                    for x,y in zip(left,right):
                        self.cswap(skip,x,y)
                self.gate_word(skip,raw,self.measure(r),True)
                self.product_phase(inv,aux,self.measure(raw))
                mask=self.measure(aux)
                if j>=3:
                    self.product_phase(u[-4],p,mask)
                self.product_phase(u[-2],q,mask)
                buf=self.alloc()
                self.add(second,buf)
                self.product(p,u[-2],buf)
                self.product_phase(buf,inv,self.measure(q))
                self.erase_qbuf(buf,p,u[-2],second)
                self.product_phase(top,inv,self.measure(p))
            self.rotate(u,skip,True)
        return mask

    def front(self,j,u,h):
        d=self.alloc()
        f=self.alloc()
        third=self.alloc()
        self.correlations(u[:-1],h[j:2*j+2],[d,f,third])
        self.product(u[-1],h[2*j],d)
        self.product(u[-1],h[2*j+1],f)
        with self.lead(u) as (_,a), self.zero(a) as z:
            self.completed_delta(u,z,h[j],d)
            top=self.alloc()
            self.toggle_top(u,z,d,top)
            second=self.alloc()
            self.gate_word(z,d,second)
            self.product(top,f,second,left=self.F.sq(self.m))
        mf=self.measure(f)
        for i,a in enumerate(u):
            self.product_phase(a,h[j+1+i],mf)
        return top,second,d,third

    def auxiliary(self,top,second,d,third):
        aux=self.alloc()
        sq=self.F.sq(self.m)
        self.product(top,third,aux,left=sq)
        self.product(second,d,aux,left=sq)
        return aux

    def advance(self,j,u,v,h):
        if j==0:
            return super().advance(j,u,v,h)
        self.tag('fused moments')
        top,second,d,third=self.front(j,u,h)
        mh=self.measure(h[j])
        h[j]=None
        aux=self.auxiliary(top,second,d,third)
        # Defer the two dot-product masks and the quadratic coefficient's
        # measurement correction until the inverse pass regenerates them.
        md=self.measure(d)
        mt=self.measure(third)
        self.tag('forward filter')
        ma=self.update(u,v,top,second,aux)
        self.orient(u,v+[second],top)
        return v+[second,top],u,(mh,md,mt,ma)

    def retreat(self,j,new,old,h,delayed):
        if j==0:
            return super().retreat(j,new,old,h,delayed)
        self.tag('reverse filter')
        mh,md,mt,ma=delayed
        u,v=old,new[:-2]
        second,top=new[-2:]
        self.orient(u,v+[second],top)
        f=self.alloc()
        third=self.alloc()
        self.correlations(u[:-1],h[j+1:2*j+2],[f,third])
        self.product(u[-1],h[2*j+1],f)
        self.zvec(third,mt)
        d=self.alloc()
        with self.reciprocal(top) as inv:
            self.add(inv,d)
        aux=self.auxiliary(top,second,d,third)
        sq=self.F.sq(self.m)
        # The halted case has d=0 but may carry an arbitrary second.
        # Its correction uses the completed delta reconstructed below.
        self.product_phase(top,third,ma,left=sq)
        mm=self.update(u,v,top,second,aux)
        self.product_phase(top,third,mm,left=sq)
        self.product_phase(second,d,mm,left=sq)
        mm=self.measure(third)
        for i,b in enumerate(u[:-1]):
            self.product_phase(b,h[j+2+i],mm)
        self.tag('reconstruction')
        with self.lead(u) as (skip,a), self.zero(a) as z:
            self.gate_word(z,second,d)
            self.zvec(d,md)
            self.product_phase(second,d,ma,left=sq)
            ms=self.measure(second)
            self.gate_word(z,d,ms,True)
            self.product_phase(top,f,ms,left=sq)
            mf=self.measure(f)
            for i,b in enumerate(u):
                self.product_phase(b,h[j+1+i],mf)
            self.toggle_top(u,z,d,self.measure(top),True)
            self.solve_and_clear(j,u,v,h,z,d,a,skip)
            self.zvec(h[j],mh)
        return u,v

