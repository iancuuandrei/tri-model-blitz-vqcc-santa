"""Reconstruct the evicted symbol using three adjacent Hankel constraints."""
from contextlib import contextmanager, ExitStack
from optimized import Packed


class Slim(Packed):
    def completed_delta(self, u,z,h0,dst,erase=False):
        # Only the first three low coefficients are used for symbol recovery.
        return

    def tag_tail(self,j,u,h,out,offset,delta=None):
        """Uncompute the truncated correlation mu(x^(j+offset) U), omitting h[<=j]."""
        mask=self.measure(out)
        for i,b in enumerate(u):
            if j<j+offset+i<=2*j+1:
                self.product_phase(b,h[j+offset+i],mask)
        if delta is not None:
            self.zvec(delta,mask)

    def back_correlations(self,j,u,h):
        from filters import factors
        count=min(3,j+1)
        ts=[self.alloc() for _ in range(count+2)]
        # First count formal h entries and the last are zero-padded.
        # The remaining j+1 entries are h[j+1] ... h[2j+1].
        for a,b,c in factors(self.F,len(u),len(ts)):
            weights=c[count:-1]
            if any(weights):
                self.filter_product(u,h[j+1:2*j+2],ts,a,weights,b)
        return list(reversed(ts[:count])),ts[-2],ts[-1]

    def recover(self,j,u,h,tails,d):
        self.add(d,tails[0])
        with ExitStack() as stack:
            rotations=[]
            for i in reversed(range(len(tails)-1)):
                flag=stack.enter_context(self.pivot([u[i]]))
                for row in (u,tails):
                    for x,y in zip(row[i],row[i+1]):
                        self.cswap(flag,x,y)
                        rotations.append((flag,x,y))
            with self.reciprocal(u[0]) as inv:
                h[j]=self.alloc()
                self.product(tails[0],inv,h[j])
            for args in reversed(rotations):
                self.cswap(*args)
        for i,t in enumerate(tails):
            self.tag_tail(j,u,h,t,-i,d if i==0 else None)

    def retreat(self,j,new,old,h,delayed):
        if j==0:
            return super().retreat(j,new,old,h,delayed)
        self.tag('transposed moments')
        mh,md,mt,ma=delayed
        u,v=old,new[:-2]
        second,top=new[-2:]
        self.orient(u,v+[second],top)
        tails,f,third=self.back_correlations(j,u,h)
        self.zvec(third,mt)
        d=self.alloc()
        with self.reciprocal(top) as inv:
            self.add(inv,d)
        with self.zero(u[-1]+u[-2]) as stopped:
            self.gate_word(stopped,second,d)
        self.recover(j,u,h,tails,d)
        self.zvec(h[j],mh)
        self.zvec(d,md)
        aux=self.auxiliary(top,second,d,third)
        self.zvec(aux,ma)
        self.tag('reverse filter')
        # Trade one dot product at the highest degree for a lower peak.
        replay=j==self.t-1 and self.m==12
        if replay:
            self.tag_tail(j,u,h,f,1)
        recycle=j>=self.t-2 and self.m==12
        if recycle:
            mask=self.measure(d)
            for i,x in enumerate(u):
                self.product_phase(x,h[j+i],mask)
        mm=self.update(u,v,top,second,aux)
        sq=self.F.sq(self.m)
        self.product_phase(top,third,mm,left=sq)
        self.tag_tail(j,u,h,third,2)
        if recycle:
            d=self.alloc()
            with self.reciprocal(top) as inv:
                self.add(inv,d)
            with self.zero(u[-1]+u[-2]) as stopped:
                self.gate_word(stopped,second,d)
        self.product_phase(second,d,mm,left=sq)
        self.tag('coefficient cleanup')
        if replay:
            f=self.alloc()
            for i,x in enumerate(u):
                self.product(x,h[j+1+i],f)
        ms=self.measure(second)
        with self.zero(u[-1]+u[-2]) as stopped:
            self.gate_word(stopped,d,ms,True)
        self.product_phase(top,f,ms,left=sq)
        self.tag_tail(j,u,h,f,1)
        mask=self.measure(top)
        with self.reciprocal(d) as inv, self.zero(u[-1]+u[-2]) as stopped:
            self.x(stopped)
            self.gate_word(stopped,inv,mask,True)
            self.x(stopped)
        mask=self.measure(d)
        for i,x in enumerate(u):
            self.product_phase(x,h[j+i],mask)
        return u,v

