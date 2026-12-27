# SPDX-License-Identifier: Apache-2.0
"""A growing pair of continued-fraction denominators in ascending X powers.

The pair has determinant one with its (implicit) numerators. One vacant
degree allows a quadratic quotient. The inverse traversal restores a missing
moment from the low end of the active row.
"""
from contextlib import contextmanager, ExitStack
from field import sq
from gates import Circuit


class Continuant(Circuit):
    max_drops = 1

    def orient(self,u,v,top):
        with self.zero(top) as skip:
            for a,b in zip(u,v,strict=True):
                self.swap(skip,a,b)

    def filter(self,u,v,t,s,w):
        # The true leading coefficient is at j or j-1. Read the leading
        # triple in fixed slots, then put the row back before multiplying.
        j = len(v)
        with self.flag(u[-1]) as gap:
            def move(undo):
                for i in (reversed(range(min(2,j))) if undo else range(min(2,j))):
                    self.swap(gap,u[-1-i],u[-2-i])
            move(False)
            with self.reciprocal(u[-1]) as g, self.dot([(t,g)]) as p:
                buf = self.alloc()
                self.linear(s,buf)
                self.product(p,u[-2],buf)
                q = self.alloc()
                self.product(buf,g,q)
                b = self.measure(buf)
                self.z(s,b)
                self.product(p,u[-2],b,phase=True)
                if j>=3:
                    self.product(p,u[-4],w)
                self.product(q,u[-2],w)
                with self.dot([(w,g)]) as raw:
                    r = self.alloc()
                    self.gate(gap,raw,r)
                    self.swap(gap,r,q)
                    self.swap(gap,r,p)
                    move(True)
                    self.convolve(u[:-1],[q,p,r],v)
                    move(False)
                    self.swap(gap,r,p)
                    self.swap(gap,r,q)
                    self.gate(gap,raw,self.measure(r),True)
                m = self.measure(w)
                if j>=3:
                    self.product(p,u[-4],m,phase=True)
                self.product(q,u[-2],m,phase=True)
                with self.dot([(p,u[-2])],[s]) as buf:
                    self.product(buf,g,self.measure(q),phase=True)
            move(True)
        return m

    def phase_moment(self,u,h,j,q,offset):
        for i,a in enumerate(u):
            pos = j+i+offset
            if j < pos <= 2*j+1:
                self.product(a,h[pos],q,phase=True)

    def extra(self,t,s,d,g):
        w = self.alloc()
        self.product(t,g,w,sq())
        self.product(s,d,w,sq())
        return w

    def stop_key(self,u):
        return u[-1]+u[-2]

    def extra_step(self,u,v,h,t,s,w,f):
        """Specializations can extend the ordinary quadratic transition."""

    def advance(self,u,v,h):
        j = len(v)
        self.stage = 'moments'
        if j==0:
            with self.reciprocal(h[0]) as inv:
                t,s = self.words(2)
                self.linear(inv,t)
                self.product(t,h[1],s,sq())
            mask = self.measure(h[0])
            h[0] = None
            self.orient(u,[s],t)
            return [s,t],u,mask
        d,f,g = self.words(3)
        self.moments(u,h[j:2*j+2],[d,f,g])
        t,s = self.words(2)
        with self.flag(self.stop_key(u)) as stopped:
            with self.reciprocal(d) as a:
                self.linear(a,t)
                self.gate(stopped,a,t)
            self.gate(stopped,d,s)
            self.product(t,f,s,sq())
        if self.max_drops==2 and j>=2:
            w = self.extra(t,s,d,g)
            self.extra_step(u,v,h,t,s,w,f)
        self.phase_moment(u,h,j,self.measure(f),1)
        mh = self.measure(h[j])
        h[j] = None
        if self.max_drops!=2 or j<2:
            w = self.extra(t,s,d,g)
        md,mg = self.measure(d),self.measure(g)
        self.stage = 'forward quotient'
        mw = self.filter(u,v,t,s,w)
        self.orient(u,v+[s],t)
        return v+[s,t],u,(mh,md,mg,mw)

    def recover(self,u,h,tail,d):
        j = len(u)-1
        self.linear(d,tail[0])
        with ExitStack() as stack:
            pivot = []
            for i in range(len(tail)-2,-1,-1):
                f = stack.enter_context(self.flag(u[i]))
                for row in (u,tail):
                    self.swap(f,row[i],row[i+1])
                    pivot.append((f,row[i],row[i+1]))
            with self.reciprocal(u[0]) as inv:
                h[j] = self.alloc()
                self.product(tail[0],inv,h[j])
            for args in reversed(pivot):
                self.swap(*args)
        for i,a in enumerate(tail):
            mask = self.measure(a)
            if i==0:
                self.z(d,mask)
            self.phase_moment(u,h,j,mask,-i)

    def retreat(self,new,u,h,tape):
        self.stage = 'reconstruction'
        j = len(u)-1
        v,s,t = new[:-2],new[-2],new[-1]
        self.orient(u,v+[s],t)
        if j==0:
            with self.reciprocal(t) as a:
                h[0] = self.alloc()
                self.linear(a,h[0])
            self.z(h[0],tape)
            self.product(t,h[1],self.measure(s),sq(),phase=True)
            with self.reciprocal(h[0]) as a:
                self.z(a,self.measure(t))
            return u,v
        mh,md,mg,mw = tape
        n = min(j+1,3)
        block = self.words(n+2)
        self.moments(u,h[j+1:2*j+2],block,n)
        f,g = block[-2:]
        self.z(g,mg)
        d = self.alloc()
        with self.reciprocal(t) as a:
            self.linear(a,d)
        with self.zero(self.stop_key(u)) as stopped:
            self.gate(stopped,s,d)
        self.recover(u,h,block[:n][::-1],d)
        self.z(h[j],mh)
        self.z(d,md)
        w = self.extra(t,s,d,g)
        self.z(w,mw)
        if self.max_drops==2 and j>=2:
            self.extra_step(u,v,h,t,s,w,f)
        self.stage = 'inverse quotient'
        # High-degree steps release the moment registers before the quotient.
        if self.compact and j>=self.limit-2:
            self.phase_moment(u,h,j,self.measure(f),1)
            f = None
            self.phase_moment(u,h,j,self.measure(g),2)
            g = None
            mask = self.measure(d)
            for i,a in enumerate(u):
                self.product(a,h[j+i],mask,phase=True)
            d = None
        m = self.filter(u,v,t,s,w)
        self.stage = 'feedback'
        if d is None:
            d,f,g = self.words(3)
            self.moments(u,h[j:2*j+2],[d,f,g])
        self.product(t,g,m,sq(),phase=True)
        self.product(s,d,m,sq(),phase=True)
        self.phase_moment(u,h,j,self.measure(g),2)
        ms = self.measure(s)
        self.product(t,f,ms,sq(),phase=True)
        self.phase_moment(u,h,j,self.measure(f),1)
        with self.flag(self.stop_key(u)) as stopped:
            self.gate(stopped,d,ms,True)
            with self.reciprocal(d) as a:
                mt = self.measure(t)
                self.z(a,mt)
                self.gate(stopped,a,mt,True)
        mask = self.measure(d)
        for i,a in enumerate(u):
            self.product(a,h[j+i],mask,phase=True)
        return u,v

    @contextmanager
    def solve(self,h,compact=True):
        self.limit = len(h)//2
        self.compact = compact
        u,v = self.words(1),[]
        self.x(u[0][0])
        tape = []
        for j in range(self.limit):
            u,v,m = self.advance(u,v,h)
            tape.append(m)
        yield u,v,h[self.limit:]
        for m in reversed(tape):
            u,v = self.retreat(u,v,h,m)
        self.x(u[0][0])
        self.release(u[0])
