# SPDX-License-Identifier: Apache-2.0
"""In-place error interpolation from an odd-width locator and the last moments.

All polynomial rows here are descending. Reverse the physical locator, so
roots are inverse support points. Normalize the resulting leading coefficient.
For lambda=A(x^2)+x B(x^2), solve B*E = Omega mod lambda by reducing Omega
mod B, dividing two residues by A mod B, and lifting the solution. A common
power of x in A and B is harmless because zero is outside the evaluation set.
"""
from contextlib import contextmanager, ExitStack
from continuant import Continuant


class Lagrange(Continuant):
    def rescale(self, x, a, inverse):
        y = self.alloc()
        self.product(x,a,y)
        self.product(y,inverse,self.measure(x),phase=True)
        return y

    def shear(self, coeff, row, back=False):
        """Apply a unit triangular convolution, or reverse all the shears."""
        n = len(row)
        if n<2:
            return
        k = n//2
        if back:
            self.shear(coeff,row[:k],True)
        else:
            self.shear(coeff,row[k:])
        # The transposed short product takes n-1 field multiplications.
        self.moments(row[:k][::-1],coeff[:n-1],row[k:])
        if back:
            self.shear(coeff,row[k:],True)
        else:
            self.shear(coeff,row[:k])

    def predicate(self,a):
        f, = self.alloc(1)
        self.clear_predicate(a,f,False)
        return f

    def clear_predicate(self,a,f,free=True):
        with self.zero(a) as z:
            self.cx(z,f)
        if free:
            self.release((f,))

    def slide(self,a,f,back=False):
        if f is not None:
            for i in (reversed(range(len(a)-1)) if back else range(len(a)-1)):
                self.swap(f,a[i],a[i+1])

    def division(self,b,a,rows,flags=None):
        """One top elimination. A zero high term defers a quadratic quotient."""
        back = flags is not None
        m = len(a)
        assert len(b)==m+1
        if not back:
            gap = self.predicate(a[0]) if m>1 else None
            self.slide(a,gap)
            pad = self.predicate(a[0])
            self.cx(pad,a[0][0])
        else:
            gap,pad = flags

        def align(rev):
            if gap is not None:
                if rev:
                    self.slide(a,gap)
                for x,y in zip(a,b[2:]):
                    self.swap(gap,x,y)
                if not rev:
                    self.slide(a,gap,True)

        if back:
            align(True)
        with self.reciprocal(a[0]) as ia:
            if not back:
                b[0] = self.rescale(b[0],ia,a[0])
                if m>1:
                    self.product(b[0],a[1],b[1])
                b[1] = self.rescale(b[1],ia,a[0])
            if m>1:
                self.convolve(a[1:],b[:2],b[2:],1)
            for row in rows:
                if not back:
                    row[0] = self.rescale(row[0],ia,a[0])
                for x,y in zip(a[1:],row[1:],strict=True):
                    self.product(row[0],x,y)
                if back:
                    row[0] = self.rescale(row[0],a[0],ia)
            if back:
                b[1] = self.rescale(b[1],a[0],ia)
                if m>1:
                    self.product(b[0],a[1],b[1])
                b[0] = self.rescale(b[0],a[0],ia)
        if not back:
            align(False)
            return (gap,pad)
        self.cx(pad,a[0][0])
        self.clear_predicate(a[0],pad)
        if gap is not None:
            self.slide(a,gap,True)
            self.clear_predicate(a[0],gap)

    @contextmanager
    def select(self,a,f,active=True,unit=False):
        """Temporary a on the selected branch and either zero or one elsewhere."""
        if f is None:
            assert not active
            yield a
            return
        w = self.alloc()
        for phase in (False,True):
            if phase:
                yield w
                w = self.measure(w)
            if not active:
                self.linear(a,w,phase=phase)
            self.gate(f,a,w,phase)
            if unit:
                if active:
                    self.line(f'NEG if b{w[0]}') if phase else self.x(w[0])
                self.line(f'Z q{f} if b{w[0]}') if phase else self.cx(f,w[0])

    def lift(self,v,z,n,prev,gap,normal,extended,back):
        """Turn n (or n+1) high words into a product with v, adding into its tail.

        A pending gap delays all additions by one step. The next step uses
        one extra coefficient and an appended zero on the polynomial v.
        """
        def scale(i,pair):
            a,ia = pair
            z[i] = self.rescale(z[i],ia,a) if back else self.rescale(z[i],a,ia)

        def tail():
            if len(z)<=n:
                return
            with ExitStack() as stack:
                q = [stack.enter_context(self.select(x,gap,False)) for x in z[:n]]
                def rest():
                    if len(z)>n+1:
                        terms = list(q)
                        with ExitStack() as temp:
                            if prev is not None:
                                terms.append(temp.enter_context(self.select(z[n],prev)))
                            self.convolve(v[1:],terms,z[n+1:],n)
                if not back:
                    rest()
                    if extended:
                        scale(n,extended)
                for i,x in enumerate(q):
                    if n-i < len(v):
                        self.product(x,v[n-i],z[n])
                if back:
                    if extended:
                        scale(n,extended)
                    rest()

        if not back:
            tail()
            if n==2:
                scale(1,normal)
        if back:
            scale(0,normal)
        if n==2 and len(v)>1:
            with self.select(z[0],gap,False) as x:
                self.product(x,v[1],z[1])
        if back:
            if n==2:
                scale(1,normal)
            tail()
        else:
            scale(0,normal)

    def combine(self,v,z,rows,prev,gap,back):
        """Euclidean continuant and two right hand sides, sharing one multiplier."""
        def prepare(undo):
            if prev is None:
                return
            # Before a delayed step v=[p,q]+G_older and z=[0,c]+G_old.
            # Move [p,q,c] to z[:3] and right-pad the new v with zero.
            moves = [(z[0],v[0]), (z[1],v[1])]
            moves.extend(zip(v[1:],z[2:],strict=True))
            moves.extend(zip(v[:-1],v[1:],strict=True))
            moves.extend((row[0],row[1]) for row in rows)
            for x,y in (reversed(moves) if undo else moves):
                self.swap(prev,x,y)
        if back:
            self.slide(v,prev)
        else:
            prepare(False)
        with ExitStack() as stack:
            a = stack.enter_context(self.select(v[0],gap,False,True))
            ia = stack.enter_context(self.reciprocal(a))
            normal = (a,ia)
            extended = None
            if prev is not None:
                c = stack.enter_context(self.select(v[0],prev,True,True))
                ic = stack.enter_context(self.select(ia,prev,True,True))
                extended = (c,ic)
            for row in rows:
                self.lift(v,row,1,prev,gap,normal,extended,back)
            self.lift(v,z,2,prev,gap,normal,extended,back)
        if back:
            prepare(True)
        else:
            self.slide(v,prev,True)


    def residues(self,u,rows,back):
        d = len(u)//2-1
        self.stage = 'Euclidean descent'
        # B is monic. Subtract the constant quotient A[0], retaining
        # its wire separately. The leading 1 of B is the spare register.
        a = u[3::2]
        top = self.alloc()
        self.x(top[0])
        b = [top] + u[2::2]
        for x,y in zip(b[1:],a,strict=True):
            self.product(u[1],x,y)
        flags,quot = [],[]
        for j in range(d):
            r = [row[j:] for row in rows] if not back else []
            flags.append(self.division(b,a,r))
            for row,t in zip(rows,r):
                row[j:] = t
            quot.append(b[:2])
            b,a = a,b[2:]
        assert len(b)==1 and not a
        self.stage = 'Continuants of residues'
        g,v = [],[self.alloc()]
        self.x(v[0][0])
        for j,pair in enumerate(quot):
            z = pair+g
            r = [row[:j+1][::-1] for row in rows] if not back else []
            self.combine(v,z,r,flags[j-1][0] if j else None, flags[j][0],False)
            for row,t in zip(rows,r):
                row[:j+1] = reversed(t)
            g,v = v,z
        for j in reversed(range(d)):
            r = [row[:j+1][::-1] for row in rows] if back else []
            self.combine(g,v,r,flags[j-1][0] if j else None, flags[j][0],True)
            for row,t in zip(rows,r):
                row[:j+1] = reversed(t)
            quot[j] = v[:2]
            g,v = v[2:],g
        self.x(v[0][0])
        self.release(v[0])
        self.stage = 'Euclidean descent'
        for j in reversed(range(d)):
            b,a = quot[j]+a,b
            r = [row[j:] for row in rows] if back else []
            self.division(b,a,r,flags[j])
            for row,t in zip(rows,r):
                row[j:] = t
        for x,y in zip(b[1:],a,strict=True):
            self.product(u[1],x,y)
        self.x(b[0][0])
        self.release(b[0])
        u[2::2],u[3::2] = b[1:],a

    def interpolate(self,u,h,back):
        def numerator():
            self.stage = 'Numerator'
            if not back:
                self.shear(u[1:],h)
            for x,y in zip(u[2::2],h[2::2],strict=True):
                self.product(h[0],x,y)
            if back:
                self.shear(u[1:],h,True)

        def lift_value():
            self.stage = 'Lagrange lift'
            if back:
                self.shear(u[1:],h,True)
            for j in range(2):
                self.shear(u[2::2],h[j::2],not back)
            if not back:
                self.shear(u[1:],h)

        if back:
            lift_value()
            h[:] = h[-1:]+h[:-1]
        else:
            numerator()
        rows = [h[1::2],h[2::2]]
        if back:
            rows = [r[::-1] for r in rows]
        self.residues(u,rows,back)
        if not back:
            rows = [r[::-1] for r in rows]
        h[1::2],h[2::2] = rows
        if back:
            numerator()
        else:
            h[:] = h[1:]+h[:1]
            lift_value()

    def normalize(self,u,back):
        self.stage = 'Monic locator'
        with self.zero(u[0]) as z:
            self.cx(z,u[0][0])
            with self.reciprocal(u[0]) as ia:
                for i in range(1,len(u)):
                    u[i] = self.rescale(u[i],u[0],ia) if back else self.rescale(u[i],ia,u[0])
            self.cx(z,u[0][0])

    @contextmanager
    def lagrange(self,u,high):
        assert len(high)%2 and len(u)==len(high)+1
        self.normalize(u,False)
        h = high[::-1]
        self.interpolate(u,h,False)
        yield u,h
        self.interpolate(u,h,True)
        high[:] = h[::-1]
        self.normalize(u,True)

