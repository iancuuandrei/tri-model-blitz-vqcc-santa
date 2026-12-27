# SPDX-License-Identifier: Apache-2.0
"""A fused lift using Laurent coefficients at infinity during the inverse sweep."""
from contextlib import contextmanager, ExitStack
from lagrange import Lagrange


class Residual(Lagrange):
    @contextmanager
    def ratio(self,b,a,ia):
        with self.dot([(b[0],ia)]) as p:
            with self.dot([(p,a[1])],[b[1]]) as s:
                with self.dot([(s,ia)]) as q:
                    yield p,q

    def eliminate(self,b,a,ia,rows,back):
        if len(a)>1:
            with self.ratio(b,a,ia) as coeff:
                self.convolve(a[1:],coeff,b[2:],1)
        for t in rows:
            if not back:
                t[0] = self.rescale(t[0],ia,a[0])
            for x,y in zip(a[1:],t[1:],strict=True):
                self.product(t[0],x,y)
            if back:
                t[0] = self.rescale(t[0],a[0],ia)

    def transfer(self,b,a,ia,rows,offset,prior,back):
        """One new Laurent coefficient per lane, all earlier ones unchanged."""
        j = offset
        m = len(a)
        def project():
            if m>1:
                for t in rows:
                    with self.dot(list(zip(a[1:],t[j+1:],strict=True))) as z:
                        self.product(ia,z,t[j])
        if back:
            project()
        with ExitStack() as stack:
            if prior is not None:
                flag,hi,lo = prior
                # During the second half of a degree-two division the nominal
                # leading coefficient of b vanishes. The first step has it.
                self.gate(flag,hi,b[0])
            ib = stack.enter_context(self.reciprocal(b[0]))
            def delay():
                if prior is None:
                    return
                if not back:
                    for t in rows:
                        self.swap(flag,t[j-1],t[j])
                with self.dot([(lo,ib)] + ([(a[1],ia)] if m>1 else [])) as corr:
                    with self.select(corr,flag) as conditional:
                        for t in rows:
                            self.product(conditional,t[j],t[j-1])
                if back:
                    for t in rows:
                        self.swap(flag,t[j-1],t[j])
            if not back:
                delay()
            for t in rows:
                t[j] = self.rescale(t[j],b[0],ib) if back else self.rescale(t[j],ib,b[0])
            if back:
                delay()
        if prior is not None:
            self.gate(flag,hi,b[0])
        if not back:
            project()

    def pivot_inverse(self,a,m):
        return self.reciprocal(a)

    def convert(self,b,a,rows,j,prior,back):
        """Fold the forward and inverse Euclidean recurrences into one stack."""
        m = len(a)
        self.stage = 'Pivot'
        gap = self.predicate(a[0]) if m>1 else None
        self.slide(a,gap)
        pad = self.predicate(a[0])
        self.cx(pad,a[0][0])
        def run(ascending):
            with self.pivot_inverse(a[0],m) as ia:
                if ascending == back:
                    self.stage = 'Residue'
                    r = [t[j:] for t in rows]
                    self.eliminate(b,a,ia,r,back)
                    for t,z in zip(rows,r):
                        t[j:] = z
                else:
                    self.stage = 'Lift moments'
                    self.transfer(b,a,ia,rows,j,prior,back)
                    self.stage = 'Residue'
                    self.eliminate(b,a,ia,[],back)
        run(False)
        self.stage = 'Pivot'
        if m>1:
            for x,y in zip(a,b[2:]):
                self.swap(gap,x,y)
            self.slide(a,gap,True)
            self.convert(a,b[2:],rows,j+1,(gap,b[0],b[1]),back)
            self.stage = 'Pivot'
            self.slide(a,gap)
            for x,y in zip(a,b[2:]):
                self.swap(gap,x,y)
        run(True)
        self.stage = 'Pivot'
        self.cx(pad,a[0][0])
        self.clear_predicate(a[0],pad)
        if gap is not None:
            self.slide(a,gap,True)
            self.clear_predicate(a[0],gap)

    def residues(self,u,rows,back):
        a = u[3::2]
        top = self.alloc()
        self.x(top[0])
        b = [top] + u[2::2]
        self.stage = 'Even-odd split'
        for x,y in zip(b[1:],a,strict=True):
            self.product(u[1],x,y)
        self.convert(b,a,rows,0,None,back)
        self.stage = 'Even-odd split'
        for x,y in zip(b[1:],a,strict=True):
            self.product(u[1],x,y)
        self.x(top[0])
        self.release(top)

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
            for x,y in zip(u[2::2],h[-3::-2],strict=True):
                self.product(x,y,h[-1])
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

