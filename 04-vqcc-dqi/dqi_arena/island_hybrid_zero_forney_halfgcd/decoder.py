# SPDX-License-Identifier: Apache-2.0
"""A nine-point multiplicative transform and a mask-controlled Chien phase."""
from contextlib import contextmanager, ExitStack
from lagrange import Lagrange
from field import EXP, PUBLIC, apply, scale
from gates import synth


class Decoder(Lagrange):
    @contextmanager
    def butterfly(self, a, b, c):
        # omega=8 generates GF(4)* in the internal basis.
        self.linear(c,b)
        self.linear(a,c)
        self.linear(b,c,scale(8))
        self.linear(b,a)
        self.linear(c,b)
        yield a,c,b
        self.linear(c,b)
        self.linear(b,a)
        self.linear(b,c,scale(8))
        self.linear(a,c)
        self.linear(c,b)

    @contextmanager
    def times_constant(self, word, factor):
        col = scale(factor)
        out = self.transform(word,col)
        yield out
        if self.emit:
            for a,b in reversed(synth(col)[1]):
                self.cx(out[a],out[b])

    @contextmanager
    def nine(self, row):
        work = row[:9]
        for j in range(9,len(row)):
            self.linear(row[j],work[j%9])
        with ExitStack() as stack:
            for i in range(3):
                work[i::3] = stack.enter_context(self.butterfly(*work[i::3]))
            for i in (4,5,7,8):
                omega = EXP[455*(i//3)*(i%3)]
                work[i] = stack.enter_context(self.times_constant(work[i],omega))
            out = [None]*9
            for i in range(3):
                out[i::3] = stack.enter_context(self.butterfly(*work[i*3:i*3+3]))
            yield out
        for j in range(9,len(row)):
            self.linear(row[j],row[j%9])

    def phase_at(self,locator,weight,j,n):
        bit = self.bit
        with self.zero(locator) as root:
            if self.emit:
                # The last n/2 syndromes read backwards carry e_j * alpha^(n*j).
                matrix = tuple(apply(PUBLIC,x) for x in scale(EXP[(-n*j)%4095]))
                with self.times_public(weight,matrix) as word:
                    self.emit(''.join(f'CZ q{root} q{q} if b{12*j+k}\n' for k,q in enumerate(word)))
        self.bit = bit

    @contextmanager
    def times_public(self,word,cols):
        out = self.transform(word,cols)
        yield out
        for a,b in reversed(synth(cols)[1]):
            self.cx(out[a],out[b])

    def search(self,u,h):
        self.stage = 'Chien'
        n = len(h)*2
        if not self.emit:
            self.phase_at(u[0],h[0],0,n)
            self.t[self.stage] *= self.m
            return
        top = self.alloc()
        self.x(top[0])
        a,b = list(reversed([top]+u[1:])), h[::-1]
        if len(h)<9 or self.m!=4095:
            x,y = self.words(2)
            for j in range(self.m):
                for before in (True,False):
                    for row,t in ((a,x),(b,y)):
                        for k,w in enumerate(row):
                            self.linear(w,t,scale(EXP[(-j*k)%4095]))
                    if before:
                        self.phase_at(x,y,j,n)
            self.release(y)
            self.release(x)
        else:
            for i in range(455):
                with self.nine(a) as loc, self.nine(b) as wt:
                    for k in range(9):
                        self.phase_at(loc[k],wt[k],(-i-455*k)%4095,n)
                step = 1 if i<454 else -454
                for row in (a,b):
                    for k in range(1,len(row)):
                        row[k] = self.transform(row[k],scale(EXP[(step*k)%4095]))
            u[1:] = a[-2::-1]
            top = a[-1]
            h[:] = b[::-1]
        self.x(top[0])
        self.release(top)

    def run(self,t=35):
        h = self.begin(2*t)
        with self.solve(h) as (u,_,high):
            with self.lagrange(u,high) as (locator,weights):
                self.search(locator,weights)
            h[t:]=high
        self.finish(h)

