# SPDX-License-Identifier: Apache-2.0
"""E2 and inverse. Conditional zero padding, equal weights and origin-free true nodes."""
from boolean import SQ, AS, Circuit

class E2(Circuit):
    def choose(self,y,u,t,f):
        # y without its low bit is the canonical section of z -> z^2+z.
        # Its missing bit selects the lower of two field elements, using
        # only the most significant nonzero bit of their difference u.
        c=self.product(y,0,u,0,omit_a=1)
        self.add(t,c)
        for i in u:self.x(i)
        E=[None]*12
        E[11]=u[11]
        for j in range(10,-1,-1):
            E[j]=self.alloc()
            self.ccx(E[j+1],u[j],E[j])
        # u=0 requires y=1 for one node, 0 for no nodes.
        self.x(f);self.ccx(E[0],f,y[0]);self.x(f)
        for j in range(11):
            self.cx(E[j+1],E[j])
            self.ccx(E[j],c[j],y[0])
            self.cx(E[j+1],E[j])
        self.x(E[11]);self.ccx(E[11],c[11],y[0]);self.x(E[11])
        for j in range(11):self.remove_and(E[j],E[j+1],u[j])
        for i in u:self.x(i)
        self.add(t,c)
        self.product(y,0,u,0,erase=c,omit_a=1)
    def translate(self,b,t):
        # On the promise, b and b+t are both nonzero whenever translation is active.
        f=self.alloc()
        self.zero_xor(b,f)
        self.x(f)
        self.add(t,b,f)
        self.x(f)
        self.zero_xor(b,f)
        self.release(f)
    def difference(self,R,S,f,reverse):
        # R = normalized second moment or u, S = R*u or u^2 + ab.
        self.x(f)
        if not reverse:self.scale(R,[S],True,ctrl=f)
        self.x(f)
        if not reverse:self.swap(R,S,f)
        self.linear(S,SQ)
        if not reverse:self.add(S,R,f)
        self.scale(S,[R],not reverse)
        if reverse:self.add(S,R,f)
        self.linear(S,SQ,True)
        if reverse:
            self.swap(R,S,f)
            self.x(f);self.scale(R,[S],False,ctrl=f);self.x(f)
    def affine(self,d,t,R,S,reverse):
        if not reverse:
            self.scale(d,[t,R,S],True)
            self.product(t,0,R,0,target=S)
        self.linear(t,SQ);self.add(t,R);self.linear(t,SQ,True)
        if reverse:
            self.product(t,0,R,0,target=S)
            self.scale(d,[t,R,S],False)
    def pair(self,d,t,y,u,f,reverse):
        if reverse:
            self.swap(y,u)
            self.scale(d,[t,y],True)
            self.x(y[0]);self.cx(f,y[0])
            self.scale(u,[y],False,ctrl=f)
            self.translate(u,t)
            self.scale(y,[u],True)
        else:
            self.scale(y,[u],False)
            self.translate(u,t)
            self.scale(u,[y],True,ctrl=f)
            self.x(y[0]);self.cx(f,y[0])
            self.scale(d,[t,y],False)
            self.swap(y,u)
    def solve(self,reverse=False):
        d,t,R,S=self.words
        f=self.alloc()
        self.zero_xor(d,f)
        self.swap(d,t,f)
        self.stage("prefix_chart")
        if not reverse:
            self.affine(d,t,R,S,False)
            self.stage("normalize")
            self.difference(R,S,f,False)
            self.stage("symmetric_pair")
            self.linear(R,AS,True)
            assert self.v[R[0]]==0
            self.choose(R,S,t,f)
            self.stage("order")
            self.pair(d,t,R,S,f,False)
            self.stage("payload")
        else:
            self.pair(d,t,R,S,f,True)
            self.stage("payload")
            self.choose(R,S,t,f)
            assert self.v[R[0]]==0
            self.linear(R,AS)
            self.stage("order")
            self.difference(R,S,f,True)
            self.stage("symmetric_pair")
            self.affine(d,t,R,S,True)
            self.stage("normalize")
        self.swap(d,t,f)
        self.zero_xor(d,f)
        self.release(f)
        self.stage("restore_chart")
        return [[self.v[j] for j in word] for word in self.words],self.result()
