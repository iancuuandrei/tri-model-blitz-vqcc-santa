# SPDX-License-Identifier: Apache-2.0
"""A local cubic extractor over F64 using an Artin-Schreier step and F4."""
from bitops import *

R0,R1,R2=1^ETA^sq(ETA),ETA^sq(ETA),1^sq(ETA)
def scale4(t):return R0^(R1 if t&1 else 0)^(R2 if t&2 else 0)
assert all(pw(mul(pw(w,5),scale4(apply(TO4,pw(w,7)))),3)==w for w in {pw(v,3) for v in range(64)})
def adj_sq(b):
    return sum(((sq(1<<j)&b).bit_count()&1)<<j for j in range(6))
AS_DEP=tuple((a,adj_sq(b),apply(AS,w)>>1) for a,b,w in T6)
def trace4(x):return x^pw(x,4)^pw(x,16)
def tr7(a,b):return apply(TO4,trace4(mul(sq(a),b)))
def proj7():
    # Tr_64/4(w^2*w^5) = w^7. Pair coordinates with their trace-dual components.
    for j,k in enumerate(B4):
        left=forms(6,lambda x:apply(TO4,components(sq(x))[j]))
        right=forms(6,lambda x:apply(TO4,trace4(mul(k,x))))
        for a,b,m in t4(left,right,1):yield a,b,apply(TO4,m)
PROJ7=tuple(proj7())
def fifth():
    # (sum b_i*x_i)^5, with x_i^4=x_i in F4. The diagonal is linear.
    for i,bi in enumerate(B4):
        for j,bj in enumerate(B4[:i]):
            coeff=mul(bi,pw(bj,4))^mul(bj,pw(bi,4))
            for a,b,w in T2:yield a<<(2*i),b<<(2*j),mul(coeff,w)
FIFTH=tuple(fifth())
DIAG=forms(6,lambda x:acc(mul(pw(b,5),sq(u)) for b,u in zip(B4,components(x))))
def coordinate_gates(cols):
    # Gaussian elimination of a binary change of coordinates, expanded into CX.
    rows=[adj(cols,1<<j) for j in range(len(cols))]
    ops=[]
    def add(a,b):
        rows[b]^=rows[a];ops.append((a,b))
    for j in range(len(rows)):
        if not (rows[j]>>j)&1:
            i=next(i for i in range(j+1,len(rows)) if (rows[i]>>j)&1)
            add(i,j);add(j,i);add(i,j)
        for i in range(len(rows)):
            if i!=j and (rows[i]>>j)&1:add(j,i)
    assert rows==bits(len(rows))
    return ops[::-1]
BASIS_OPS=coordinate_gates(FROM64)
assert len(PROJ7)==len(FIFTH)==9
for x in range(64):
    y=apply(FROM64,x)
    assert apply(DIAG,x)^acc(v for a,b,v in FIFTH if (y&a).bit_count()%2 and (y&b).bit_count()%2)==pw(x,5)
    for z in bits(6):
        assert acc(v for a,b,v in PROJ7 if (x&a).bit_count()%2 and (z&b).bit_count()%2)==tr7(x,z)

def h3(t):return mul(t,sq(t))
def h5(t):return mul(t,sq(sq(t)))
def step3(a,b):return apply(AS,mul(a,sq(b)))>>1

class Cardano(Machine):
    def choose_w(self,a,b,e,discard=None):
        # z=A/B, u=AS(A*z^2). W=B*(1+u), or zero when B=0.
        with self.inverse(b) as bi:
            z=self.get(6)
            if discard is None:
                # The unselected polynomial need not split. Force W=0 there
                # before invoking the cube-root identity as a phase witness.
                with self.temp(6,gate(e,a)) as ae:
                    self.product(ae,bi,z)
                    h=self.get(5);self.product(a,z,h,AS_DEP)
                    self.pay(z,bill(ae,bi,mul))
                w=self.create(6,gate(e,b))
                self.product(b,h,w,tuple((x,y>>1,t) for x,y,t in T6))
                self.pay(h,bill(w,bi,lambda x,y:mul(x,y)>>1))
            else:
                self.product(a,bi,z)
                h=self.get(5);self.product(a,z,h,AS_DEP)
                self.pay(z,bill(a,bi,mul))
                with self.temp(6,gate(e,b)) as be:
                    self.pay(discard,lin(be,bits(6))+bill(be,h,lambda x,y:mul(x,y<<1)))
                z=self.get(6);self.product(a,bi,z)
                self.pay(h,bill(a,z,step3))
                self.pay(z,bill(a,bi,mul))
                return
        return w
    def wave(self,a,b,e,discard=None):
        if discard is None:w=self.choose_w(a,b,e)
        else:w=self.create(6,qform(discard,h3))
        five=self.get(6)
        self.linear(w,five,DIAG)
        for i,j in BASIS_OPS:self.cx(w[i],w[j])
        for left,right,m in FIFTH:
            i,*p=[w[t] for t in lowbits(left)];j,*q=[w[t] for t in lowbits(right)]
            for u in p:self.cx(u,i)
            for u in q:self.cx(u,j)
            self.apply_terms(five,[((i,j),m)])
            for u in q:self.cx(u,j)
            for u in p:self.cx(u,i)
        for i,j in reversed(BASIS_OPS):self.cx(w[i],w[j])
        seven=self.get(2);self.product(w,five,seven,PROJ7)
        transform=lin(five,forms(6,lambda x:mul(R0,x)))+bill(
            seven,five,lambda i,y:mul(scale4(i)^R0,y))
        if discard is None:u=self.create(6,transform)
        else:self.pay(discard,transform)
        self.pay(seven,bill(w,five,tr7))
        self.pay(five,qform(w,h5))
        if discard is None:
            self.pay(w,qform(u,h3))
            return u
        self.choose_w(a,b,e,w)
    @contextmanager
    def greater(self,x,y):
        # Carry of x + (~y) with zero carry-in. At each bit compute
        # maj(a,b,c) = c + (a+c)(b+c), and pay the corresponding single HMR.
        def step(a,b,c,erase):
            self.x(b)
            if c is not None:self.cx(c,a);self.cx(c,b)
            if erase is None:
                g,=self.get(1);self.ccx(a,b,g)
                if c is not None:self.cx(c,g)
            else:
                self.pay([erase],[((a,b),1)]+([] if c is None else [((c,),1)]))
                g=None
            if c is not None:self.cx(c,b);self.cx(c,a)
            self.x(b)
            return g
        flags=[None]
        for a,b in zip(x,y,strict=True):flags.append(step(a,b,flags[-1],None))
        yield flags[-1]
        for a,b in zip(reversed(x),reversed(y),strict=True):
            z=flags.pop();step(a,b,flags[-1],z)
    @contextmanager
    def order(self,x,y):
        with self.greater(x,y) as t:
            self.exchange(x,y,t);yield;self.exchange(x,y,t)
    def first_root(self,a,b,s,e,x):
        # a=p+s^2, b=r+s*p. Distinct iff b != 0. Repeated roots are padding only.
        u=self.wave(a,b,e)
        with self.inverse(u) as ui:
            v=self.get(6);self.product(a,ui,v)
        self.add(v,u);self.linear(u,v,forms(6,lambda x:mul(OM,x)))
        self.add(s,u);self.add(s,v);self.add(u,s);self.add(v,s)
        live,=self.get(1)
        with self.neg(b),self.chain(b) as g,self.neg([g]):self.ccx(e,g,live)
        with self.order(u,v),self.order(u,s):self.mad(live,u,x)
        with self.neg(b),self.chain(b) as g,self.neg([g]):self.pay([live],[((e,g),1)])
        self.add(v,s);self.add(u,s);self.add(s,v);self.add(s,u)
        self.linear(u,v,forms(6,lambda x:mul(OM,x)));self.add(v,u)
        with self.inverse(u) as ui:self.pay(v,bill(a,ui,mul))
        self.wave(a,b,e,u)
    def min_xor(self,r,p,s,e,x):
        # Unconditional reversible basis change. first_root masks the result on inactive lanes.
        self.product(s,p,r)
        self.linear(s,p,forms(6,sq))
        self.first_root(p,r,s,e,x)
        self.linear(s,p,forms(6,sq))
        self.product(s,p,r)
    def isolate(self,e,i,rev):
        r,p,s=self.D[i:i+3]
        if not rev:
            x=self.get(6)
            self.min_xor(r,p,s,e,x)
            self.add(x,s);self.product(x,s,p)
            self.exchange(r,x,e)
            with self.temp(6,gate(e,r)) as v:self.pay(x,bill(v,p,mul))
        else:
            x=self.create(6,gate(e,r))
            t=self.get(6);self.product(x,p,t)
            self.exchange(r,t,e)
            self.add(x,t);self.drop(t)
            self.product(x,s,p);self.add(x,s)
            self.min_xor(r,p,s,e,x)
            self.drop(x)
    def split_num(self,e,i,rev):
        r,p,s=self.D[i:i+3] # minimum, quadratic remainder coefficients
        g,u,t=self.G[i:i+3]
        # d=Q(x)=p+x*(s+x). d=0 => repeated padding with all divided data zero.
        with self.temp(6,gate(e,r)) as x:
            self.add(x,s)
            with self.temp(6,gate(e,s)) as h:
                if rev:
                    self.mad(e,g,t);self.shear(h,g,u)
                else:
                    self.shear(x,t,u);self.shear(x,u,g)
            d=self.create(6,gate(e,p))
            self.product(x,s,d)
            self.x(d[0]);self.cx(e,d[0])
            with self.inverse(d) as di:self.scale(d if rev else di,di if rev else d,g)
            self.cx(e,d[0]);self.x(d[0])
            self.pay(d,gate(e,p)+bill(x,s,mul))
            if rev:
                self.shear(x,u,g);self.shear(x,t,u)
            else:
                with self.temp(6,gate(e,s)) as h:self.shear(h,g,u)
                self.mad(e,g,t)
            self.add(x,s)
    def same_hi(self,e,i,j,old=None):
        a,b=self.D[i][3:],self.D[j][3:]
        self.add(a,b)
        with self.neg(b),self.chain(b) as s:
            if old is None:
                f,=self.get(1);self.ccx(e,s,f)
            else:
                self.pay([old],[((e,s),1)]);f=None
        self.add(a,b)
        return f
    @contextmanager
    def only_two(self,h,t):
        self.cx(t,h);yield h;self.cx(t,h)
    def low_num(self,a,b,c,h,t,i,rev):
        g,u,v=self.G[i:i+3]
        # a = smallest suffix. b = other suffix or constant of the right pair.
        with self.temp(3,gate(h,a)) as x, self.temp(3,gate(t,a)) as z:
            self.add(a,c)
            with self.temp(3,gate(t,c)) as f:
                self.cx(h,f[0]);self.cx(t,f[0])
                def top():
                    self.mad(t,g,v)
                    for j in range(0,12,3):self.product(f,g[j:j+3],u[j:j+3],T3)
                def bottom():
                    for j in range(0,12,3):self.product(x,u[j:j+3],g[j:j+3],T3)
                def middle():
                    for j in range(0,12,3):self.product(z,v[j:j+3],u[j:j+3],T3)
                if rev:middle();bottom()
                else:top()
                d=self.create(3,gate(h,b))
                self.product(x,f,d,T3);self.x(d[0]);self.cx(h,d[0])
                with self.temp(3,qform(d,inv)) as di:
                    scale,other=(di,d) if rev else (d,di)
                    for j in range(0,12,3):
                        w=g[j:j+3];r=self.get(3);self.product(scale,w,r,T3)
                        self.exchange(w,r)
                        self.pay(r,bill(other,w,mul))
                self.cx(h,d[0]);self.x(d[0])
                self.pay(d,gate(h,b)+bill(x,f,mul))
                if rev:top()
                else:bottom();middle()
                self.cx(t,f[0]);self.cx(h,f[0])
            self.add(a,c)
    def lowest(self,a,b,c,h,t,x,rev):
        # Linear constant-point tests only in F8. Prefix conjunction of nonzeros:
        # min = XOR_{j=0..6} [no root <= j] * (j XOR (j+1)).
        with self.temp(3,gate(h,a)) as u,self.temp(3,gate(h,b)) as v,self.temp(3,gate(t,c)) as w:
            self.cx(h,w[0]);self.cx(t,w[0])
            def test(j,old=None):
                def ev():
                    self.linear(v,u,forms(3,lambda y:mul(j,y)))
                    self.linear(w,u,forms(3,lambda y:mul(sq(j),y)))
                    self.linear([t],u,[h3(j)])
                ev()
                with self.neg(u),self.both(*u[:2]) as q:
                    if old is None:
                        g,=self.get(1);self.ccx(q,u[2],g);self.x(g)
                    else:
                        self.x(old);self.pay([old],[((q,u[2]),1)]);g=None
                ev()
                return g
            tests=[test(j) for j in range(7)]
            with ExitStack() as st:
                prefix=tests[0];src=[prefix]
                for y in tests[1:]:
                    prefix=st.enter_context(self.both(prefix,y));src.append(prefix)
                terms=lin(src,[j^(j+1) for j in range(7)])
                if rev:self.apply_terms(x,terms)
                else:self.pay(x,terms)
            for j,g in enumerate(tests):test(j,g)
            self.cx(t,w[0]);self.cx(h,w[0])
    def low_d(self,a,b,c,h,t,rev):
        def adapt():
            with self.temp(3,gate(t,c)) as w:self.product(x,w,b,T3)
            with self.only_two(h,t) as two:self.mad(two,x,b)
        if not rev:
            x=self.create(3,gate(h,a));d=self.get(3)
            self.product(x,b,d,T3);self.exchange(a,d,h)
            self.add(x,d);self.drop(d)
            adapt();self.mad(t,x,c)
            self.lowest(a,b,c,h,t,x,False)
        else:
            x=self.get(3);self.lowest(a,b,c,h,t,x,True)
            self.mad(t,x,c);adapt()
            self.exchange(x,a,h)
            with self.temp(3,gate(h,a)) as z:self.pay(x,bill(z,b,mul))
    def rejoin(self,e,i,rev):
        # First slot is already the minimum. The other two are in exact h9 format.
        a,b,c=[x[:3] for x in self.D[i:i+3]]
        self.label='triple.join_flags'
        h=self.same_hi(e,i,i+1);t=self.same_hi(h,i,i+2)
        self.label='triple.join_locator'
        if rev:self.low_d(a,b,c,h,t,True)
        self.label='triple.join_numerator'
        self.low_num(a,b,c,h,t,i,rev)
        self.label='triple.join_locator'
        if not rev:self.low_d(a,b,c,h,t,False)
        self.label='triple.join_flags'
        self.same_hi(h,i,i+2,t);self.same_hi(e,i,i+1,h)
    def triple(self,e,i,rev):
        if not rev:
            self.label='triple.isolate'
            self.isolate(e,i,False)
            self.label='triple.numerator'
            self.split_num(e,i,False)
            self.pair(e,i+1,False)
            self.rejoin(e,i,False)
        else:
            self.rejoin(e,i,True)
            self.pair(e,i+1,True)
            self.label='triple.numerator'
            self.split_num(e,i,True)
            self.label='triple.isolate'
            self.isolate(e,i,True)

