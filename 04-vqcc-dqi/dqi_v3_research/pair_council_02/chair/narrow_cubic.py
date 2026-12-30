# SPDX-License-Identifier: Apache-2.0
"""E3 for a 16-bucket packed prefix. Same permutation, smaller scratch.
The only new arithmetic specialization is the affine cube-root factor on GF(4)."""
from cubic import E3, ETA, OMEGA, OFFSET, SQ, AS
from boolean import mul
from retain import N,B6,power,mix

assert OMEGA==70
def section_terms():
    # c(v) = OFFSET + v0*(1+OFFSET) + v6*(eta^-1+OFFSET) on GF(4)
    # because v = v0 + v6*omega and omega=70 in the 12-bit polynomial basis.
    P=[]
    for j in range(12):
        P.append((1<<j,0,mul(1<<j,OFFSET)))
        for b,z in [(0,1^OFFSET),(6,power(ETA,8)^OFFSET)]:
            form=sum(1<<(12+i) for i,x in enumerate(B6) if (x>>b)&1)
            assert form
            P.append((1<<j,form,mul(1<<j,z)))
    return P
SECTION_PRODUCT=section_terms()

class SmallE3(E3):
    def alloc(self,n=1):
        assert len(self.free)-n>=17,("over 117 extra wires",self.o,len(self.free),n)
        return super().alloc(n)
    def solve(self,reverse=False):
        z,r=super().solve(reverse)
        # Reuse the old ID scheme locally. Six active words occupy the same start.
        # The 32 completed pairs now take 687 wires, 16 more than in E3.
        r["Q"]+=16
        for line in r["stages"]:line["live_after"]+=16
        assert r["Q"]<=876
        return z,r
    def cube_root(self,z,erase=None):
        P=self.product
        a=P(z,0,z,1)
        r=P(a,0,z,2)
        v=self.form(N,r,6)
        P(a,0,z,2,erase=r)
        w=P(a,3,z,7)
        t=self.form(SECTION_PRODUCT,w+v,12,erase)
        P(a,3,z,7,erase=w)
        r=P(a,0,z,2)
        self.form(N,r,6,v)
        P(a,0,z,2,erase=r)
        P(z,0,z,1,erase=a)
        return t
    def select_xor(self,d,p,q,out):
        rho=self.product(p,0,p,1)
        self.linear(q,SQ);self.scale(q,[rho],True);self.linear(q,SQ,True)
        self.linear(rho,AS,True)
        assert not self.v[rho[0]]
        self.x(rho[0])
        z=self.product(q,0,rho,0)
        t=self.cube_root(z)
        # z=t^3. Pay the measurement now so the transfer can borrow z's wires.
        self.product(t,0,t,1,erase=z)
        self.scale(t,[p],True)
        self.root_xor(d,t,p,out)
        self.scale(t,[p],False)
        z=self.product(q,0,rho,0)
        self.cube_root(z,erase=t)
        self.product(q,0,rho,0,erase=z)
        self.x(rho[0]);self.linear(rho,AS)
        self.linear(q,SQ);self.scale(q,[rho],False);self.linear(q,SQ,True)
        self.product(p,0,p,1,erase=rho)
    def label_xor(self,d,p,x,out):
        A,B,C=self.words[:3]
        denargs=[(x,1),(p,0),(d,1)]
        den=self.expr(linear=denargs)
        margs=([(x,0,d,0)],[(den,0)])
        m=self.expr(*margs)
        self.add(d,x)
        num=self.expr([(x,0,B,0),(m,0,A,0)],[(C,0)])
        self.add(d,x)
        self.expr(*margs,erase=m)
        self.quotient_xor(num,den,out)
        m=self.expr(*margs)
        self.add(d,x)
        self.expr([(x,0,B,0),(m,0,A,0)],[(C,0)],erase=num)
        self.add(d,x)
        self.expr(*margs,erase=m)
        self.expr(linear=denargs,erase=den)
    def coeff(self,old=None):
        A,B,C,D,E,F=self.words
        P=self.expr
        jj=[
          ([(C,0,E,0)],[(D,1)]),
          ([(B,0,E,0),(C,0,D,0)],[]),
          ([(B,0,D,0)],[(C,1)]),
          ([(A,0,E,0)],[(C,1)]),
          ([(A,0,D,0),(B,0,C,0)],[]),
          ([(A,0,C,0)],[(B,1)])]
        j0=P(*jj[0])
        det=P([(A,0,j0,0),(E,0,B,1),(C,0,C,1)])
        if old is None:
            f,e,d=(self.alloc(12) for _ in range(3))
            destinations=[[(D,f)],[(E,f),(D,e)],[(F,f),(D,d)],[(E,e)],[(F,e),(E,d)],[(F,d)]]
            for i,L in enumerate(destinations):
                J=P(*jj[i]) if i else j0
                for a,b in L:self.product(a,0,J,0,target=b)
                if i:P(*jj[i],erase=J)
        else:f,e,d=old
        P(*jj[0],erase=j0)
        self.scale(det,[f,e,d],old is None)
        j0=P(*jj[0])
        P([(A,0,j0,0),(E,0,B,1),(C,0,C,1)],erase=det)
        if old is None:P(*jj[0],erase=j0)
        else:
            # At most three active minors are needed per measurement group.
            slots={0:j0}
            for dst,sub,expired in ((f,(0,1,2),(0,)),(e,(1,3,4),(1,3)),(d,(2,4,5),(2,4,5))):
                for i in sub:
                    if i not in slots:slots[i]=P(*jj[i])
                P([(w,0,slots[j],0) for w,j in zip((D,E,F),sub)],erase=dst)
                for i in expired:P(*jj[i],erase=slots.pop(i))
            assert not slots
        return f,e,d
    def forward_xor(self,x,g,clear=False):
        q,p,d=self.coeff()
        self.product(d,0,p,0,target=q)
        self.addlin(d,p,1)
        self.stage("locator")
        if clear:
            self.label_xor(d,p,x,g)
            self.stage("amplitude")
        # On both sides the external label register is a proved zero here.
        self.drop_zero(g)
        self.select_xor(d,p,q,x)
        g[:]=self.alloc(12)
        self.stage("minimum")
        if not clear:
            self.label_xor(d,p,x,g)
            self.stage("amplitude")
        self.addlin(d,p,1)
        self.product(d,0,p,0,target=q)
        self.coeff((q,p,d))
        self.stage("erase_locator")
