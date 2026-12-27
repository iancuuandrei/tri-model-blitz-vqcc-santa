# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Four interpolation values for the first four extractor half steps.
This uses the original project's GF(2^12) and GF(2^24) emitter interfaces.
"""
from functools import cache
import kickmix as km
from tower_inverse import rows_from_columns, phase_product, phase_linear, kernel
from field_tensor import invert_binary_columns
from polarized_gf16_kernels import counts

def const(b,w,x):
    for i,q in enumerate(w):
        if x>>i&1:b.x(q)

def carry2(self,words,carry,back):
    # At z=alpha2 and C=d3/n3, 1/n3 = (q0+pA)(q1+BC)+q1*pC.
    # C temporarily holds A V + q1 C during reconstruction.
    import confluent_ext as ce
    b=self.b;ar=self.A
    p,a,d,c=words[:4]
    q0=ce._kappa(0)^ce._kappa(2)
    q1=ce._kappa(1)^ce._kappa(2)
    views=[p,a,d,c]
    for v in views:self.RQ.node_view(b,v,2)
    tmp=b.alloc_qubits(24)
    tensor=ar.tensor24(2048)
    def erase(x,y,t,k):
        const(b,t,k)
        m=b.alloc_bits(24);b.hmr(t,m)
        phase_product(b,x,y,m,tensor);b.free(m)
    if not back:
        ar.product(b,p,a,tmp);const(b,tmp,q0)
        m=b.alloc_bits(24);b.hmr(carry,m)
        ar.product(b,d,c,carry);const(b,carry,q1)
        phase_product(b,tmp,carry,m,tensor)
        self.RQ.public_scale(b,c,q1)
        phase_product(b,p,c,m,tensor)
        self.RQ.public_scale(b,c,ce.F.invert(q1))
        b.free(m)
        erase(p,a,tmp,q0);erase(d,c,carry,q1)
        b.x(carry[0])
    else:
        b.x(carry[0])
        ar.product(b,d,c,tmp);const(b,tmp,q1)
        # Set V=q1+BC. The recurrence factors as q0 V + p (A V + q1 C).
        # C is live but its old value is required only to retire V.
        self.RQ.public_scale(b,c,q1)
        ar.product(b,a,tmp,c)
        ar.product(b,p,c,carry)
        ar.product(b,a,tmp,c)
        self.RQ.public_scale(b,c,ce.F.invert(q1))
        self.add_scaled(b,tmp[:12],carry[:12],q0)
        self.add_scaled(b,tmp[12:],carry[12:],q0)
        erase(d,c,tmp,q1)
    b.free(tmp)
    for v in views:self.RQ.node_view(b,v,2)
    counts['carry2_rebuild' if back else 'carry2_erase']+=1

def hoist_block5(self,words,carry,reverse):
    import confluent_ext as ce
    F=ce.F;b=self.b;ki=ce._kappa;mul=F.mul
    K=kernel(12)
    p0,p1=words[0][:12],words[0][12:]
    a0,a1=words[1][:12],words[1][12:]
    b0,b1=words[2][:12],words[2][12:]
    s2=words[3][12:]
    q=lambda j,t:mul(t,t)^t^ki(j)
    sk0,sk1=ce._sqrt(ki(0)),ce._sqrt(ki(1))
    add=lambda x,y,s:self.add_scaled(b,x,y,s)
    def scale(x,s):self.lin(b,x,rows_from_columns([mul(s,1<<i) for i in range(12)]))
    def rootadd(x,y,s):
        self.sqrt12(x);add(x,y,s);self.sq12(x)
    def coefficients(a):
        z=ce._alpha(a); ans=[]
        for t in range(4):
            k=1;d=q(1,0)^ki(a)
            for u in range(4):
                if u!=t:
                    k=ce._kmul(k,z^u)
                    d=mul(d,t^u)
            ans.append(ce._kmul(k,F.invert(d)))
        return ans
    cf={a:coefficients(a) for a in ce.HOIST_NODES}
    def share(t,T):
        for a in ce.HOIST_NODES:
            w=words[2*a];c=cf[a][t]
            add(T,w[:12],c&4095);add(T,w[12:],c>>12)
    def linm(t,M):
        if t is None:rootadd(b1,M,1)
        else:
            rootadd(b0,M,1);rootadd(b1,M,sk1^t)
    def make_m(t,M,erase=False):
        if erase:linm(t,M)
        if t is not None:add(b1,b0,t)
        (self.erase_product if erase else self.xp)(b,s2,b0 if t is not None else b1,M)
        if t is not None:add(b1,b0,t)
        if not erase:linm(t,M)
    def tlin(t,T):
        rootadd(a1,T,q(1,t));add(s2,T,q(1,t))
    def make_t(t,M,T,erase=False):
        if erase:tlin(t,T)
        add(a1,a0,t)
        (self.erase_product if erase else self.xp)(b,a0,M,T)
        add(a1,a0,t)
        if not erase:tlin(t,T)
    def inplace_t(t,M,erase=False):
        if not erase:
            add(a1,a0,t);self.sqrt12(a1);b.cx(s2,a1);scale(a1,q(1,t))
        self.xp(b,a0,M,a1)
        if erase:
            scale(a1,F.invert(q(1,t)));b.cx(s2,a1);self.sq12(a1);add(a1,a0,t)
    def linv(t,V):
        rootadd(p0,V,q(1,t));rootadd(p1,V,mul(q(1,t),sk0^t))
    def make_v(t,T,M,V):
        linv(t,V);add(M,V,q(0,t))
        add(p1,p0,t);self.xp(b,T,p0,V);add(p1,p0,t)
    def inplace_v0(T,M,erase=False):
        cs=mul(ki(1),sk0)
        if not erase:self.sqrt12(p1);scale(p1,cs)
        rootadd(p0,p1,ki(1));add(M,p1,ki(0));self.xp(b,T,p0,p1)
        if erase:scale(p1,F.invert(cs));self.sq12(p1)
    b.x(carry[0]);self.sqrt12(s2)
    wk=b.alloc_qubits(24)
    inf=wk[12:];V=[p1,carry[:12],carry[12:],wk[:12]]
    make_m(None,inf)
    M=b1
    self.sqrt12(M);scale(M,sk1);rootadd(b0,M,1);self.xp(b,s2,b0,M)
    def toggle(t):add(inf,M,t)
    for t in (1,2):
        T=V[3];toggle(t);make_t(t,M,T);share(t,T)
        make_v(t,T,M,V[t])
        make_t(t,M,T,True);toggle(t)
    # Build 63H. Keep T(3) through the fanout by making the last V in
    # the M(3) register. Recover M(infinity) after the fanout. This trades
    # the inverse T step for an inverse V, keeping T(3) for the return masks.
    def inplace_v3(T,reg,erase=False):
        if not erase:scale(reg,q(0,3))
        linv(3,reg)
        add(p1,p0,3);self.xp(b,T,p0,reg);add(p1,p0,3)
        if erase:scale(reg,F.invert(q(0,3)))
    scale(inf,3);b.cx(M,inf)
    make_t(3,inf,V[3]);share(3,V[3])
    inplace_v3(V[3],inf);b.swap(inf,V[3])
    inplace_t(0,M);share(0,a1);inplace_v0(a1,M)
    c_pa,r,ri=self._pa_coeff
    lo,hi=self._pa_raw
    add(a1,hi,c_pa);self.lin(b,lo,r);self.xp(b,p1,lo,hi);self.lin(b,lo,ri)
    for a in ce.HOIST_NODES:
        weights=cf[a]
        cols=[ce._kmul(cc,1<<i) for cc in weights[1:3] for i in range(12)]
        self.lin(b,carry,rows_from_columns(cols))
        def mix():
            for source,cc in ((p1,weights[0]),(V[3],weights[3])):
                add(source,carry[:12],cc&4095);add(source,carry[12:],cc>>12)
        mix();self.A.product(b,carry,words[2*a-1],words[2*a]);mix()
        self.lin(b,carry,invert_binary_columns(cols))
    inplace_v0(a1,M,True)
    b.swap(inf,V[3]);inplace_v3(V[3],inf,True)
    b.cx(M,inf);scale(inf,F.invert(3))
    # V1 and V2 are no longer needed. Their nonlinear parts are P(t) T(t).
    # At t=0,1,2,3 in characteristic two the sum of all four T's is zero.
    ms={}
    for t in (1,2):
        linv(t,V[t]);add(M,V[t],q(0,t))
        add(inf,V[t],mul(q(0,t),t))
        ms[t]=b.alloc_bits(12);b.hmr(V[t],ms[t])
    def pay(T,t):
        add(p1,p0,t);phase_product(b,T,p0,ms[t],K);add(p1,p0,t)
    pay(a1,2);pay(V[3],2)
    inplace_t(0,M,True)
    toggle(3);make_t(3,M,V[3],True);toggle(3)
    T=V[1]
    toggle(1);make_t(1,M,T)
    pay(T,1);pay(T,2)
    make_t(1,M,T,True);toggle(1)
    for m in ms.values():b.free(m)
    self.xp(b,s2,b0,M);rootadd(b0,M,1);scale(M,F.invert(sk1));self.sq12(M)
    make_m(None,inf,True)
    b.free(wk);self.sq12(s2);b.x(carry[0])
    counts['hoist5']+=1

