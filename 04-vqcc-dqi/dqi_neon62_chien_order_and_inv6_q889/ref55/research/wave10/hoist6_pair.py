# SPDX-License-Identifier: Apache-2.0
"""A complete six-sample extractor correction using 48 work wires
including the released carry. Recompute one sample per pair for cleanup.
Standalone comparison; it is deliberately excluded from production.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import test_hoist5 as fixture
import kickmix as km
from tower_inverse import phase_product,kernel,rows_from_columns
from field_tensor import invert_binary_columns
def hoist6(self,words,carry,reverse):
    import confluent_ext as ce
    b=self.b;F=ce.F;q=lambda j,t:F.mul(t,t)^t^ce._kappa(j)
    p,A,B,C,D=words[:5]
    MLP=kernel(12)
    def add(x,y,t):self.add_scaled(b,x,y,t)
    def scale(x,t):self.lin(b,x,rows_from_columns([F.mul(t,1<<i) for i in range(12)]))
    def rootadd(x,y,s):
        self.sqrt12(x);add(x,y,s);self.sq12(x)
    def radical(x,t,j,dst,coeff):
        rootadd(x[:12],dst,coeff)
        rootadd(x[12:],dst,F.mul(coeff,t^ce._sqrt(ce._kappa(j))))
    def view(x,t):add(x[12:],x[:12],t)
    def weight(a,t):
        z=ce._alpha(a);v=1
        den=F.mul(ce._kappa(1)^ce._kappa(a),ce._kappa(2)^ce._kappa(a))
        for u in range(6):
            if t!=u:v=ce._kmul(v,z^u);den=F.mul(den,t^u)
        return ce._kmul(v,F.invert(den))
    b.x(carry[0])
    work=b.alloc_qubits(24)
    M,K=work[:12],work[12:]
    T=A[12:]
    def m_at(t,erase):
        if erase:rootadd(C[12:],M,q(2,t))
        view(C,t)
        self.sqrt12(D[:12]);self.sqrt12(D[12:]);add(D[12:],D[:12],t^ce._sqrt(ce._kappa(2)))
        (self.erase_product if erase else self.xp)(b,C[:12],D[:12],M)
        add(D[12:],D[:12],t^ce._sqrt(ce._kappa(2)));self.sq12(D[12:]);self.sq12(D[:12])
        view(C,t)
        if not erase:rootadd(C[12:],M,q(2,t))
    def k_at(t,erase):
        def linear():
            radical(B,t,1,K,q(2,t));radical(D,t,2,K,q(1,t))
        if erase:linear()
        view(B,t);(self.erase_product if erase else self.xp)(b,M,B[:12],K);view(B,t)
        if not erase:linear()
    def c_at(t,erase):
        k=F.mul(q(1,t),q(2,t))
        if not erase:view(A,t);self.sqrt12(T);scale(T,k)
        add(M,T,q(1,t));self.xp(b,K,A[:12],T)
        if erase:scale(T,F.invert(k));self.sq12(T);view(A,t)
    def stack(t,erase):
        if erase:c_at(t,1);k_at(t,1);m_at(t,1)
        else:m_at(t,0);k_at(t,0);c_at(t,0)
    def h_at(t,reg,erase):
        def linear():
            radical(p,t,0,reg,F.mul(q(1,t),q(2,t)));add(K,reg,q(0,t))
        if erase:linear()
        view(p,t);(self.erase_product if erase else self.xp)(b,T,p[:12],reg);view(p,t)
        if not erase:linear()
    def share(t):
        for a in range(3,17):
            v=weight(a,t);w=words[2*a]
            add(T,w[:12],v&4095);add(T,w[12:],v>>12)
    for t in (0,2,4):
        stack(t,0);h_at(t,carry[:12],0);share(t)
        if t==0:
            s,u=self._pa_raw
            coef=F.mul(1470,F.invert(ce._kappa(2)))
            add(T,u,coef);scale(s,coef);self.xp(b,carry[:12],s,u);scale(s,F.invert(coef))
        stack(t,1)
        stack(t+1,0);h_at(t+1,carry[12:],0);share(t+1)
        for a in range(3,17):
            cols=[ce._kmul(weight(a,j),1<<k) for j in (t,t+1) for k in range(12)]
            self.lin(b,carry,rows_from_columns(cols))
            self.A.product(b,carry,words[2*a-1],words[2*a])
            self.lin(b,carry,invert_binary_columns(cols))
        h_at(t+1,carry[12:],1);stack(t+1,1)
        stack(t,0);h_at(t,carry[:12],1);stack(t,1)
    b.free(work);b.x(carry[0])

# Reuse the independent scalar recurrence test with one more B step.
if __name__=='__main__':
    import inspect
    env=dict(vars(fixture));env['hoist_block5']=hoist6
    code=inspect.getsource(fixture.build)+inspect.getsource(fixture.main)
    code=code.replace('enumerate((0,1,1,2))','enumerate((0,1,1,2,2) if advance else (0,1,1,2))')
    code=code.replace('if i in (0,2)','if i in (0,2,4)')
    code=code.replace('want[2*j]^=mul(mul(e,kap(j)^kap(0)),kap(j)^kap(1))',
                    'want[2*j]^=mul(mul(mul(e,kap(j)^kap(0)),kap(j)^kap(1)),kap(j)^kap(2))')
    code=code.replace('for i in range(2,17):pif','for i in range(3,17):pif')
    code=code.replace("Path('receipts/hoist5.json')","Path('receipts/hoist6_pair.json')")
    exec(compile(code,'<five half step recurrence>','exec'),env)
    env['main']()

