# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
w=Path(__file__).parent
src=(w/'parent55.py').read_text()
def repl(a,b,block):
    global src
    i=src.index(a)
    k=src.index(b,i)
    src=src[:i]+block+src[k:]
src='# Modified 2026-12-27 for S1 #66. Retire T(3) against the three other samples.\n'+src
repl('    def inplace_t(', '    def linv(', '')
repl('    inf=wk', '    for a in ce.HOIST_NODES:\n        weights', '''    T,inf=wk[:12],wk[12:]
    V=[p1,carry[:12],carry[12:],inf]
    make_m(None,inf)
    M=b1
    self.sqrt12(M);scale(M,sk1);rootadd(b0,M,1);self.xp(b,s2,b0,M)
    for t in (1,2):
        add(inf,M,t);make_t(t,M,T);share(t,T)
        make_v(t,T,M,V[t])
        make_t(t,M,T,True);add(inf,M,t)
    # The slope's last forward use is M(3). Turn that register into H(3)
    # itself, measuring T(3) and retaining its mask until T(0..2) reappear.
    scale(inf,3);b.cx(M,inf)
    make_t(3,inf,T);share(3,T)
    scale(inf,q(0,3));linv(3,inf)
    add(p1,p0,3);self.xp(b,T,p0,inf);add(p1,p0,3)
    m3=b.alloc_bits(12);b.hmr(T,m3)
    make_t(0,M,T);share(0,T);inplace_v0(T,M)
    c_pa,r,ri=self._pa_coeff
    lo,hi=self._pa_raw
    add(T,hi,c_pa);self.lin(b,lo,r);self.xp(b,p1,lo,hi);self.lin(b,lo,ri)
''')
repl('    inplace_v0(a1,M,True)', '    b.free(wk)', '''    inplace_v0(T,M,True)
    # T is quadratic. T(3)=T(0)+T(1)+T(2) pays both the T mask
    # and the T(3)*P(3) part of the H(3) mask without an extra product.
    ms={}
    for t in (1,2,3):
        linv(t,V[t]);add(M,V[t],q(0,t))
        ms[t]=b.alloc_bits(12);b.hmr(V[t],ms[t])
    def pay(t):
        add(p1,p0,t);phase_product(b,T,p0,ms[t],K);add(p1,p0,t)
    pay(3);b.cz(T,m3)
    make_t(0,M,T,True)
    # Copy M(0) into the newly vacant carry, restore B, and evaluate
    # the slope once. Both M registers now admit quadratic retirement.
    b.cx(M,carry[:12])
    self.xp(b,s2,b0,M);rootadd(b0,M,1);scale(M,F.invert(sk1));self.sq12(M)
    M=carry[:12]
    make_m(None,inf)
    for t in (1,2,3):
        phase_linear(b,inf,ms[t],[mul(mul(q(0,t),t),1<<j) for j in range(12)])
    for t in (1,2):
        add(inf,M,t);make_t(t,M,T)
        pay(t);pay(3);b.cz(T,m3)
        make_t(t,M,T,True);add(inf,M,t)
    for m in ms.values():b.free(m)
    b.free(m3)
    make_m(0,M,True);make_m(None,inf,True)
''')
(w/'generator/hoist5.py').write_text(src,encoding='utf-8',newline='\n')
