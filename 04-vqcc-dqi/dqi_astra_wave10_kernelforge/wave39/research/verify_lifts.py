# SPDX-License-Identifier: Apache-2.0
"""Check all ANF coefficients of the production GF(16) multiplier and GF(4) norm lift."""
import ast, json
from functools import cache
from pathlib import Path
from itertools import combinations
from ranklab import DRIVER,ROOT,mul,basis,bits,dot,linear,X,SAT,rank
class F12:
    @staticmethod
    def mul(a,b):return mul(12,a,b)
def table():
    # Reuse the production algebra only, with independent bit-polynomial field arithmetic.
    tree=ast.parse((DRIVER/'grand_v2_kernels.py').read_text(encoding='utf-8-sig'))
    needed={'_bits','_mul16','_invert_gf2_cols','_solve_gf2_system','gf16_subfield_embedding','_gf16_leaf_tables','gf16_polarized_lift_data'}
    body=[t for t in tree.body if isinstance(t,ast.FunctionDef) and t.name in needed or
          isinstance(t,ast.Assign) and getattr(t.targets[0],'id',None)=='CROSS_GF16_5']
    assert len(body)==len(needed)+1
    env=dict(cache=cache,F12=F12)
    exec(compile(ast.Module(body=body,type_ignores=[]),'production_gf16','exec'),env)
    return env['gf16_polarized_lift_data']()
def lifted():
    t=table()
    assert [len(t[k]) for k in ('cross_terms','g_cancel','u_cancel')]==[25,20,80]
    def f(z,j):
        left=z&0xffffff
        g=z>>24
        p=t['p_labels'][j]
        x=(left&4095)^mul(12,t['pts'][j],left>>12)
        both=x|(g<<12)
        q=linear(t['g_lin_cols'],g)^linear(t['u_lin_cols_by_p'][p],left)
        q^=X(w for u,v,w in t['cross_terms'] if dot(u,both)&dot(v,both))
        q^=X(w for u,v,w in t['g_cancel'] if dot(u,g)&dot(v,g))
        q^=X(ws[p] for u,v,ws in t['u_cancel'] if dot(u,left)&dot(v,left))
        assert q==mul(12,x,g),(z,j,q)
    pts=[0]+basis(36)+[a^b for a,b in combinations(basis(36),2)]
    for j in range(16):
        for z in pts:f(z,j)
    return {'points':16,'tests':16*len(pts),'degree':2,'cross':25,'right_correction':20,'left_setup':80}
def pair():
    # Group variables x=(a,b), g=(g_lo,g_hi). The five mixed products use
    # (g_hi+u.x)(g_lo+v.x). The given output frame fixes u and v uniquely
    # after selecting the last row, which fixes the free binary coordinate.
    w=[12,14,9,10,1]
    sat=SAT()
    rows=[[[sat.var() for i in range(4)] for j in range(2)] for j in range(5)]
    for i in range(4):
        for j in range(2):
            expected=mul(2,1<<(i%2),1<<j)<<(2*(i//2))
            for k in range(4):
                sat.parity([t[j][i] for t,c in zip(rows,w) if c>>k&1],(expected>>k)&1)
    assert rank(w[:4])==4
    for ns,mask in zip(rows[-1],(6,11)):
        for i,v in enumerate(ns):sat.s.add_clause([v if mask>>i&1 else -v])
    assert sat.solve()
    p=[[sat.value(a),sat.value(b),c] for (a,b),c in zip(rows,w)]
    assert p==[[13,6,12],[9,14,14],[7,9,9],[11,13,10],[6,11,1]]
    for x in range(16):
        a,b=x&3,x>>2
        for g in range(4):
            q=X(w for u,v,w in p if (dot(g,2)^dot(x,u))&(dot(g,1)^dot(x,v)))
            q^=7*((dot(a,1)&dot(b,2))^(dot(a,2)&dot(b,1)))
            for off,y in [(0,a),(2,b)]:q^=(dot(y,3)|(dot(y,1)<<1))<<off
            assert q==mul(2,a,g)|(mul(2,b,g)<<2)
    return {'mixed':p,'inputs':64,'correction_mask':7,'solver':sat.stats}
def main():
    report={'pair':pair(),'gf16':lifted()}
    print(report)
    (ROOT/'results/lifts.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__': main()
