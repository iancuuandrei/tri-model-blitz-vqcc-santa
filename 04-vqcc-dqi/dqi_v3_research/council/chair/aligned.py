# SPDX-License-Identifier: Apache-2.0
"""Full-domain two-adjacent-step obstruction, not a local replacement search."""
from pathlib import Path
import sys, os, json, zipfile
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'source76/stack/fixed_input/src/dqi_math'))
import model as F
def rank(rows):
    piv={}
    for v in rows:
        while v:
            i=v.bit_length()
            if i not in piv:
                piv[i]=v
                break
            v^=piv[i]
    return len(piv)

def small(d,modulus):
    # Solve over ALL 2^(q^2) Boolean potentials by linear constraints.
    q=1<<d
    def times(a,b):
        x=0
        while b:
            if b&1:x^=a
            a<<=1
            if a&q:a^=modulus
            b>>=1
        return x
    def value(x,y,rev):
        return 1<<(q*y+x if rev else q*x+y)
    def delta(x,y,h,rev):
        return value(x,y,rev)^value(x,y^times(h,x),rev)
    def constraints():
        for rev in (0,1):
            for x in range(q):
                for h in range(q):
                    expr=0
                    for j in range(d):
                        for k in range(d):
                            if ((x>>j)&(h>>k)&1):
                                expr^=delta(1<<j,0,1<<k,rev)
                    for y in range(q):
                        yield expr^delta(x,y,h,rev)
    null=q*q-rank(constraints())
    def natural():
        yield 1 # spike at (0,0)
        yield (1<<(q*q))-1
        for f in (lambda x,y:x,lambda x,y:y,times):
            for k in range(d):
                yield sum(value(x,y,False) for x in range(q) for y in range(q) if f(x,y)>>k & 1)
    forms=list(natural())
    assert null==rank(forms)==3*d+2
    assert all(not ((f&row).bit_count()%2) for row in constraints() for f in forms)
    return dict(order=q,arbitrary_potential_entries=q*q,dimension=null)
def pack(x):return x[0]^(x[1]<<12)
def col(X):return X&4095,X>>12
def conj(a):return a[0]^a[1],a[1]
def main():
    with zipfile.ZipFile(ROOT.parent/'dqi_astra76_grandfusion_q889/evidence.zip') as z:
        a=json.loads(z.read('isolated/stack/placement.json'))
    F.t_of=lambda i:2*a['order'][i]
    Z=[col(1<<x) for x in range(24)]
    matrices=[]
    for z in Z:
        for n in Z:
            u=pack(F.kmul(F.kmul(z,z),n))
            v=pack(F.kmul(z,n))
            w=pack(F.kmul(conj(z),n))
            matrices.append((u,v,w))
    assert rank([u^(v<<24)^(w<<48) for u,v,w in matrices])==72
    # In the actual aligned basis the second channel becomes
    # scale*((t*z+bar(z))*n + bar(z*n)).
    rows=[]
    for ai in range(7,17):
        chart=a['charts'][str(ai)]
        c=tuple(chart['c']); t=tuple(chart['t'])
        assert F.knorm(c)==1 and (c[0]^1,c[1])==t
        for j in range(2,ai):
            for kind in (('B',) if j==2 else ('A','B')):
                b=F.sqrt(F.kappa(j)^F.kappa(ai)) if kind=='B' else 1
                alpha=b^1 if kind=='B' else 1
                shift=F.inv(b) if kind=='B' else 0
                t0=t[0]^shift,t[1]
                ve=[]
                for u,v,w in matrices:
                    pure=F.kadd(F.kscale(col(v),alpha),F.kscale(col(w),b))
                    adjusted=F.kadd(pure,F.kscale(F.kadd(F.kmul(c,col(v)),conj(col(v))),b))
                    actual=F.kscale(F.kadd(F.kadd(F.kmul(t0,col(v)),col(w)),conj(col(v))),b)
                    assert actual==adjusted
                    ve.append(u^(v<<24)^(pack(actual)<<48))
                assert rank(ve)==72
                rows.append(dict(a=ai,j=j,kind=kind,b=b))
    assert len(rows)==180 and sum(x['kind']=='A' for x in rows)==85
    result=dict(VERIFIED=dict(scope="only accumulator recodings F_i(n,d) between bilinear updates, full domain",
                forward_steps=len(rows),return_steps=len(rows),basis_pairs=len(rows)*576,
                channels_joint_rank=72,unremovable_second_output_directions=24,
                tiny_full_domain=[small(2,7),small(3,11),small(4,19)]))
    print(result)
    (HERE/'aligned.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=="__main__":main()
