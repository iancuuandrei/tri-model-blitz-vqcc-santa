# SPDX-License-Identifier: Apache-2.0
"""A complete degree-two basis test of the new isolated scalar networks."""
from lift33 import *
def vector(dim):
    # pack 0, every unit vector and every sum of two different units
    n=1+dim+dim*(dim-1)//2
    raw=np.zeros((dim,(n+7)//8),dtype=np.uint8)
    def hit(b,i):raw[b,i//8]|=np.uint8(1<<(i%8))
    for k in range(dim):hit(k,1+k)
    off=1+dim
    for u,v in itertools.combinations(range(dim),2):
        hit(u,off);hit(v,off);off+=1
    assert off==n
    return n,[int.from_bytes(row.tobytes(),'little') for row in raw]
def wirecheck(m):
    # a polynomial f, both scalar h_j and the m-word g are independent.
    # Initial destinations and 13 spectator lines may be arbitrary.
    n,src=vector(12*(4+m))
    w=[list(range(i,i+12)) for i in range(0,852,12)]
    pad=[src[(k*17+2)%len(src)]^src[(3*k+6)%len(src)] for k in range(865-len(src))]
    s=g.ExactGateSim(src+pad,n,0,865);fast30.enter(s)
    a=w[:2]+w[m+4:2*m+4];c=[w[-1]]+w[4:m+4];Y=[w[2*m+4:3*m+4]+[w[2]],w[3*m+4:4*m+4]+[w[3]]]
    before=s.v.copy()
    # Direct coefficient oracle and bit basis for the overflow relation.
    def raw(both):
        for i in range(m):
            xorprod(s,a[1],c[1+i],a[2+i])
            if i:xorprod(s,a[0],c[1+i],a[1+i])
            if both:
                for r in Y:xorprod(s,r[-1],c[1+i],r[m-i-1])
    def add_v():
        # Output j of the interpolation includes v_j q1 g[m-1].
        # The top entry is retained separately in this test.
        for r,q in zip(a[:1:-1],layout(m)[4],strict=True):
            if q:j.ag.spread(s,a[0],c[1],[r],[q])
    t=s.t_count();trunc(s,a,c);t0=s.t_count()-t
    assert t0==42*m
    raw(False);add_v();assert s.v==before
    t=s.t_count();correction(s,a,c);assert s.t_count()-t==42
    xorprod(s,a[0],c[1],a[1]);add_v();assert s.v==before
    total=None
    if m>=4:
        t=s.t_count();common(s,a,c,Y);total=s.t_count()-t
        assert total==95*m+120
        raw(True);add_v();assert s.v==before
    assert s.next_mid==0 and s.phase==0 and s.peak==s.live==865
    fast30.leave(s)
    return dict(m=m,degree_two_tests=n,variables=len(src),truncated_product_T=t0,
       leading_correction_T=42,three_row_T=total,workspace=0,measurements=0,
       roots=list(layout(m)[0]),overflow=list(layout(m)[4]))
def main():
    rows=[wirecheck(m) for m in ([1,4,16] if '--fast' in sys.argv else range(1,17))]
    n=sum(q['degree_two_tests'] for q in rows)
    print('VERIFIED multilinear degree <= 2',n,len(rows),flush=True)
    write_result('basis',dict(rows=rows,tests=n,failures=0,extra_Q=0,HMR=0),
       scope='Only the separate CNOT-conjugated quadratic networks, no claim of whole-solver proof.')
if __name__=='__main__':main()
