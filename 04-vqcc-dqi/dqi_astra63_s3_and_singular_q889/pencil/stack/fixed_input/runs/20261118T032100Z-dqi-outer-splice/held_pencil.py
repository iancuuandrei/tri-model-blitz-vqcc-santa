# SPDX-License-Identifier: Apache-2.0
"""Compress all terms contributing to a single quadratic interpolation result."""
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'20261118T033800Z-dqi-block-source'))
from compact_finish import M, at_l, kmul, places, point_l
from source_maps import dot, inverse, mv, transpose


def mm(a, b):
    return [mv(transpose(b), row) for row in a]


def public_forms(i, size):
    n = 2*(size-i-1)
    a, b = ([[0]*n for _ in range(n)] for _ in range(2))
    for j in range(i+1, size):
        point = places[j]
        lin = point_l(i, size, j)
        start = 2*(j-i-1)
        for l, x in enumerate(((1,0),(0,1))):
            for r, y in enumerate(((1,0),(0,1))):
                a[start+l][start+r], b[start+l][start+r] = at_l(lin, kmul(point, x, y))
    return a,b


@lru_cache(None)
def pencil(i, size):
    """For a regular cyclic pencil factor A,B by n+1 common rank-one terms."""
    a,b = public_forms(i,size)
    n = len(a)
    t = mm(inverse(a),b)
    u = [int(j%2 == 0) for j in range(n)]
    poles = tuple(range(n))
    columns = []
    for pole in poles:
        shifted = [[x^(pole if j == k else 0) for j,x in enumerate(row)] for k,row in enumerate(t)]
        columns.append(mv(inverse(shifted), u))
    change = transpose(columns)
    right = inverse(change)
    left = transpose(mm(a,change))
    extra = mv(right,u)
    for j in range(n):
        for k in range(n):
            products = [M.mul(left[h][j],right[h][k]) for h in range(n)]
            correction = M.mul(dot(extra,[x[j] for x in left]), dot([1]*n,[x[k] for x in right]))
            assert dot([1]*n,products) == a[j][k]
            assert dot(poles,products)^correction == b[j][k]
    return tuple(map(tuple,left)), tuple(map(tuple,right)), tuple(extra), poles


@lru_cache(None)
def left_chart(i,size,length):
    n = 2*(size-i-1)
    assert length == n+2
    left,_,_,_ = pencil(i,size)
    images = [[bit for j in range(i+1,size) for bit in places[j].reduce([0]*v+[1])] for v in range(length)]
    combined = mm(left,transpose(images))
    return tuple(map(tuple,combined+[[int(v==idx) for v in range(length)] for idx in (n,n+1)]))


def masked_form(f,b,words,coeffs):
    idx = next(j for j,w in enumerate(coeffs) if w)
    def operated():
        v=words[idx]
        for j,w in enumerate(coeffs):
            if j!=idx: f['axpy'](b,words[j],v,M.div(w,coeffs[idx]))
        return v
    v=operated()
    return v,coeffs[idx],operated


# Build 63P. Enter the left basis once per pair of payloads. Keep each
# right basis through the HMR payment and contract the transposed masks
# directly, without rebuilding the list of quadratic residues.
def left_transition(f,c,i,size):
    return f['change63'](f['chart'](len(c),f['places'][i].d),left_chart(i,size,len(c)))

def apply_row(f,b,c,y,i,size,acc=None,measurement=None):
    from tower_inverse import kernel
    left,right,extra,poles = pencil(i,size)
    n=len(left)
    assert (acc is None)!=(measurement is None)
    others=y[2:2+n]
    if acc is not None:
        target0,target1 = acc
        f['transform'](b,others,right)
        for j,weight in enumerate(poles):
            f['axpy'](b,target0,target1,weight)
            f['xor_product'](b,c[j],others[j],target0)
            f['axpy'](b,target0,target1,weight)
    else:
        assert len(measurement)==24
        for j,weight in enumerate(poles):
            terms=tuple((u,v,z|(M.mul(weight,z)<<12)) for u,v,z in kernel(12))
            f['phase_product'](b,c[j],others[j],measurement,terms)
    lhs,scale,recover_l = masked_form(f,b,c[:n],extra)
    rhs,_,recover_r = masked_form(f,b,others,[1]*n)
    f['scaleview'](b,lhs,scale)
    if acc is not None:
        f['xor_product'](b,lhs,rhs,target1)
    else:
        f['phase_product'](b,lhs,rhs,measurement[12:],kernel(12))
    f['scaleview'](b,lhs,M.inv(scale))
    recover_r();recover_l()
    if measurement is not None:
        f['transform'](b,others,right,True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int)
    args=p.parse_args()
    result=[]
    for i in range(7):
        l,r,e,w=pencil(i,8)
        k=len(l)//2
        result.append(dict(stage=i,residues=k,products=len(l)+1,ordinary=99*k,pencil=42*(2*k+1),verified_field_basis_pairs=len(l)**2))
    out=dict(rows=result,net_selective_T=4*sum(max(0,r['ordinary']-r['pencil']) for r in result),pid=os.getpid(),cpu=sorted(os.sched_getaffinity(0)))
    (HERE/f'held_pencil_{args.seed}.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
