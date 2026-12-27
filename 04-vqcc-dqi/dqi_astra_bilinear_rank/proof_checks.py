"""Independent linear checks for the Frobenius screens and leaf certificates."""
from pathlib import Path
import math
import json
import fields as f
from fields import coords, mul, power, xs, apply
from orbits import packed


def load(key):
    return json.loads(Path('results',key+'.json').read_text())


def certify_a4():
    F,B,V,C,convert,M=f.layout(2,12)
    pairs=[(i,j) for i in range(12) for j in range(i,12)]
    def digit(x,i):
        return x>>(2*i)&3
    def times(v,c):
        return packed(2,[M[digit(v,j)][c] for j in range((v.bit_length()+1)//2)])
    def over4(cols):
        return [v for x in cols for v in (x,times(x,2))]
    def outer(u):
        return packed(2,[M[digit(u,i)][digit(u,j)] for i,j in pairs])
    products=[convert(mul(V[i],V[j])) for i,j in pairs]
    W=[packed(2,[digit(x,k) for x in products]) for k in range(12)]
    Wsolve=coords(over4(W))
    tests=0
    for path in sorted(Path('results').glob('cyclic_a4_t*.in')):
        N,raw_T,raw_Q=path.read_text().splitlines()
        T=list(map(int,raw_T.split()))
        Q=over4(list(map(int,raw_Q.split())))
        data=load(path.stem)
        h=1<<data['twist']
        expected=F.index(power(h,((1<<24)-1)//3))
        # Verify the norm of the supplied action independently.
        for i in range(24):
            u=1<<i
            for _ in range(12):
                u=apply(T,u)
            assert u==times(1<<i,expected)
        def push():
            # For a symmetric elementary off-diagonal matrix, use polarization.
            c=[]
            for i,j in pairs:
                a,b=T[2*i],T[2*j]
                c.append(outer(a) if i==j else outer(a^b)^outer(a)^outer(b))
            return over4(c)
        action=push()
        for i,w in enumerate(W):
            assert apply(Q,w)==1<<(2*(78-int(N)-12+i))
            Wsolve(apply(action,w))
        assert len(Q)==156
        # The quotient must be a linear action on both the original and the
        # residual space. Rebuild the binary kernel independently.
        def nullspace(cols):
            pivots={}
            null=[]
            for j,u in enumerate(cols):
                tag=1<<j
                while u:
                    bit=(u&-u).bit_length()-1
                    if bit not in pivots:
                        pivots[bit]=(u,tag)
                        break
                    a,b=pivots[bit]
                    u^=a
                    tag^=b
                if not u:
                    null.append(tag)
            return null
        null=nullspace(Q)
        assert len(null)==2*int(N)
        assert all(apply(Q,apply(action,v))==0 for v in null)
        assert sum(int(k)*v for k,v in data['orbit_counts'].items())==5592405
        assert data['single_long_survivors']==0
        if data.get('case','all')!='all':
            assert max(int(k.split('/')[0])-int(k.split('/')[1]) for k in data['ranks'])<=2
        tests+=1
    assert tests==10
    return tests


def run():
    assert {f.power(h,((1<<24)-1)//3) for h in (1,2,4)}==set(f.sub(2)[1:])
    assert {f.power(h,4095//3) for h in (1,2,4)}==set(f.sub(2)[1:])
    for name in ['cyclic_b1_t0','cyclic_b2_t0','cyclic_b2_t1','cyclic_b2_t2']:
        r=load(name)
        dp=[1]+[0]*r['cap']
        for k,m in r['orbit_counts'].items():
            length=int(k)
            dp=[sum(math.comb(m,j)*dp[d-j*length] for j in range(min(m,d//length)+1)) for d in range(len(dp))]
        assert sum(dp)==r['total_supports_including_empty']
        assert r['hits']==0
    a3=load('cyclic_a3')
    assert a3['hits']==0 and a3['long_orbits']*8+a3['short_points']==a3['projective_points']
    assert a3['qrank_8']==a3['long_orbits']
    a4=certify_a4()
    r=load('cyclic_a4_finish')
    assert r['hits']==0 and r['direct_completion_tests']==r['distinct_long_candidates']*math.comb(r['period_four_orbits'],2)
    for r in load('leaf_obstruction'):
        if r['excess']<0:
            assert r['impossible_by_count']
        else:
            assert r['weight_profiles']==math.comb((1<<r['b'])-2+r['excess'],r['excess'])
            assert r['obstructed']==r['integral_column_profiles']
    summary={'a1_a2_orbit_polynomials':4,'a3_full_quotient_rank_orbits':a3['qrank_8'],
        'a4_invariant_kernel_and_multiplication_subspace_checks':a4,'a4_direct_completion_tests':143370,
        'norm_representatives':'PASS','leaf_profile_counts':'PASS'}
    Path('results/proof_checks.json').write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=='__main__':
    run()
