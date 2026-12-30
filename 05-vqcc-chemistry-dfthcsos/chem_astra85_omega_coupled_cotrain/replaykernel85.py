# SPDX-License-Identifier: Apache-2.0
"""Check that the extended L6 ordering kernel reproduces original paths."""
from run85 import *
def main():
    x=load()
    h=weighted(x,.12)
    replay=[]
    for n,m,L in [(2,24,12),(1,30,6)]:
        meta=json.loads(Path(f'results/A_42_{n}_{m}_{L}.json').read_text())
        order_meta=json.loads(Path('results/'+meta['order']+'.json').read_text())
        result=om.lock_suffix(x.q,x.e,x.w,h,GA,n,m,L,trials=6,seed=85)
        assert np.array_equal(result['order'],order_meta['order'])
        assert np.allclose(result['history'],order_meta['proxy'],atol=1.e-16,rtol=1.e-12)
        assert abs(result['anchor_cost']-meta['H_after'])<1.e-13
        # The following recovery steps preserve each delta exactly.
        table=np.load(f'tables/A_42_{n}_{m}_{L}.npz')['angle_words']
        a=result['q'][:,-5*(n+1):].reshape(A,n+1,5)
        b=table[:,-5*(n+1):].reshape(A,n+1,5)
        assert np.array_equal(a[:,1:]^a[:,:-1],b[:,1:]^b[:,:-1])
        replay.append(dict(n=n,m=m,L=L,H=result['anchor_cost'],order_identical=True,deltas_identical=True))
    data=dict(replay=replay,peak=check(),binary=sha('omega_perm85.dll'))
    print(data)
    save('results/kernel85.json',data)
if __name__=='__main__':main()
