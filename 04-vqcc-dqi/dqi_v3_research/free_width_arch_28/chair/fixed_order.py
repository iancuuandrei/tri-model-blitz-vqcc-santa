# SPDX-License-Identifier: Apache-2.0
"""Freeze the lexicographically first public order passing the twelve
known examples. Evaluate on old supports and retain the independent draw,
regardless of outcome. No reselection after this test."""
from order_samples import sample
from reorder import permutation,load,ROOT,finish,sys,padded,A,examples,np,eq,tw,I
def chosen():
    a,solver=permutation()
    perm=load(ROOT/'receipts'/'orders.json')['VERIFIED']['example']
    assert perm==[1,0,2,3,4,5,7,6]
    a.S3_PLACES=tuple(A.S3_PLACES[i] for i in perm)
    solver.D=a.S3_PLACES
    a.s3_tables.cache_clear()
    eq(A.s3_tables()[1],a.s3_tables()[1])
    return a,solver
def main():
    a,solver=chosen();samples={}
    if '--fast' not in sys.argv:
        prior=load(ROOT/'receipts'/'order_samples.json')['VERIFIED']['cohorts']
        for k,r in prior.items():
            samples[k]=sample(a,r['seed'],r['rows'],r['sha'])
    samples['locked']=sample(a,0x5C00A283,8192 if '--fast' in sys.argv else 2048000)
    print('VERIFIED fixed public order',solver.D,[(k,v['rows'],v['failures']) for k,v in samples.items()],flush=True)
    finish('fixed_order',dict(order=list(solver.D),cohorts=samples),
        scope='First three cohorts were used for the fixed order choice. Only locked is new. Pivot screening only, no full decoder score.')
if __name__=='__main__':main()
