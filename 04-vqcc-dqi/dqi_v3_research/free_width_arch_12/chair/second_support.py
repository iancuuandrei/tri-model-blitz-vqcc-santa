# SPDX-License-Identifier: Apache-2.0
"""A second, disjointly seeded marginal sample. No changes to the pivot choices."""
from exceptional import check7,stress,sys,finish12
if __name__=='__main__':
    check7()
    q=stress('--fast' in sys.argv,seed=0xD01370,samples=5120000)
    print('FRESH',q['n'],q['nonzero_C_multiple_Q'],flush=True)
    finish12('second_support',dict(support_holdout=q,scope='Second sample on the same fixed quadratic. Pivots only. This does not measure circuit errors or phases.'),
          dict(build=False,new_score=None,net_saving=None,missing=['coherent role exchange','input generation','global qualification']))
