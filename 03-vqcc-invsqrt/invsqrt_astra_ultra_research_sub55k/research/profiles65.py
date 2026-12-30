# SPDX-License-Identifier: Apache-2.0
"""Feasibility of affine round choices at fixed DIV1 precision on reachable prefixes."""
from common import *
from collections import Counter
import itertools
DT=np.dtype([('root','<u2'),('m','<u2'),('p','<u2'),('n','<u2'),('errs','<u2',(4,3))])
def load(f=4):
    a=BASE/f'scratch/profiles65_{f}.bin'
    g=np.memmap(a,dtype=DT,mode='r')
    i=np.r_[0,np.flatnonzero(g['root'][1:]!=g['root'][:-1])+1]
    assert g['n'][i].sum()==N
    mask=g['p'][i]
    assert np.all(g['m'][i]==mask)
    assert np.array_equal(np.diff(i,append=len(g)),np.left_shift(1,np.bitwise_count(mask).astype(I)))
    return g,i
def report(f):
    g,i=load(f)
    print(f,len(g),len(i))
    Z={}
    for s,k in itertools.product(range(4),range(3)):
        errs=g['errs'][:,s,k]
        m=np.minimum.reduceat(errs,i)
        M=np.maximum.reduceat(errs,i)
        o=np.flatnonzero(m)
        counts=np.add.reduceat((errs==0).astype(I),i)
        n=np.diff(i,append=len(g));r=g['root'][i].astype(I)
        doc={'rows':int(m.sum()),'impossible':len(o),'restricted':int(np.sum(M>0)),'tight':int(np.sum(counts*2<n)),'tightest':[int(v) for v in r[o]][:24]}
        print(s,k,*[doc[j]for j in ('rows','impossible','restricted','tight')],doc['tightest'][:6])
        Z[f'{s}_{k}']=doc
    write(f'frac_{f}_class',dict(N=N,root_groups=len(i),states=len(g),table=Z,precision=f,domain='unrestricted constant control bit per row and leading denominator, fixed angles',margin_levels=[0,15000000,40000000,60000000],choices=['original U','cube3 temporal bit','optimistic either bit']))
if __name__=='__main__':report(int(sys.argv[1]))
