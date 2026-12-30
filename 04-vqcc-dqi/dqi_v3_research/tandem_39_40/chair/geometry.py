# SPDX-License-Identifier: Apache-2.0
from r39base import *
from operator import xor
from functools import reduce
profiles={int(k):v['profiles']for k,v in json.loads((res/'profiles9.json').read_bytes()).items()}
def codes(vs):
    rs=row(vs)
    return [sum((r>>i&1)<<j for j,r in enumerate(rs))for i in range(len(vs))]
def tensor(i):
    t=peel(cases[i]['terms'])
    a,b,c=map(codes,zip(*t))
    assert a==b
    return a,b,c
def geom(i):
    a,b,c=tensor(i);pr=profiles[i]
    fix=set.intersection(*map(set,pr));tail=set.union(*map(set,pr))-fix
    print(i,'fixed',len(fix),len(fix&set(a)),el(list(fix))[0],'tail',len(tail),el(list(tail))[0],len(tail&set(a)),'orig outside',set(a)-fix-tail)
    for var,ax in ((tail,a),(fix,a)):
        idx=[v for u,v in zip(ax,c)if u in var]
        print('outputs',len(idx),el(idx)[0],end=' ')
    print()
    # restriction via annihilator of complementary terms
    rr=ranks(peel(cases[i]['terms']),0)
    print('outside null',Counter(rr[x]for x in range(len(rr))if all(not((x&y).bit_count()%2)for y in fix)))
if __name__=='__main__':
    for i in profiles:geom(i)
