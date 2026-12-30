# SPDX-License-Identifier: Apache-2.0
from lines40 import *
def actions(case,q):
    w,z,_,_=case
    x,y,_=ortho(q)
    def ac(v,a):return (v&a).bit_count()%2
    reps=[min([v,v^x,v^y,v^x^y])for v in range(16)]
    groups=[list(sorted(v for v in z if ac(v,x)+2*ac(v,y)==a))for a in range(4)]
    assert list(map(len,groups))==[5,4,4,4]
    out=[]
    for v in sorted(set(reps)-{0}):
        f=[sum(ac(v,a) for a in g)for g in groups]
        out.append((v,f))
    return groups,out
if __name__=='__main__':
    for i,rec in enumerate(orbits):
        w,z,_,_=rec
        q=next(q for q in pl if sum(z.count(j)for j in q)==5)
        g,s=actions(rec,q)
        print(i,ortho(q),s)
