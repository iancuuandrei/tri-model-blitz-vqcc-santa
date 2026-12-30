# SPDX-License-Identifier: Apache-2.0
from orbits40 import *
def closure(a,b):return tuple(sorted([a,b,a^b]))
orbits=json.loads(Path('../results/orbits40.json').read_bytes())
pl=sorted({closure(a,b) for a in range(1,16) for b in range(1,a)})
def norm(a,b):return mul(a,inv(b,4),4)
def equiv(x):
    return min(tuple(sorted(norm(a,b) for a in x))for b in x)
def ortho(x):
    return tuple(i for i in range(1,16)if all((a&i).bit_count()%2==0 for a in x))
if __name__=='__main__':
    for i,(w,z,m,l) in enumerate(orbits):
        options=[(q,ortho(q),equiv(ortho(q)),tuple(sorted([z.count(j)for j in q])))for q in pl if sum(z.count(j)for j in q)==5]
        print(i,Counter((k,l)for s,t,k,l in options),flush=True)
