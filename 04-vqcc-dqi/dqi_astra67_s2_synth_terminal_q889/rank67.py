# SPDX-License-Identifier: Apache-2.0
"""Search the partial output footprint of the 25-term lift."""
import itertools as I
from functools import lru_cache
import sys
sys.path.insert(0,'src')
from half_search import rref
raw=(618,909,1058,1470,1175)
terms=((231513, 104056, 2688), (232985, 104568, 2723), (231009, 106009, 2249), (232993, 104537, 2275), (231032, 106017, 9), (134615, 95712, 832), (133143, 97760, 835), (132599, 96279, 206), (133175, 97751, 195), (132576, 96311, 14), (123101, 120670, 2176), (124829, 119006, 2226), (124739, 120733, 3216), (124803, 119005, 3250), (124766, 120707, 16), (25939, 79046, 3968), (24979, 79174, 4008), (25813, 78227, 2582), (24981, 79187, 2600), (25798, 78229, 22), (199452, 116528, 1472), (199708, 117552, 1477), (198444, 117788, 338), (199724, 117532, 325), (198448, 117804, 18))
@lru_cache(None)
def width(mask):
    return len(rref(raw+tuple(c for j,(_,_,c) in enumerate(terms)if mask>>j&1))),len(rref([k for j,(a,b,c) in enumerate(terms)if not mask>>j&1 for k in (a,b)]))
best=(99,)
for seq in I.permutations(range(5),3):
    prefix=sum(31<<(5*t)for t in seq[:2])
    for perm in I.permutations(range(5)):
        m=prefix;w=[]
        for i in perm:
            a,b=width(m)
            m|=1<<(5*seq[2]+i)
            x,y=width(m)
            w.append((x+b,a,b,x,y))
        val=max(v[0] for v in w)
        if val<best[0]:best=(val,seq,perm,w)
print(best)
