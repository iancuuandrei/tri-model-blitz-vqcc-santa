# SPDX-License-Identifier: Apache-2.0
"""Independent positive control: recover the entire six-slot word catalogue."""
from limited import *
def canonical(seq):
    # A trace is determined by the incident-edge subsequence at each vertex.
    return tuple(tuple(e for e in seq if i in divmod(e,16))for i in range(6))
def six():
    catalog=[list(map(int,s.split())) for s in open('forest6.dat')]
    seen=set();count=0
    for row in open('hits6.txt'):
        _,idx,*words=row.split()
        record=catalog[int(idx)-1]
        p=record[:6];c1,c2=record[6:8];es=record[8:]
        order=list(map(int,words[:7]))
        raw=list(range(6));topology=[]
        for i in order:
            a,b=divmod(es[i],16)
            x,y=sorted((raw[a],raw[b]))
            topology.append(16*x+y)
            if i<c1:raw[a],raw[b]=raw[b],raw[a]
        assert all(raw[p[i]]==i for i in range(6))
        seen.add(canonical(topology));count+=1
        for k in range(1,6):
            def valid(mask):
                w=list(range(6-k))+[-1]*k
                for j,e in enumerate(topology):
                    a,b=divmod(e,16)
                    if mask>>j&1:w[a],w[b]=w[b],w[a]
                return w==[-1]*k+list(range(6-k))
            assert any(valid(m) for m in range(128))
    old={canonical(list(map(int,line.split('|')[0].split()[1:]))) for line in open(BANK/'n6.txt')}
    print('positive control',count,len(seen),len(old),len(old-seen),len(seen-old))
    assert seen==old and len(seen)==554
    save('positive.json',dict(found=count,unique=len(seen),reference_sha256=digest(BANK/'n6.txt'),missing=0,unexpected=0))
if __name__=='__main__':six()
