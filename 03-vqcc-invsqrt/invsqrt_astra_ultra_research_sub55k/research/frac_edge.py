# SPDX-License-Identifier: Apache-2.0
"""Terminal continued-root carry under the modular phase windows."""
from fz65 import *
from collections import Counter
import itertools
from prefix import solve
def zone():return np.memmap(BASE/'scratch/fz_zone.bin',dtype='<u2',mode='r',shape=(N,4,3))
def edge(z):
    r=z['root'].astype(I)
    D=-((r>>6)&1)*64+(~r&63)
    s6=1-((r>>1)&1)
    v=z['v'].astype(I)+((((r>>1)^(r>>3))&1)<<1)+(((r>>1)^(r>>2))&1)
    for j in range(7,17):
        s=(v<0).astype(I);p=j-4
        a=(r>>(p-1))&1;b=(r>>(p-2))&1
        c=np.where(s6==s,b,a)
        v=M._wrap(v+(2*s-1)*((r>>p)+c),20-j)
        D=D*2+(v<0)
    s=(v<0).astype(I);a=r>>13&1;b=r>>12&1
    V=M._wrap(v+(2*s-1)*((r>>13)+b),3)
    y=D*2+(V<0)
    assert np.array_equal(y,z['org'])
    # low state h,g,decision t and two high denominator digits a,b
    key=(v&3)|(s<<2)|(a<<3)|(b<<4)
    want=((v>>2)^y)&1
    return key,want
def basic():
    z=data();g=zone()
    allow=np.zeros((4,3,32),I);count=np.zeros(32,I)
    first=np.full(32,N+1,I);A=np.full(32,-1,I)
    for x in chunks(65536):
        y=x-1;a=z[y]
        key,f=edge(a)
        A[key]=f
        assert np.all(A[key]==f)
        np.add.at(count,key,1)
        for t in range(4):
            for m in range(3):
                mask=1<<np.where(a['org']&1,6,8)
                bad=((g[y,t,m]&mask)==0)
                np.add.at(allow[t,m],key,bad.astype(I))
                if m==2 and t==0:np.minimum.at(first,key[bad],x[bad])
    full=np.arange(32,dtype=I)
    F=((full>>2)&1)^(((full>>1&1)^(full>>2&1)^1)|(full>>3&1))
    # Sign toggles on adding (1 + a) at a one-bit-reduced grid.
    F=(full>>3&1)|((full>>1^full>>2^1)&1)
    print('observations',count.tolist(),'F',A.tolist(),flush=True)
    print('hard codes',np.flatnonzero(allow[0,2]).tolist(),'free codes',np.flatnonzero(allow[0,2]==0).tolist())
    print('per projection',allow[0,2].tolist())
    print('two-hard candidates',np.flatnonzero((A!=F)&(allow[0,2]>0)).tolist(),first[(A!=F)&(allow[0,2]>0)].tolist())
    # Truth classes of all parity + one product forms with these 5 controls.
    vectors=np.array([[int((u&v).bit_count()&1) for u in range(32)]for v in range(32)],I)
    best=[];top=1<<60;pool={}
    for i in range(32):
        for j in range(i,32):
            if i>=1 and (i>=j or (i^j)<=j):continue
            if i==0 and j!=0:continue
            choices=(vectors[i]&vectors[j])^vectors
            M=np.vstack((choices,choices^1))
            cost=(M!=A)@allow[0,2]
            s=(M!=A)@allow[0,0]
            cand=np.argsort(cost*10000000+s)[:3]
            best.extend((int(cost[k]),int(s[k]),i,j,int(k),M[k].tolist())for k in cand)
    best.sort()
    print('best',[(v[:5])for v in best[:9]])
    write('edge65_local',dict(profile='cost in rows at current cube3 angles, x4 address pinned',counts=count.tolist(),original=A.tolist(),first=first.tolist(),bad=allow.tolist(),best=best[:20]))
if __name__=='__main__':basic()
