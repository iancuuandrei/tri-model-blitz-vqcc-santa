# SPDX-License-Identifier: Apache-2.0
from cpu165 import *
def scan(r,b):
    A=76+r*b
    maps=[]
    for mask in range(1024,2048):
        if min(a^mask for a in range(76))<A:continue
        ix=np.arange(76,A,dtype='i4')
        ix[ix>=1024]^=mask
        ix=ix.reshape(r,b)
        assert ix.min()>=76 and ix.max()<=1023 and len(np.unique(ix))==948
        if not np.all(np.diff(np.sort(ix))):continue
        pairs=np.zeros((1024,1024),bool)
        pairs[ix[:,:,None],ix[:,None,:]]=True
        p=int(pairs.sum())
        maps.append(dict(mask=mask,ordered_pairs=p,ordered_offdiag=p-948,symmetric_entries=(p+948)//2,cx=mask.bit_count()-1))
    maps.sort(key=lambda m:(-m['ordered_pairs'],m['cx'],m['mask']))
    print(r,b,len(maps),maps[0],next(m for m in maps if m['mask']==1856))
    return dict(A=A,tested=1024,admissible=len(maps),best=maps[0],ranking=maps)
if __name__=='__main__':
    data={str(r):scan(r,b) for r,b in [(14,95),(13,127)]}
    (ROOT/'mask_search.json').write_text(json.dumps(data,indent=2))

