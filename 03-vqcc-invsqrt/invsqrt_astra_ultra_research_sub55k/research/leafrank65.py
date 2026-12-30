# SPDX-License-Identifier: Apache-2.0
"""Necessary degrees even allowing any implementation of the last two digits."""
from lift_phase import *
def inspect():
    s=json.loads((BASE/'receipts/leafmain.json').read_text())
    m=np.array(s['minimum'],I)
    active=np.array(s['counts'],I)>0
    data=[]
    for limit in [0,15000000,40000000,60000000,61689477]:
        ok=(m>=limit)&active[:,None]
        assert np.all(np.any(ok,axis=1)==active)
        rows=[]
        for mask in [1,2,3]:
            bits=np.array([(int(k)&mask).bit_count()%2 for k in range(4)],I)
            z=np.any(ok[:,bits==0],axis=1);o=np.any(ok[:,bits==1],axis=1)
            idx=np.flatnonzero(z^o);v=[(idx>>i)&1 for i in range(8)]
            y=o[idx].astype(I)
            t=test(v,[y],8)
            rows.append(dict(mask=mask,forced=len(idx),degree=t[0][0],witness=t[0][1]))
        assert min(r['degree'] for r in rows)>=4
        print(limit,[(q['forced'],q['degree'])for q in rows])
        data.append(dict(margin=limit,projections=rows))
    write('leafrank65',dict(N=N,active=int(active.sum()),minimum_products=4,lower_degree_tests=data,scope='same t=5 state, 8 local inputs, fixed other digits/angles and deterministic cell output'))
if __name__=='__main__':inspect()
