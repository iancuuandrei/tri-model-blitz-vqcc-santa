# SPDX-License-Identifier: Apache-2.0
"""All linear columns and all quadratic cross terms of each changed block.
Run from tandem_39_40 via python -I -B guard.py s3/test_columns.py.
"""
from primitives76 import A, NS, Builder, places, scope, wave
import sweep76,joint76
from itertools import combinations
from pathlib import Path
import json


class Columns(Builder):
    """Prove that every product control depends only linearly on source bits.
    A monotone over-approximation suffices. No product can consume a result,
    a dirty tail bit, or a spectator, even via a linear change of coordinates.
    """
    def __init__(self,n):
        shots = 1+865+n*(n-1)//2
        super().__init__(shots,4038)
        self.tainted = [j>=n and j<865 for j in range(889)]
        self.measured = []
        data = [bytearray((shots+7)//8) for _ in range(n)]
        for k,(i,j) in enumerate(combinations(range(n),2),866):
            data[i][k//8] |= 1<<(k%8)
            data[j][k//8] |= 1<<(k%8)
        for j in range(865):
            self.state[j] = (1<<(j+1)) | (int.from_bytes(data[j],'little') if j<n else 0)

    def cx(self,x,y):
        if type(x) is int:
            self.tainted[y] |= self.tainted[x]
            self.state[y] ^= self.state[x]
            self.cx_count += 1
        else:
            super().cx(x,y)

    def ccx(self,x,y,z):
        assert not self.tainted[x] and not self.tainted[y]
        self.tainted[z]=True
        super().ccx(x,y,z)

    def swap(self,x,y):
        if type(x) is int:
            self.tainted[x],self.tainted[y]=self.tainted[y],self.tainted[x]
        super().swap(x,y)

    def hmr(self,w,m):
        for q in w:
            assert not self.tainted[q]
            self.measured.append(self.state[q])
        super().hmr(w,m)


def compare(f,p,m,triple):
    k = 3 if triple else 1
    d = p.d
    off = iter(range(865))
    def words(n):
        return [[next(off) for _ in range(12)] for _ in range(n)]
    c = words(m+1)
    units = [words(2) for _ in range(k)]
    tails = [words(m) for _ in range(k)]
    count = 12*(m+1+2*k)
    src = f['flat'](c[:2])
    tar = [f['flat'](u) for u in units]
    o,z = Columns(count),Columns(count)
    if triple and m>7:
        wave.xform3_polarized(o,tails[1:]+tails[:1],units[1:]+units[:1],c,d,True,f)
    else:
        for unit,tail in zip(units,tails):
            f['xform'](o,tail,unit,c,d,True)
    f['native_place'](o,[c[:2],*units],d)
    before = [A.emit_prefix(o,src,t) for t in tar]
    if triple:
        after = joint76.emit(f,wave,z,tails,units,c,d)
        f['native_place'](z,[c[:2],*units],d)
    else:
        ops = sweep76.Sweeps(f)
        ops.original = A.emit_prefix
        ops.defer(z,tails,units,c,d,lambda:f['xform'](z,tails[0],units[0],c,d,True),'column')
        f['native_place'](z,[c[:2],*units],d)
        after = [ops.consume(z,src,tar[0],2048)]
        assert not ops.pending
    assert o.state==z.state and o.measured==z.measured and o.phase==z.phase
    for b,recs in ((o,before),(z,after)):
        for r in recs:
            A.free_product_mask(b,r)
        b.check()
    assert o.ccx_count-z.ccx_count == (107 if triple and m>7 else 84 if triple else 15)
    return dict(m=m,d=d,rows=k,shots=o.shots,variables=count,quadratic=count*(count-1)//2,
                T0=o.ccx_count,T1=z.ccx_count,matched_HMR=len(z.measured),
                CX_delta=z.cx_count-o.cx_count,SWAP_delta=z.swaps-o.swaps)


def main():
    f=scope(NS(A=A))
    rows=[]
    for i,p in enumerate(places[:8]):
        m=15-2*i
        r=compare(f,p,m+1,False)
        rows.append(dict(group='R',fw=1,rv=1,**r))
        plain=compare(f,p,m,False)
        rows.append(dict(group='Q_H',fw=int(m>1),rv=(0 if m>=7 else 2+int(m>1)),**plain))
        if m>=7:
            group=compare(f,p,m,True)
            rows.append(dict(group='triple',fw=0,rv=1,**group))
    def total(key):
        return sum(r[key] for r in rows)
    def weighted(key):
        return sum(r[key]*(r['fw']+r['rv']) for r in rows)
    out = {'VERIFIED_isolated':dict(layouts=len(rows),columns=total('shots'),
               quadratic=total('quadratic'),linear=865*len(rows),
               HMR_columns=total('matched_HMR'),errors=0,rows=rows),
           'PROJECTED':dict(old_T=weighted('T0'),new_T=weighted('T1'),
               delta_CX=weighted('CX_delta'),delta_SWAP=weighted('SWAP_delta'),
               saved_T=weighted('T0')-weighted('T1'),Q=889)}
    assert out['PROJECTED']['saved_T']==977
    print(len(rows),total('shots'), total('quadratic'), total('matched_HMR'),out['PROJECTED'])
    Path('columns.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    main()
