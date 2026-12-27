# SPDX-License-Identifier: Apache-2.0
"""Verify GF(4096) tensor identities and the exact code used in the extractor."""
import hashlib,json
from pathlib import Path
from functools import reduce
from operator import xor
base=Path(__file__).resolve().parent
forge=base.parent/'gf2_rank_forge_neon'
wave=forge/'wave2_multiout/seeds'
def mul(x,y):
    v=0
    while y:
        if y&1:v^=x
        x=(x<<1)^(0x1053 if x&2048 else 0)
        y>>=1
    return v
def kmul(x,y):
    a=x&4095;b=x>>12;c=y&4095;d=y>>12
    return mul(a,c)^mul(2048,mul(b,d))^((mul(a,d)^mul(b,c)^mul(b,d))<<12)
def result(terms,x,y):return reduce(xor,(v for l,r,v in terms if (l&x).bit_count()%2 and (r&y).bit_count()%2),0)
def check(path):
    if path.suffix=='.json':terms=json.loads(path.read_text())['terms']
    else:
        radix=10 if path.name.startswith('fast') else 16
        terms=[[int(v,radix) for v in l.split()] for l in path.read_text().splitlines()[1:] if l]
    data=dict(name=path.name,T=len(terms),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if len(terms)==216:
        for i in range(48):
            for j in range(48):
                x,y=1<<i,1<<j
                u,v=x&0xffffff,y&0xffffff
                z=kmul(u,v)^((kmul(u,y>>24)^kmul(x>>24,v))<<24)
                assert result(terms,x,y)==z
        data['checked']=2304
        return data
    a=b=0
    for i in range(12):
        for j in range(12):
            x,y=1<<i,1<<j
            y2=y64=mul(y,y)
            for _ in range(5):y64=mul(y64,y64)
            ans=result(terms,x,y)
            a+=ans!=(mul(x,y)|(mul(x,y2)<<12))
            b+=ans!=(mul(x,y)|(mul(x,y64)<<12))
    assert (a==0)==(len(terms) in (62,67)) and (b==0)==(len(terms) in (55,56))
    return dict(**data,checked=144,errors_for_square=a,errors_for_conjugate=b)
if __name__=='__main__':
    d=[check(p) for p in (base/'fusion/fixed_input/runs/20261119T020200Z-return-payments/minorcircuit_22187.json',forge/'fast_best_gf4096_xy_xy64_R56.txt',wave/'pair12_xy_xy64_55T.txt',wave/'xy_xy2_67T.txt',wave/'terminal_jet_elliptic_216T.txt')]
    (base/'receipts/tensors.json').write_text(json.dumps(d,indent=2))
    print(d)

