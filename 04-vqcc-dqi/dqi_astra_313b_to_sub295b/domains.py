# SPDX-License-Identifier: Apache-2.0
"""Check mathematical applicability of candidate witnesses, with concrete counterexamples."""
import hashlib,json
from pathlib import Path
from hoist6 import mul,prod,ROOT
g=ROOT.parent/'gf2_rank_forge_neon'
wave=g/'wave2_multiout/seeds'
path=ROOT/'fusion/fixed_input/runs/20261119T020200Z-return-payments/minorcircuit_22187.json'
def read(p):
    data=p.read_text().splitlines()
    base=10 if data[0].startswith('#') else 16
    return [tuple(map(lambda s:int(s,base),l.split())) for l in data[1:] if l.strip()]
def evaluate(t,x,y):
    s=0
    for a,b,w in t:
        if ((x&a).bit_count()&1) and ((y&b).bit_count()&1):s^=w
    return s
def power(y,p):
    while p>1:y=mul(y,y);p//=2
    return y
def test(p,exponent,rank):
    terms=json.loads(p.read_text())['terms'] if p.suffix=='.json' else read(p)
    assert len(terms)==rank
    mismatch=[]
    for i in range(12):
        for j in range(12):
            a,b=1<<i,1<<j
            v=evaluate(terms,a,b)
            want=mul(a,b)|(mul(a,power(b,exponent))<<12)
            assert v==want,(rank,i,j,v,want)
            expected=mul(a,b)|(mul(a,mul(b,b))<<12)
            if v!=expected:mismatch.append(dict(x=a,y=b,second_output=v>>12,required=expected>>12))
    return dict(source=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),rank=rank,power=exponent,
                exact_basis=144,aligned_basis_mismatches=len(mismatch),example=next(iter(mismatch),None))
def jet():
    p=wave/'terminal_jet_elliptic_216T.txt'
    terms=read(p)
    assert len(terms)==216
    for i in range(48):
        for j in range(48):
            x,y=1<<i,1<<j
            s,a=x&0xffffff,x>>24
            u,v=y&0xffffff,y>>24
            actual=evaluate(terms,x,y)
            assert actual==prod(s,u)|((prod(s,v)^prod(a,u))<<24)
    return dict(source=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),rank=216,basis_pairs=2304,
        independent_output_width=48,available_output_width_at_Q889=24,Q_for_direct_out_of_place=913,
        note='Direct accumulation needs both old words through the last input read. No claim excludes alternative schedules.')
if __name__=='__main__':
    data=dict(aligned=test(path,2,62),pair56=test(g/'fast_best_gf4096_xy_xy64_R56.txt',64,56),
        pair55=test(wave/'pair12_xy_xy64_55T.txt',64,55),jet=jet())
    print(data)
    (ROOT/'receipts/domains.json').write_text(json.dumps(data,indent=2))
