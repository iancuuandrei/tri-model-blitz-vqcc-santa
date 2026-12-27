# SPDX-License-Identifier: Apache-2.0
"""Direct full-rank 4+7 Walsh search and rank-one obstruction audit.
Run native.py global47 before this script. Uses no generated loader.
"""
import json,sys,subprocess
from pathlib import Path
sys.path.insert(0,'inherited')
from synth import *
def mixed(x):
    Y=0
    for i in range(1,76):
        y=((x>>(16*i))^x)&65535
        Y|=((y>>1)^((y&1)*32767))<<(15*(i-1))
    return Y
def analyze(k,w,seed):
    T=wordcols(w[:,k*5:k*5+5]^(w[:,(k-1)*5:k*5] if k else 0))
    M={};X=[x for t in T if add(M,x:=mixed(t),0) is None]
    r=len(X)
    rows=[sum(((x>>(15*i))&32767)<<(15*j) for j,x in enumerate(X)) for i in range(75)]
    F=perp(rows,15*r);D=len(F)
    assert D==15*r-75
    rng=Random(seed+73*k)
    # Force independent equations, including every projected Walsh panel.
    start={23:18,24:19,30:24}[r]
    steps=6;W=19
    P=[];B={}
    while len(P)<start+steps*W:
        x=mul(rng.getrandbits(D),F)
        if add(B,x,0) is None:P.append(x)
    def row(x):return ' '.join(str(sum((x>>(15*j+i)&1)<<j for j in range(r))) for i in range(15))
    inp=' '.join(map(str,[r,D,start,steps]))+'\n'+'\n'.join(map(row,F+P))+'\n'
    s=subprocess.check_output([str(Path('global47.exe').resolve())],input=inp.encode()).splitlines()
    hit,pairs=map(int,s[0].split())
    assert hit==0
    rec=[];constraints=P[:start];best=None
    for line in s[1:]:
        d,v,m,*rest=map(int,line.split())
        assert len(rest)==3*m
        if d>start:
            offset=start+(d-start-1)*W
            constraints.append(mul(v,P[offset:offset+W]))
        assert len(constraints)==d
        candidates=[]
        for a,b,f in zip(rest[::3],rest[1::3],rest[2::3]):
            fan=sum(1<<(15*j) for j in bits(f))
            assert 0<a<b<a^b and 0<f<1<<r
            candidates.append((a*fan,b*fan))
        S=span(x for pair in candidates for x in pair)
        cap=15*r-d
        assert len(S)<=cap
        assert not any((x&v).bit_count()%2 for v in constraints for x,_ in S.values())
        if len(S)==cap:
            assert all(solve(S,x) is not None for x in rows)
            best=d
        rec.append(dict(equations=d,planes=m,feature_rank=len(S),required_rank=cap,full_rank=len(S)==cap))
    # Uniform d-dimensional subspace of the full annihilator. A rank-two
    # restriction is proved for every plane because no nonzero rank-one
    # feature belongs to the mixed row space.
    d=15*r-2*131
    planes=(32767*32766//6)*((1<<r)-1)
    expectation=planes*((1<<(D-d))-1)*((1<<(D-d))-2)/(((1<<D)-1)*((1<<D)-2))
    return dict(k=k,rank=r,seed=seed,annihilator=D,rank_one_hits=hit,low_directions_checked=32767,initial_line_fan_pairs=pairs,
                search=rec,largest_full_rank_d=best,required_d_for_131_terms=d,
                expected_planes_uniform_at_131_terms=expectation)
if __name__=='__main__':
    words=np.load('inherited/guarded.npz')['angle_words']
    result=[]
    for k in range(15):
        v=analyze(k,words,8907)
        print(k,v['rank'],v['largest_full_rank_d'],v['expected_planes_uniform_at_131_terms'],[(x['equations'],x['planes'],x['feature_rank']) for x in v['search']],flush=True)
        result.append(v)
        Path('global47.json').write_text(json.dumps(result,indent=2)+'\n')
