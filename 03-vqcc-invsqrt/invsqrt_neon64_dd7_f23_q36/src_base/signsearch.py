# SPDX-License-Identifier: Apache-2.0
"""Search alternate linear and quadratic coordinates for releasing a MAIN wire.

A shear T(x)=x+a L(x) M(x) with L(a)=M(a)=0 is an involution.
Dropping direction d after T pairs x with x+d or x+e in the old keys,
where e=d+a. The choice is affine and constant on each square of the
plane spanned by d and e. Conflict edges must choose the other direction.
"""
from pathlib import Path
import numpy as np
from itertools import combinations
from prefix import solve,anf,compact
from oracle import words
import json
def sample():
    parts=[]
    for i in range(0,3133452,65536):
        x=np.arange(i+1,min(i+65536,3133452)+1,dtype=np.int64)
        k,q,p,u,y,r=words(x,'root')
        parts.append(np.unique((q&127)|((y>>16&63)<<7)))
    keys=np.unique(np.concatenate(parts))
    return keys
def projections(truth):
    def collisions(d):
        return [x for x,v in truth.items() if not v and truth.get(x^d,0)]
    bad={d:collisions(d) for d in range(1,256)}
    direct=min((len(f),d) for d,f in bad.items())
    print('minimum direct conflicts, direction',direct,flush=True)
    total=0;good=[];squares=0
    for d,e in combinations(range(1,256),2):
        total+=1
        zeros,ones=bad[e],bad[d]
        # If any conflict is incident to the same point in both
        # directions, neither choice works on this square.
        if set(zeros).intersection(ones):continue
        if {x^e for x in zeros}.intersection(x^d for x in ones):continue
        squares+=1
        rows=[d,e]+[v|256 for v in zeros+ones]
        cols=[sum(((v>>i)&1)<<j for j,v in enumerate(rows)) for i in range(9)]
        choice=solve(cols,((1<<len(ones))-1)<<(2+len(zeros)))
        if choice is not None:
            for x,v in truth.items():
                z=e if ((x|256)&choice).bit_count()%2 else d
                assert truth.get(x^z,v)==v
            good.append((d,e,choice))
    return dict(direct_minimum=direct[0],direction=direct[1],pairs=total,
                feasible_local_pairing=squares,affine_feasible=len(good),first=good[:8])
def two_steps(truth):
    # For two elementary shears, the dropped direction can differ by
    # either update vector. In the independent case it lies in a four-point
    # affine plane excluding zero. Every input needs a compatible neighbor.
    # This is only a necessary condition, since a global matching must
    # pick one neighbor at every point.
    bad=[sum(1<<int(x) for x,t in truth.items()
             if truth.get(x^d,t)!=t) for d in range(256)]
    checked=possible=0
    examples=[]
    for a in range(1,256):
        for b in range(a+1,256):
            ab=a^b
            for z in range(b+1,256):
                fourth=z^ab
                if fourth<=z:continue
                checked+=1
                if bad[a]&bad[b]&bad[z]&bad[fourth]:continue
                possible+=1
                if len(examples)<5:examples.append([a,b,z,fourth])
    return dict(direction_planes=checked,necessary_neighbor_condition=possible,first=examples)
def capacity(truth,cases=None):
    # Two distinct update directions generate a plane V. A discarded
    # direction outside V exchanges two distinct four-element cosets.
    # A perfect matching needs zeros(left)+ones(right) <= 4 and its
    # complement. A direction in V must pair points inside one coset.
    from itertools import combinations as pairs
    zeros={x for x,t in truth.items() if not t}
    ones={x for x,t in truth.items() if t}
    total=passed=inside=count=0
    examples=[]
    for a,b in pairs(range(1,256),2):
        c=a^b
        if c<=b:continue
        count+=1
        reps=[j for j in range(256) if j<(j^a) and j<(j^b) and j<(j^c)]
        assert len(reps)==64
        Z=[];O=[]
        for x in reps:
            coset={x,x^a,x^b,x^c}
            Z.append(len(zeros&coset));O.append(len(ones&coset))
        if not any(z+o==4 and z%2 for z,o in zip(Z,O)):
            inside+=1
            if cases is not None:cases.append((a,b,0))
        total+=63
        incompatible={reps[j]^reps[k] for j,z in enumerate(Z) for k,o in enumerate(O) if z+o>4}
        for d in reps[1:]:
            if d in incompatible:continue
            passed+=1
            if cases is not None:cases.append((a,b,d))
            if len(examples)<5:examples.append([a,b,d])
    return dict(planes=count,inside_parity_ok=inside,cross_pairs=total,
                cross_capacity_ok=passed,examples=examples)
def run():
    keys=sample()
    v=keys&127
    held=[keys>>(7+i)&1 for i in range(6)] # w17..w22
    B=[v>>i&1 for i in range(7)]
    m=held[3]
    X=v+(m<<7)
    t=dict(zip(map(int,X),map(int,held[4])))
    assert all(t[x]==y for x,y in zip(X,held[4]))
    result=dict(domain=3133452,keys=len(t),projection=projections(t),two_steps=two_steps(t),capacity=capacity(t),survivors=[],extra_inputs=[],tested_drops={})
    for mask in range(1,8):
        survivor=sum(held[3+i] for i in range(3) if mask>>i&1)&1
        if all(compact(B+[survivor],s) for s in held[3:]):result['survivors'].append(mask)
    for count in range(1,5):
        seq=held[4-count:4]
        p=anf(B+seq,held[4],5)
        result['extra_inputs'].append(dict(signs=list(range(21-count,21)),care=len(np.unique(v+((keys>>(11-count)&((1<<count)-1))<<7))),
                                      degree=max(map(len,p)) if p else None))
    for j in range(6):
        result['tested_drops'][f'w{j+17}']=compact(B+held[:j]+held[j+1:5],held[j]) is not None
    print(json.dumps(result,indent=2))
if __name__=='__main__':run()
