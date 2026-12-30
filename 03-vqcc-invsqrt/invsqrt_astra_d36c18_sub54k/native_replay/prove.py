# SPDX-License-Identifier: Apache-2.0
"""Exhaustive branch proof for this narrow KMX grammar, using Python integer bit sets.

For every block controlled by one external HMR outcome, prove both data
maps agree, all local HMR coefficients vanish and the remaining phase
is an affine function of that outcome. Accumulate all such coefficients
through the straight-line body. Reject instructions outside this grammar.
"""
from pathlib import Path
import numpy as np
from fractions import Fraction
from hashlib import sha256
from collections import defaultdict
import sys, json, math, time
from kmb import encode

N=3133452
DATA={'X','CX','CCX','CSWAP'}
SIGNS={'NEG','Z','CZ'}

def decode(lines):
    known=set()
    used=defaultdict(list)
    controls=set()
    ops=[]
    for i,line in enumerate(lines[23:]):
        fields=line.split()
        name=fields[0]
        cond=-1
        if 'if' in fields:
            assert fields[-2]=='if'
            cond=int(fields[-1][1:])
            assert cond in known
            used[cond].append(i)
            fields=fields[:-2]
            if name in DATA or name=='PUSH_CONDITION':controls.add(cond)
        if name=='Z_POW':
            assert cond<0
            scale=Fraction(fields[2])*(1<<63)
            assert scale.denominator==1
            args=(int(fields[1][1:]),int(scale)%(1<<64))
        else:
            args=tuple(int(x[1:]) for x in fields[1:])
            if name=='HMR':
                assert cond<0 and args[1] not in known
                known.add(args[1])
            else:assert name in DATA|SIGNS|{'PUSH_CONDITION','POP_CONDITION'}
        ops.append((name,args,cond))
    windows={}
    stop=0
    for bit in sorted(controls,key=lambda b:used[b][0]):
        i,j=used[bit][0],used[bit][-1]+1
        assert i>=stop
        if ops[j-1][0]=='PUSH_CONDITION':
            assert ops[j][0] in SIGNS and ops[j+1][0]=='POP_CONDITION'
            j+=2
        stop=j
        for g,args,_ in ops[i:j]:
            if g=='HMR':
                assert args[1] not in controls
                assert not used[args[1]] or max(used[args[1]])<j
        windows[i]=(j,bit)
    return ops,windows,known

def data(q,g,w,one):
    if g=='X':q[w[0]]^=one
    elif g=='CX':q[w[1]]^=q[w[0]]
    elif g=='CCX':q[w[2]]^=q[w[0]]&q[w[1]]
    elif g=='CSWAP':
        k,a,b=w
        t=q[k]&(q[a]^q[b])
        q[a]^=t
        q[b]^=t
    else:raise ValueError(g)

def sign(q,g,w,one):
    if g=='NEG':return one
    if g=='Z':return q[w[0]]
    assert g=='CZ'
    return q[w[0]]&q[w[1]]

def repair(q,ops,one,outer,on):
    state=q.copy()
    local={}
    base=0
    pushed=False
    for g,w,b in ops:
        if g=='PUSH_CONDITION':
            assert not pushed and b==outer
            pushed=True
        elif g=='POP_CONDITION':
            assert b<0 and pushed
            pushed=False
        elif g=='HMR':
            assert not pushed
            local[w[1]]=state[w[0]]
            state[w[0]]=0
        elif g in SIGNS:
            assert b in local or b==outer or b<0
            if (not pushed or on) and (b!=outer or on):
                if b in local:local[b]^=sign(state,g,w,one)
                else:base^=sign(state,g,w,one)
        else:
            assert not pushed and b in (-1,outer)
            if b<0 or on:data(state,g,w,one)
    assert not pushed and not any(local.values())
    return state,base

def execute(ops,windows,start,stop):
    xs=np.arange(start,stop,dtype=np.int64)
    one=(1<<len(xs))-1
    def column(bit):
        return int.from_bytes(np.packbits((xs>>bit)&1,bitorder='little'),'little')
    q=[column(j) for j in range(22)]+[0]*14
    orig=q.copy()
    phase=np.zeros(len(xs),np.uint64)
    def add(mask,angle):
        bits=np.unpackbits(np.frombuffer(mask.to_bytes((len(xs)+7)//8,'little'),np.uint8),bitorder='little')[:len(xs)]
        phase[:]+=bits.astype(np.uint64)*np.uint64(angle)
    fixed=0
    debt={}
    i=0
    while i<len(ops):
        if i in windows:
            j,bit=windows[i]
            q0,s0=repair(q,ops[i:j],one,bit,False)
            q1,s1=repair(q,ops[i:j],one,bit,True)
            assert q0==q1,(i,bit)
            q=q0
            fixed^=s0
            debt[bit]^=s0^s1
            i=j
            continue
        g,w,b=ops[i]
        if g=='HMR':
            debt[w[1]]=q[w[0]]
            q[w[0]]=0
        elif g in SIGNS:
            if b<0:fixed^=sign(q,g,w,one)
            else:debt[b]^=sign(q,g,w,one)
        elif g=='Z_POW':add(q[w[0]],w[1])
        else:
            assert b<0
            data(q,g,w,one)
        i+=1
    assert q==orig
    assert not any(debt.values()),[i for i,v in debt.items() if v]
    if fixed:add(fixed,1<<63)
    # The verifier uses floor(sqrt(floor(2**130/x))) before rounding.
    roots=[math.isqrt((1<<130)//x) for x in range(start,stop)]
    ref=np.array([((z+1)>>1)%2**64 for z in roots],np.uint64)
    tol=np.array([z>>25 for z in roots],np.int64)
    err=np.abs((phase-ref).view(np.int64))
    assert np.all(err>=0)
    margin=tol-err
    assert margin.min()>0
    j=int(np.argmin(margin))
    ratio=err/tol
    return (int(margin[j]),j+start),(float(ratio.max()),int(ratio.argmax())+start),len(debt)

def prove(folder):
    t0=time.perf_counter()
    path=Path(folder)
    lines=(path/'invsqrt.kmx').read_text().splitlines()
    raw=encode(lines)
    assert raw==(path/'invsqrt.kmb').read_bytes()
    ops,windows,known=decode(lines)
    rows=[execute(ops,windows,x,min(x+262144,N+1)) for x in range(1,N+1,262144)]
    slack,which=min(r[0] for r in rows)
    ratio,worst=max(r[1] for r in rows)
    assert len({r[2] for r in rows})==1
    result=dict(kmb_sha256=sha256(raw).hexdigest(),inputs=N,measurements=len(known),
                external=rows[0][2],local=len(known)-rows[0][2],repair_intervals=len(windows),
                min_margin=slack,margin_witness=which,worst_ratio=ratio,worst_x=worst,
                x_restored=True,clean_workspace=True,all_measurement_coefficients_zero=True,
                seconds=time.perf_counter()-t0)
    (path/'independent.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)
if __name__=='__main__':prove(sys.argv[1] if len(sys.argv)>1 else 'output')
