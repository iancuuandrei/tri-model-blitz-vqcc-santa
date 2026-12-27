# SPDX-License-Identifier: Apache-2.0
"""Independent all-outcome proof by classical transfer functions and symbolic phase coefficients."""
import json,sys,hashlib,time
from pathlib import Path
from collections import defaultdict,Counter
from fractions import Fraction
from itertools import product
import numpy as np
ROOT=Path(__file__).resolve().parent
N=3133452
DATA={'CCX','CSWAP','SWAP','CX','X'}
PH={'NEG','CZ','Z'}
def parse(file):
    ops=[];birth={};uses=defaultdict(list);ctrl=set()
    lines=file.read_text().splitlines()
    assert lines[:23]==[f'APPEND_TO_REGISTER q{i} r0' for i in range(22)]+['REGISTER r0 "x"']
    for i,line in enumerate(lines[23:]):
        name,*args=line.split()
        assert name in DATA|PH|{'HMR','PUSH_CONDITION','POP_CONDITION','BIT_STORE0','Z_POW'}
        cond=None
        if 'if' in args:
            assert args[-2]=='if'
            cond=int(args[-1][1:]);args=args[:-2]
            assert cond in birth
            uses[cond].append(i)
            if name not in PH:ctrl.add(cond)
        q=[int(a[1:]) for a in args if a.startswith('q')]
        assert all(0<=j<36 for j in q)
        assert len(set(q))==len(q)
        bit=None
        if name=='HMR':
            bit=int(args[-1][1:])
            assert cond is None and bit not in birth
            birth[bit]=i
        if name=='BIT_STORE0':
            bit=int(args[0][1:])
            assert bit in birth and cond is not None and bit!=cond
            uses[bit].append(i);ctrl.add(bit)
        if name=='Z_POW':
            assert cond is None
            a=Fraction(args[-1])*(1<<63)
            assert a.denominator==1
            bit=int(a)%(1<<64)
        ops.append((name,q,cond,bit))
    groups=[]
    for a,b,key in sorted((min(uses[k]),max(uses[k])+1,k) for k in ctrl):
        if ops[b-1][0]=='PUSH_CONDITION':
            assert ops[b][0] in PH and ops[b+1][0]=='POP_CONDITION'
            b+=2
        if not groups or groups[-1][1]<=a:groups.append([a,b,[key]])
        else:
            groups[-1][1]=max(b,groups[-1][1])
            groups[-1][2].append(key)
    for a,b,C in groups:
        assert all(birth[k]<a and uses[k][-1]<b for k in C)
        for k,pos in birth.items():
            if a<=pos<b:
                assert k not in ctrl and (not uses[k] or uses[k][-1]<b)
    return ops,groups,birth,uses
def transfer(ops,groups,birth,uses,x):
    one=(1<<len(x))-1
    def pack(a):return int.from_bytes(np.packbits(a.astype(np.uint8),bitorder='little'),'little')
    orig=[pack((x>>i)&1) for i in range(22)]+[0]*14
    q=orig[:];debt={};fixed=0;rot=[];dynamic=Fraction()
    def data(g,r,t):
        if g=='X':t[r[0]]^=one
        elif g=='CX':t[r[1]]^=t[r[0]]
        elif g=='CCX':t[r[2]]^=t[r[0]]&t[r[1]]
        elif g=='SWAP':t[r[0]],t[r[1]]=t[r[1]],t[r[0]]
        elif g=='CSWAP':
            m=t[r[0]]&(t[r[1]]^t[r[2]]);t[r[1]]^=m;t[r[2]]^=m
        else:raise ValueError(g)
    def phase(g,r,t):
        if g=='Z':return t[r[0]]
        if g=='CZ':return t[r[0]]&t[r[1]]
        assert g=='NEG'
        return one
    def check(i,d,k):
        if not uses[k] or uses[k][-1]==i:
            v=d.pop(k)
            assert not v,('nonzero symbolic sign',k,i,v.bit_count())
    def normal(a,b):
        nonlocal fixed,dynamic
        for i in range(a,b):
            g,r,k,t=ops[i]
            if g in DATA:
                assert k is None
                data(g,r,q)
                dynamic+=int(g in ('CCX','CSWAP'))
            elif g=='HMR':
                debt[t]=q[r[0]];q[r[0]]=0;check(i,debt,t)
            elif g in PH:
                if k is None:fixed^=phase(g,r,q)
                else:debt[k]^=phase(g,r,q);check(i,debt,k)
            else:
                assert g=='Z_POW'
                rot.append((t,q[r[0]]))
    pos=0
    for a,b,C in groups:
        normal(pos,a)
        count=0
        for bs in product([0,1],repeat=len(C)):
            bits=dict(zip(C,bs));expected=0
            for k in C:
                if bits[k]:expected^=debt[k]
            local={};state=q[:];stack=[];sgn=0
            for i in range(a,b):
                g,r,k,t=ops[i]
                enabled=all(stack)
                if g=='PUSH_CONDITION':stack.append(bits[k]);continue
                if g=='POP_CONDITION':stack.pop();continue
                if g=='HMR':
                    assert not stack and k is None
                    local[t]=state[r[0]];state[r[0]]=0
                    check(i,local,t);continue
                if k in local:
                    assert g in PH
                    if enabled:local[k]^=phase(g,r,state)
                    check(i,local,k);continue
                if k is not None:enabled=enabled and bits[k]
                if g=='BIT_STORE0':
                    assert t in bits
                    if enabled:bits[t]=0
                elif g in DATA:
                    if enabled:
                        data(g,r,state);count+=int(g in ('CCX','CSWAP'))
                else:
                    assert g in PH and k in bits
                    if enabled:sgn^=phase(g,r,state)
            assert not stack and not local
            assert sgn==expected,('branch sign',a,b,bs,(sgn^expected).bit_count())
            if not any(bs):ref=state
            else:assert state==ref,('branch data',a,b,bs)
        dynamic+=Fraction(count,1<<len(C))
        for k in C:del debt[k]
        q=ref;pos=b
    normal(pos,len(ops))
    assert q==orig and not debt
    return dynamic,rot,fixed
def prove(folder):
    start=time.time()
    path=ROOT/folder/'invsqrt.kmx'
    ops,groups,birth,uses=parse(path)
    count=sum(1<<len(c) for _,_,c in groups)
    charge=None
    fit=json.loads((ROOT/'analysis/fit.json').read_text())
    from numeric import reference
    from oracle import words
    from router import observable
    mval=(1<<63)-1
    ratio=0
    badx=None
    for a in range(1,N+1,131072):
        x=np.arange(a,min(a+131072,N+1),dtype=np.int64)
        price,rot,sign=transfer(ops,groups,birth,uses,x)
        if charge is None:charge=price
        assert price==charge
        def unpack(word):
            return np.unpackbits(np.frombuffer(word.to_bytes((len(x)+7)//8,'little'),np.uint8),bitorder='little',count=len(x))
        phase=unpack(sign).astype(np.uint64)<<63
        k,q,p,u,y,r=words(x,'root')
        assert np.all((u^p)>=0) and np.all(((u^(p>>7))&1)==0)
        obs=observable(y,k)
        seen=[]
        for angle,mask in rot:
            active=unpack(mask)
            phase+=np.uint64(angle)*active.astype(np.uint64)
            if angle%(1<<61):
                signed=angle if angle<1<<63 else angle-(1<<64)
                j=fit['angles'].index(abs(signed))
                assert (signed<0)==fit['mask'][j]
                assert np.all(active==(((obs>>j)&1)^int(fit['mask'][j])))
                seen.append(j)
        assert sorted(seen)==list(range(33))
        expected=(obs.astype(np.uint64)<<28)+np.uint64(fit['bias']%(1<<64))
        for j,d in enumerate(fit['delta']):expected+=(((obs>>j)&1)*d).astype(np.uint64)
        assert np.array_equal(expected,phase)
        tar,tol=reference(x)
        err=np.abs((phase-tar).view(np.int64))
        slack=tol-err
        assert np.all(slack>0)
        if int(slack.min())<mval:
            mval=int(slack.min()); badx=a+int(slack.argmin())
        ratio=max(ratio,float(np.max(err/tol)))
    assert mval==fit['margin']
    record=json.loads((path.parent/'build.json').read_text())
    assert record['estimate']==float(charge)
    assert record['kmx_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    assert record['kmb_sha256']==hashlib.sha256((path.parent/'invsqrt.kmb').read_bytes()).hexdigest()
    from binary import encode
    assert encode(path.read_text())==(path.parent/'invsqrt.kmb').read_bytes()
    result=dict(kmx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),domain=N,measurements=len(birth),
                rotation_masks=len(seen),min_slack=mval,worst_slack_x=badx,max_error_fraction=ratio,rotation_mismatches=0,independent_repair_groups=len(groups),local_assignments=count,largest_group=max(len(c) for _,_,c in groups),
                differing_data_branches=0,residual_sign_coefficients=0,dirty_outputs=0,expected_products=str(charge),
                seconds=time.time()-start)
    print(result,flush=True)
    (path.parent/'measurement_proof.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':prove(sys.argv[1])

