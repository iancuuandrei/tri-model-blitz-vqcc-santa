# SPDX-License-Identifier: Apache-2.0
"""A complete XOR into one 12-bit target from the anchored B chart.

The root-labelled constructor is exclusively for the large local gate test.
The synthesis and the rank/Hankel implementation do not call it.
"""
import hashlib, json
from pathlib import Path
import numpy as np
from joint import SQ,RT,mul,inv,E,L

TENSOR=Path(__file__).resolve().parents[2]/'clean_sheet_290'/'receipts'/'shear.json'
def bits(w):return [i for i in range(12) if (w>>i)&1]
def circuit():
    terms=json.loads(TENSOR.read_text(encoding="utf-8-sig"))["VERIFIED"]["terms"]
    assert len(terms)==42
    terms=[(f,f,t) for f,t in terms]  # symmetric binary multiplication tensor
    for i in range(12):
        for j in range(12):
            z=0
            for f,m,t in terms:
                if ((f>>i)&(m>>j))&1:z^=t
            assert z==mul(1<<i,1<<j)
    ops=[]
    for i in range(35):
        for f,m,t in terms:
            p=[12*i+x for x in bits(f)]
            q=[420+12*i+x for x in bits(m)]
            r=[840+x for x in bits(SQ[t])]
            # Conjugate target fanout to work even on an arbitrary incoming target.
            before=[(z,p[0]) for z in p[1:]]+[(z,q[0]) for z in q[1:]]+[(r[0],z) for z in r[1:]]
            ops.extend(before)
            ops.append((p[0],q[0],r[0]))
            ops.extend(before[::-1])
    assert min(min(g) for g in ops)==0 and max(max(g) for g in ops)==851
    assert all(len(set(g))==len(g) for g in ops)
    assert sum(len(g)==3 for g in ops)==1470
    return ops

def run(w,ops):
    v=w.copy()
    for g in ops:
        if len(g)==2:
            i,j=g
            v[j]^=v[i]
        else:
            i,j,t=g
            v[t]^=v[i]&v[j]
    return v

def pack(data):
    return [int.from_bytes(np.packbits((x>>i)&1,bitorder="little"),"little")
            for x in data.T for i in range(12)]

def gate_trial(words,expected,ops):
    n=len(words)
    assert words.shape==(n,70) and expected.shape==(n,)
    mask=(np.arange(n,dtype=np.uint16)*193+87)&4095
    mask[::2]=0
    before=pack(np.column_stack((words,mask)))
    after=run(before,ops)
    assert after[:840]==before[:840] and after[840:]==pack((expected^mask)[:,None])
    assert run(after,ops[::-1])==before

# Ground truth test vector constructor. No moment decoder obtains these labels.
INV=np.asarray([0]+[inv(x) for x in range(1,4096)],dtype=np.uint16)
ROOTS=np.asarray(RT,dtype=np.uint16)
def times(a,b):return E[L[a]+L[b]]
def construct_for_test(data):
    n=len(data)
    xs=data[:,:35][:,::-1].copy()
    g=data[:,35:][:,::-1].copy()
    k=(xs!=0).sum(axis=1)
    # Interpolate sqrt(x/g) by Newton, adding one (0,1) if k<35.
    newton=np.where(xs==0,np.uint16(1),ROOTS[times(xs,INV[g])])
    for i in range(1,35):
        newton[:,i:]=times(newton[:,i:]^newton[:,i-1:-1],INV[xs[:,i:]^xs[:,:-i]])
    newton[np.arange(35)[None,:]>k[:,None]]=0
    coeff=np.zeros_like(newton)
    for i in range(34,-1,-1):
        col=coeff[:,:35-i]
        z=times(col,xs[:,i,None])
        z[:,1:]^=col[:,:-1]
        z[:,0]^=newton[:,i]
        col[:]=z
    assert (coeff[k<35,0]==1).all()
    # Direct moments for the payload and independent S_71 target.
    power=E[((L[xs].astype(np.int32)*35)%4095)]
    p=times(g,power)
    high=np.empty_like(xs)
    for i in range(35):
        high[:,i]=np.bitwise_xor.reduce(p,axis=1)
        p=times(p,xs)
    target=np.bitwise_xor.reduce(times(p,xs),axis=1)
    for row in np.flatnonzero(coeff[:,0]==0):
        d=int(np.flatnonzero(coeff[row])[0])
        assert k[row]==35
        for i in range(d):
            high[row,i]=np.bitwise_xor.reduce(times(g[row],E[(L[xs[row]].astype(np.int32)*2*i)%4095]))
    return np.column_stack((coeff,high)),target

def check_odd(cohort,additional):
    ops=circuit()
    h=hashlib.sha256()
    unusual=0
    for i in range(0,len(cohort),6400):
        words,target=construct_for_test(cohort[i:i+6400])
        gate_trial(words,target,ops)
        h.update(words.tobytes())
        unusual+=int((words[:,0]==0).sum())
    direct=np.asarray([[(int.from_bytes(c,'little')>>(12*i))&4095 for i in range(70)] for c,t in additional],np.uint16)
    gate_trial(direct,np.asarray([t for c,t in additional],np.uint16),ops)
    return dict(scope='B,V,z -> B,V,z XOR S_71. Only the gate test uses preconstructed chart packets.',
        weighted=102400,directed_shared=len(cohort)-102400,additional_from_moments=len(direct),
        exceptional_shared=unusual,chart_wires=840,target_wires=12,peak_Q=852,T_forward=1470,T_inverse=1470,
        CX_each=sum(len(g)==2 for g in ops),HMR=0,value_or_restore_errors=0,
        verified_tensor_entries=144,fixture_charts_sha256=h.hexdigest(),
        source_tensor_sha256=hashlib.sha256(TENSOR.read_bytes()).hexdigest(),
        ops_sha256=hashlib.sha256(json.dumps(ops,separators=(',',':')).encode()).hexdigest())


