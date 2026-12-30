# SPDX-License-Identifier: Apache-2.0
"""Exact quadratic resynthesis in a moving affine frame.

Inside short windows a product may have several destinations through CNOT
fanout. If all nonlinear destinations are the same vector, conjugate that
vector to a single pivot, reduce the alternating matrix by elimination,
and replay the Clifford part. Every decision is independent of test inputs.
"""
from core import Tape,K,ONE
from logic import plain
from functools import lru_cache

N=36
CONST=1<<N
def bits(v):
    while v:
        t=v&-v
        yield t.bit_length()-1
        v^=t

def operands(t):
    return [int(w[1:]) for w in t[1:] if w.startswith('q')]

def cross(p,a,b):
    for i in bits(a):
        for j in bits(b):
            q=tuple(k for k in sorted({i,j}) if k!=N)
            p.symmetric_difference_update([q])

def window(block):
    x=[1<<i for i in range(N)]
    affine=[];terms=[];directions=[]
    for s in block:
        t=s.split();op=t[0];q=operands(t)
        if op=='X':x[q[0]]^=CONST
        elif op=='CX':
            a,b=q;x[b]^=x[a]
            for k,d in enumerate(directions):
                if d>>a&1:directions[k]^=1<<b
        elif op=='CCX':
            a,b,c=q
            if any(d&((1<<a)|(1<<b)) for d in directions):return
            terms.append((x[a],x[b]));directions.append(1<<c)
            continue
        else:return
        affine.append(s)
    if len(set(directions))!=1:return
    d=directions[0]
    for s in reversed(affine):
        if s.startswith('CX '):
            a,b=operands(s.split())
            if d>>a&1:d^=1<<b
    pivot=next(bits(d))
    if any((v&d).bit_count()%2 for z in terms for v in z):return
    p=set()
    for a,b in terms:cross(p,a&~(1<<pivot),b&~(1<<pivot))
    t=Tape(36)
    for i in bits(d^(1<<pivot)):t.cx(pivot,i)
    plain(t,pivot,list(range(N)),sorted(p))
    for i in bits(d^(1<<pivot)):t.cx(pivot,i)
    if t.toffolis()>=len(terms):return
    ans=K.kmx_text(t,list(range(22))).splitlines()[23:]+affine
    return ans,len(terms)-t.toffolis()

def resynthesize(lines):
    out=[];matches=[];k=0
    while k<len(lines):
        s=lines[k]
        if s.startswith('CCX ') and ' if ' not in s:
            ends=[]
            for j in range(k+1,min(k+121,len(lines))):
                y=lines[j]
                if not y.startswith(('CX ','X ','CCX ')) or ' if ' in y:break
                if y.startswith('CCX '):
                    ends.append(j+1)
                    if len(ends)>=4:break
            for j in reversed(ends):
                r=window(lines[k:j])
                if r:
                    block,save=r
                    matches.append([k,j,save])
                    out+=block;k=j
                    break
            else:
                out.append(s);k+=1
        else:
            out.append(s);k+=1
    return out,matches

def cancel_phases(lines):
    # Diagonal signs of order two commute while their operands stay
    # unchanged. A classical write, stack change or new HMR is a barrier.
    live={};out=[];removed=0
    for s in lines:
        t=s.split();op=t[0]
        if op in ('Z','CZ','NEG'):
            if op=='CZ':
                t[1:3]=sorted(t[1:3])
            key=tuple(t)
            if key in live:
                out[live.pop(key)]=None;removed+=2;continue
            live[key]=len(out)
        elif op in ('X','CX','CCX','SWAP','CSWAP'):
            targets=['q'+str(i) for i in operands(t)[-2 if op.endswith('SWAP') else -1:]]
            live={k:v for k,v in live.items() if not set(targets).intersection(k)}
        elif op!='Z_POW':live.clear()
        out.append(s)
    return [s for s in out if s],removed
def reduce_circuit(lines):
    lines,matches=resynthesize(lines)
    lines,removed=cancel_phases(lines)
    return lines,dict(rank_reductions=matches,products_saved=sum(x[-1] for x in matches),signs_cancelled=removed)
if __name__=='__main__':
    import sys
    from core import ROOT
    p=ROOT/sys.argv[1]/'invsqrt.kmx'
    l,d=reduce_circuit(p.read_text().splitlines())
    print(d)
