# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""Search for reachable affine rewrites of Toffoli outputs, including X measurement."""
from prefix import solve
from core import *
import json,re

def packed(x):
    return int.from_bytes(np.packbits(x.astype(np.uint8)),'little')
def sample():
    n=3133452
    x=np.r_[np.arange(1,1025),np.linspace(1025,n,6144,dtype=np.int64),
            np.random.default_rng(180).integers(1,n+1,6144),
            [4**j+d for j in range(1,11) for d in (-1,0,1)]]
    # Include the rare -128 quotient boundary. It can otherwise alias
    # the zero-carry truth set of one of the rounded signed lifts.
    x=np.r_[x[x<=n],521286]
    return x
def find(lines):
    x=sample()
    one=packed(np.ones(len(x)))
    w=[packed((x>>i)&1) for i in range(36)]
    enabled=[];commands={};inverted=set()
    for i,line in enumerate(lines):
        t=line.split();op=t[0]
        if op=='BIT_INVERT':inverted.symmetric_difference_update([t[-1]]);continue
        if op=='PUSH_CONDITION':enabled.append(t[-1] in inverted);continue
        if op=='POP_CONDITION':enabled.pop();continue
        if not all(enabled) or 'if' in t:continue
        q=[int(e[1:]) for e in t[1:] if e.startswith('q')]
        if op=='X':w[q[0]]^=one
        elif op=='CX':w[q[1]]^=w[q[0]]
        elif op=='HMR':w[q[0]]=0
        elif op=='SWAP':w[q[0]],w[q[1]]=w[q[1]],w[q[0]]
        elif op in ('CCX','CSWAP'):
            a,b,z=q
            if op=='CSWAP':w[b]^=w[z]
            prod=w[a]&w[b]
            w[z]^=prod
            basis=w[:];basis[z]=0;basis.append(one)
            for name,test in [('linear',prod),('erase',w[z])]:
                sol=solve(basis,test)
                if sol is not None:
                    taps=[k for k in range(37) if sol>>k&1]
                    commands[i]=(name,taps,line)
                    break
            if op=='CSWAP':w[b]^=w[z]
    return commands

def rewrite(lines,commands):
    bit=1+max(int(u) for s in lines for u in re.findall(r'\bb(\d+)',s))
    out=[]
    for i,line in enumerate(lines):
        if i not in commands:
            out.append(line);continue
        kind,taps,expected=commands[i]
        assert line==expected
        op,a,b,t=line.split()
        if op=='CSWAP':out.append(f'CX {t} {b}')
        if kind=='erase':
            out.extend([f'HMR {t} b{bit}',f'CZ {a} {b} if b{bit}'])
            for q in taps:out.append(f'NEG if b{bit}' if q==36 else f'Z q{q} if b{bit}')
            bit+=1
        for q in taps:out.append(f'X {t}' if q==36 else f'CX q{q} {t}')
        if op=='CSWAP':out.append(f'CX {t} {b}')
    return out
def certify(kmx,commands):
    from branches import B
    ops,header,xq=B.parse_kmx(kmx)
    proved={}
    def check(i,s):
        j=i+len(header)
        name,taps,line=commands[j]
        assert ops[i].text==line
        a,b,t=ops[i].q
        x=s.q[b]
        if ops[i].code==B.C_CSWAP:x=x^s.q[t]
        diff=x&s.q[a]
        if name=='erase':diff^=s.q[t]
        for k in taps:diff^=s.valid if k==36 else s.q[k]
        mismatches=int(np.bitwise_count(diff).sum())
        assert not mismatches,(j,line,mismatches)
        proved[j]=commands[j]
    coverage=0
    for lo in range(1,3133453,393216):
        rows=np.arange(lo,min(lo+393216,3133453),dtype=np.int64)
        assert lo==1+coverage
        s=B.BitSim(ops,rows=rows,num_qubits=36,x_qubits=xq,outcome='zero')
        s.run(snaps=[i-len(header) for i in sorted(commands)],on_snap=check)
        assert s.x_restored() and s.scratch_clean()
        coverage+=s.n
        del s
    assert coverage==3133452
    return proved
