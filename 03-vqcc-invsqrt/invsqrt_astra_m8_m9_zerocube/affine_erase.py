# SPDX-License-Identifier: Apache-2.0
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
    x=x[x<=n]
    return x
def width(lines):
    return 1+max(int(z) for line in lines for z in re.findall(r"\bq(\d+)",line))
def find(lines):
    cap=width(lines)
    x=sample()
    one=packed(np.ones(len(x)))
    w=[packed((x>>i)&1) for i in range(cap)]
    enabled=[];commands={}
    for i,line in enumerate(lines):
        t=line.split();op=t[0]
        if op=='PUSH_CONDITION':enabled.append(False);continue
        if op=='POP_CONDITION':enabled.pop();continue
        if enabled or 'if' in t:continue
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
                    taps=[k for k in range(cap+1) if sol>>k&1]
                    commands[i]=(name,taps,line)
                    break
            if op=='CSWAP':w[b]^=w[z]
    return commands

def rewrite(lines,commands):
    cap=width(lines)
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
            for q in taps:out.append(f'NEG if b{bit}' if q==cap else f'Z q{q} if b{bit}')
            bit+=1
        for q in taps:out.append(f'X {t}' if q==cap else f'CX q{q} {t}')
        if op=='CSWAP':out.append(f'CX {t} {b}')
    return out
def certify(kmx,commands):
    for start in range(1,3133453,800000):
        rows=np.arange(start,min(start+800000,3133453),dtype=np.int64)
        trial=certify_chunk(kmx,commands,rows)
        if set(trial)!=set(commands):return trial
    return commands
def certify_chunk(kmx,commands,rows):
    from branches import B
    ops,header,xq=B.parse_kmx(kmx)
    cap=1+max(max(o.q,default=0) for o in ops)
    s=B.BitSim(ops,rows=rows,num_qubits=cap,x_qubits=xq,outcome='zero')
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
        for k in taps:diff^=s.valid if k==cap else s.q[k]
        mismatches=int(np.bitwise_count(diff).sum())
        if not mismatches:proved[j]=commands[j]
        print(j,line,mismatches,flush=True)
    s.run(snaps=[i-len(header) for i in sorted(commands)],on_snap=check)
    assert s.x_restored() and s.scratch_clean()
    return proved
