# SPDX-License-Identifier: Apache-2.0
"""Search for local quadratic forms of inverse measurement corrections."""
from core import *
from affine_erase import packed
from prefix import solve
from itertools import combinations
from collections import defaultdict
import json

def table(w,one,targets):
    active=[j for j,x in enumerate(w) if x not in (0,one)]
    keys=[()]+[(i,) for i in active]+list(combinations(active,2))
    basis={}
    for i,term in enumerate(keys):
        x=one
        for j in term:x&=w[j]
        if not x:continue
        z=1<<i
        while x:
            k=x.bit_length()-1
            if k not in basis:basis[k]=x,z;break
            p,m=basis[k]
            x^=p;z^=m
    for b,y in targets:
        out=0
        while y:
            k=y.bit_length()-1
            if k not in basis:break
            x,m=basis[k];y^=x;out^=m
        if not y:
            yield b,[t for i,t in enumerate(keys) if out>>i&1]

def spans(lines):
    gates=defaultdict(list);live=set();created={}
    for i,line in enumerate(lines):
        t=line.split()
        if 'if' in t:
            b=int(t[-1][1:])
            gates[b].append(i)
            if t[0] in ('CCX','CSWAP'):live.add(b)
        if t[0]=='HMR':created[int(t[-1][1:])]=i
    for b in sorted(live):
        a,end=gates[b][0],gates[b][-1]
        if lines[end].startswith('PUSH_CONDITION'):end+=2
        yield b,(created[b],a,end+1)
def explore(lines,n=2560):
    rng=np.random.default_rng(1525)
    x=np.r_[np.arange(1,257),rng.integers(1,3133453,n),np.linspace(1,3133452,512,dtype=np.int64)]
    one=packed(np.ones(len(x)))
    w=[packed((x>>i)&1) for i in range(36)]
    intervals=dict(spans(lines));targets={};proved={};origin={}
    asks=defaultdict(list)
    for b,(i,j,k) in intervals.items():
        asks[i+1].append(b)
        asks[j].append(b)
    opcount=0
    for i,line in enumerate(lines):
        if i in asks or opcount>=80:
            checks=[b for b in (targets if opcount>=80 else asks[i]) if b not in proved]
            if checks:
                for b,terms in table(w,one,[(b,targets[b]) for b in checks]):
                    proved[b]=dict(at=i,terms=terms,span=intervals[b])
                    print('hit',b,'origin',intervals[b],'at',i,'terms',len(terms),flush=True)
            if opcount>=80:opcount=0
        t=line.split();op=t[0]
        if 'if' in t:continue
        qs=[int(e[1:]) for e in t[1:] if e.startswith('q')]
        if op=='X':w[qs[0]]^=one
        elif op=='CX':w[qs[1]]^=w[qs[0]]
        elif op=='HMR':
            b=int(t[2][1:])
            if b in intervals:targets[b]=w[qs[0]]
            w[qs[0]]=0
        elif op=='SWAP':w[qs[0]],w[qs[1]]=w[qs[1]],w[qs[0]]
        elif op in ('CCX','CSWAP'):
            a,b,z=qs
            if op=='CSWAP':w[b]^=w[z]
            w[z]^=w[a]&w[b]
            if op=='CSWAP':w[b]^=w[z]
            opcount+=1
    print('spans',len(intervals),'matched',len(proved),flush=True)
    return proved
if __name__=='__main__':
    lines=(ROOT/sys.argv[1]/'invsqrt.kmx').read_text().splitlines()
    out=explore(lines)
    (ROOT/'tmp/ghost.json').write_text(json.dumps(out,indent=2))
