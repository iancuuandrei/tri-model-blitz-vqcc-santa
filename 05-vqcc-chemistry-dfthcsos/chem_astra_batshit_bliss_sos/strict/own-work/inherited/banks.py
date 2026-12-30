# SPDX-License-Identifier: Apache-2.0
"""Recover the classical two-sided tensor factorization from our own source plans."""
from synth import *
NB=153
ALLH=(1<<NB)-1
FREE=[ALLH]+[sum(((i>>b)&1)<<i for i in range(NB)) for b in range(8)]
def extract(path):
    high={128:ALLH,0:0,1:0,2:0,**dict(enumerate(FREE[1:],3))}
    low={128:0,**{j:0 for j in range(3,11)},**{0:170,1:204,2:240}}
    def val(terms):
        return reduce(xor,(high[128 if q=='~' else int(q)] for q in terms)),reduce(xor,(low[128 if q=='~' else int(q)] for q in terms))
    outs=[];used=[];first=[]
    for line in Path(path).read_text().splitlines():
        p=line.split()
        if not p or p[0] not in ('s','c','e','m','l'):continue
        op=p[0];t=int(p[1])
        if op=='s':
            j=p.index('*');q=p.index('>') if '>' in p else len(p)
            h,y=val(p[3:j]);g,z=val(p[j+1:q])
            if t>=46:
                high[t]=h&g;low[t]=y&z
                if t>=50:
                    assert not (y or z)
                    used.append((h,g))
            else:
                fan=sum(1<<(i-11) for i in [t,*map(int,p[q+1:])])
                outs.append((y,z,h,g,fan))
                first.append(len(used))
        elif op=='c':
            for j in map(int,p[3:]):
                if j>=46:
                    assert j>=50
                    high[j]^=high[t]
        elif op in ('m','e'): high.pop(t);low.pop(t)
    return outs,used,first

def show(path):
    outs,used,first=extract(path)
    S=span(FREE)
    other=[(y,z,h,g,f) for y,z,h,g,f in outs if solve(S,h)==None or solve(S,g)==None]
    needs=[p for y,z,h,g,f in other for p in (h,g)]
    def r(a):return len(span(FREE+a))-9
    print(path,'products',len(outs),'high',len(used),'start',first[:4],'extra',sum(i==0 for i in first),'rank',r(needs))
    print([(i//2,r(needs[:i]),r(needs[i:])) for i in range(30,75,4)])
if __name__=='__main__':
    for p in sys.argv[1:]:show(p)
