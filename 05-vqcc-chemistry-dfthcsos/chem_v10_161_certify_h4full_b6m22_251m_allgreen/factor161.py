# Modified for #161. Source schedule extraction adapted from Astra #148.
# SPDX-License-Identifier: Apache-2.0
"""Factor the fixed loader circuits into affine products, linear maps and erasure polynomials."""
import sys,hashlib,zipfile,io,json
from pathlib import Path
sys.path.insert(0,'src')
import kmb77
def h(b):return hashlib.sha256(b).hexdigest()
def factor(ops):
    # Recover the largest symmetric product conjugation in canonical order.
    at=0
    for i,(name,*qs) in enumerate(ops):
        if name!='CCX':continue
        a,b,t=qs
        u,v,w=1<<a,1<<b,1<<t
        last=[129,129,129]
        mode=2
        j=0
        while i-j>at and i+j+1<len(ops) and ops[i-j-1]==ops[i+j+1]:
            op=ops[i-j-1]
            if op[0] not in ('CX','X'):break
            x=128 if op[0]=='X' else op[1]
            y=op[-1]
            if y==b and mode==2 and x!=a and x!=t:new,k=2,x
            elif y==a and mode>=1 and x!=t:new,k=1,x
            elif x==t and y!=a and y!=b:new,k=0,y
            else:break
            if k>=last[new]:break
            mode=new
            last[mode]=k
            if mode==2:v|=1<<x
            elif mode==1:u|=1<<x
            else:w|=1<<y
            j+=1
        yield from linear(ops[at:i-j])
        yield ['product',a,b,t,hex(u),hex(v),hex(w)]
        at=i+j+1
    yield from linear(ops[at:])
def linear(ops):
    i=0
    while i<len(ops):
        op=ops[i];i+=1
        if op[0]=='HMR':
            terms=[]
            while i<len(ops) and ops[i][0] in ('NEG','Z','CZ') and ops[i][-1]==op[2]:
                terms.append(ops[i][1:-1]);i+=1
            yield ['erase',op[1],op[2],terms]
        else:
            assert op[0] in ('CX','X'),op
            x=128 if op[0]=='X' else op[1]
            last=op[-1]
            w=1<<last
            while i<len(ops) and ops[i][:-1]==op[:-1] and ops[i][-1]>last:
                last=ops[i][-1];w|=1<<last;i+=1
            yield ['add',x,hex(w)]

