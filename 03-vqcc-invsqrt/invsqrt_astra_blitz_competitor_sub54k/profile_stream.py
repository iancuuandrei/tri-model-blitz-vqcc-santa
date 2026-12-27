# SPDX-License-Identifier: Apache-2.0
"""Forensics only. Stream public instruction columns into aggregate statistics.
No KMB, operand stream or op list is ever written, and no synthesis module imports this file.
KMB packet layout per the published V30 notebook by lijiancheng123.
"""
import urllib.request as url,hashlib,struct,collections,json,sys
from fractions import Fraction
from pathlib import Path
src='https://www.kaggle.com/api/v1/datasets/download/manwithacat/vqcc-apache-public-picks/circuits%2Finvsqrt%2F064a11bfb481.kmb'
d=hashlib.sha256()
hist=collections.Counter()
with url.urlopen(src,timeout=30) as f:
 def read(n):
    v=f.read(n)
    assert len(v)==n
    d.update(v)
    return v
 header=struct.unpack('<16s4I9Q',read(104))
 columns={}
 for col in range(12):
    i,n=struct.unpack('<QQ',read(16));print(col,i,n); assert i==col
    if i==1:
        op=list(read(n))
    elif i in (2,3,4,5,6,7,8,9):
        columns[i]=iter(struct.unpack('<%dI'%(n//4),read(n)))
    elif i==10:
        columns[i]=iter([int.from_bytes(read(16),'little') for _ in range(n//16)])
    else:read(n)
 assert not f.read(1)
assert d.hexdigest()==json.loads(Path('analysis/public.json').read_text())['sha256']
# Shannon expansion for independent measurement outcomes with overwritten classical bits.
from functools import cache
nodes=[(-1,0,0),(-1,1,1)]
@cache
def node(k,a,b):
 if a==b:return a
 nodes.append((k,a,b));return len(nodes)-1
@cache
def ite(a,b,c):
 if a<=1:return b if a else c
 if b==c:return b
 k=max(nodes[t][0] for t in (a,b,c))
 def sub(h):return ite(*(nodes[t][h] if nodes[t][0]==k else t for t in (a,b,c)))
 return node(k,sub(1),sub(2))
@cache
def prob(t):
 if t<=1:return Fraction(t)
 _,a,b=nodes[t]
 return (prob(a)+prob(b))/2
stack=[1]; reg=collections.defaultdict(int);chg=[];hm=[];ph=[]
for i,b in enumerate(op):
 code=b&63; nq=code>>4
 q=[next(columns[8-nq*(nq+1)//2+j]) for j in range(nq)]
 target=next(columns[8]) if b&64 else None
 cond=next(columns[9]) if b&128 else None
 hist[code]+=1
 active=stack[-1] if cond is None else ite(stack[-1],reg[cond],0)
 if code==2:
    reg[target]=ite(active,ite(reg[target],0,1),reg[target])
 elif code==1:
    if cond is None:stack.pop()
    else:stack.append(active)
 elif code==16 and target is not None:
    reg[target]=ite(active,node(i,0,1),reg[target]);hm.append(i)
 elif nq==3:
    chg.append((i,prob(active),code,q))
 elif code==19:
    a=next(columns[10])
    ph.append((i,max(0,128-((a & -a).bit_length()-1)),q[0],prob(active)))
print(header[2:],hist,len(hm),len(chg),sum(z[1] for z in chg),sum(c for i,p,q,c in ph if p==3),sum(c for i,p,q,c in ph if p>3))
assert sum(z[1] for z in chg)==Fraction(44437,32)
def group(start,end):
    return [z for z in chg if start<=z[0]<end]
if len(sys.argv)>1:
 for span in sys.argv[1:]:
    a,b=map(int,span.split('-'));g=group(a,b)
    print(a,b,len(g),float(sum(z[1] for z in g)))
    print(' '.join(str(i)+'/'+','.join(str(r) for r in q)+('~'+str(c) if c!=1 else '') for i,c,k,q in g))
else:
 prev=0;port=[]
 for z in chg+[(len(op)+500,0,0,[])]:
    if z[0]-prev>=39 and port:
        print(port[0][0],port[-1][0],len(port),float(sum(y[1] for y in port)),port[0][-1],port[-1][-1])
        port=[]
    prev=z[0];port.append(z)
if Path('cuts.json').exists():
 cuts=json.loads(Path('cuts.json').read_text())
 result={}
 for (name,lo),hi in zip(cuts.items(),list(cuts.values())[1:]+[len(op)]):
    g=group(lo,hi);result[name]=dict(begin=lo,end=hi,static=len(g),expected=float(sum(z[1] for z in g)),hmr=sum(lo<=i<hi for i in hm))
 print(result)
 Path('analysis/v30_stages.json').write_text(json.dumps(result,indent=2))



