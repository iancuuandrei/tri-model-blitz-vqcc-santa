import sys; sys.path.insert(0,'tools')
from elf import *
from priv import vals
import math,collections
P=load_puzzles(PUZ)
def rd(fn):
    J={}; L=open(fn).read().split('\n'); i=0
    while i<len(L):
        if L[i][:2] not in('J ','R '): i+=1; continue
        z=L[i].split(); n=int(z[4] if z[0]=='J' else z[3]); J[z[1]]=[[a[0],int(a[1]),int(a[2]),int(a[3])] for a in (l.split() for l in L[i+1:i+1+n])]; i+=1+n
    return J
A=rd(sys.argv[1]); B=rd(sys.argv[2])
for i in A:
    if i not in B: continue
    p=P[i]; T=set(p.targets)|set(p.starts); a=set(v for v,*_ in vals(p,A[i]))-T; b=set(v for v,*_ in vals(p,B[i]))-T; h=collections.Counter(); k=collections.Counter()
    for v in a: q=min(int(math.log2(v))//10,5); h[q]+=1; k[q]+=v in b
    print(i[7:],len(a),len(b),' '.join(f'{10*q}+:{k[q]}/{h[q]}' for q in sorted(h)))
