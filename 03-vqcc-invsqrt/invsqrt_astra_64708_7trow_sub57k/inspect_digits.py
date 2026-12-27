from core import *
from digit_search import patterns
from prefix import *
from synthesis import *
import itertools
s=patterns()
for nq in range(2,6):
 ns=['v'+str(i) for i in range(7)]+['y'+str(i) for i in range(6,nq+5)]
 # for this digit, conditioned on v and later signs
 for j in range(7,len(ns)):
    sub=ns[:j]+ns[j+1:]
    f=anf([s[k] for k in sub],s[ns[j]],6)
    if f:print(nq,ns[j],len(f),max(map(len,f)),quad_cost(f))
for j in range(6,9):
 ns=['v'+str(i) for i in range(7)]+['y'+str(j+1)]
 print(j,anf([s[k] for k in ns],s['y'+str(j)],7))
print('numerical scales')
from oracle import words
from rare import cols
x=np.arange(1,256,dtype=np.int64)
k,q,p,u,y,r=words(x,'root')
for arr in [cols(p,19)+cols(q,7),cols(y,25)+cols(q,3)+cols(r,2)]:
 for f in [k>7,k==8,k==9,k==10,(k>7)&(k!=9),(k>7)&(k!=10)]:
    xx,z,one=compact(arr,f.astype(int))
    print(sum(f),len(xx),one.bit_count(),np.linalg.matrix_rank(np.array(arr,dtype=float)),len(anf(arr,f.astype(int),2)))
for n in [63,255]:
 print(n,len(set(zip(q[:n],k[:n]))),len(set(q[:n])))

