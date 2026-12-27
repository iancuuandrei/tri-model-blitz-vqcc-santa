from scale import *
from oracle import words
from class_opt import one_product
from rankfit import pick
from itertools import combinations
k,q,P,u,y,r=words(np.arange(1,256,dtype=np.int64),'root')
v=q-128
pre=cols(P,19)+cols(v,7)
post=cols(y,25)+cols(v,3)+cols(r,2)
from logic import factors
for inp in (pre,post):
 print('n',len(inp))
 for label in (k>=8,k==8,k==9,k==10,(k>=8)&(k!=9),(k>=8)&(k!=10),k>=9):
    p=pick(inp,label.astype(int),range(len(inp)))
    print('full',np.sum(label),'rank',len(factors(p[1])[1]) if p else None)
 for label in ((k>=8)&(k!=9),(k>=8)&(k!=10)):
    r0=one_product([x[:63] for x in inp],label[:63].astype(int))
    print(len(factors(r0[1])[1]))
 for i,j in combinations(range(len(inp)),2):
    p=pick(inp+[inp[i]&inp[j]],(k>=8).astype(int),range(len(inp)+1))
    if p:
        print('coarse one',i,j,len(factors(p[1])[1]));break
