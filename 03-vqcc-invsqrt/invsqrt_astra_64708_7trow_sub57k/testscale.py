from searchscale import *
from scale import *
from oracle import words
k,q,P,u,y,r=words(np.arange(1,256,dtype=np.int64),'root')
v=q-128
pre=cols(P,19)+cols(v,7)
post=cols(y,25)+cols(v,3)+cols(r,2)
from logic import factors
for inp,flag in [(pre,True),(post,False)]:
    A,B=fit(inp,k>=8,flag)
    print(len(factors(B[1])[1]))

