from digit_search import *
s=patterns()
for name,ns,y,b,z,k in work():
 x=[s[n] for n in ns]; t=anf(x,y,7)
 print(name,len(t),max(map(len,t)))
 for sel in range(1,1<<len(x)):
  sh=sum(i for j,i in enumerate(x) if sel>>j&1)&1
  if all(anf([r[sh==u] for r in x],y[sh==u],2) is not None for u in [0,1]):
   print("can split",sel)
   break
for name,ns,y in [('yy','v6 v5 v4 v3 y5',s['y4']),('yy2','v6 v5 v4 v3 v2 y6',s['y5']^s['y4']),('v3','v2 y3 y4 y5 y6 y7 y8',s['v3']),('v6','v5 v4 v3 v2 v1 y7',s['y6']^s['v6'])]:
 X=[s[o] for o in ns.split()]
 print(name,anf(X,y,6))
from hsearch import spec
for n in [8,9]:
 P=np.arange(-262144,262144)
 T=P>>(n-1)
 u=2*P+spec(n,13,4,-4,0)[T+(1<<(19-n))]
 keep=(u<524288)&(u>=-524288)
 U=u[keep];T=T[keep];B=U>>n
 C=B-T
 for nbit in [1,2,3]:
  for high in range(2,7):
   for low in range(4):
    xx=[(C>>i)&1 for i in range(nbit)]+[(U>>(n-1-i))&1 for i in range(low)]+[((B^(B>>15))>>(18-n-i))&1 for i in range(high)]
    y=(C>>nbit)&1
    z=compact(xx,y)
    if z is None:continue
    print(n,nbit,high,low,z[2].bit_count(), next((j for j in range(1,7) if anf(xx,y,j)!=None),None),flush=True)
    break
   else:continue
   break

