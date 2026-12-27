from stats import *
from math import gcd,isqrt
def smooth(n,k=40):
 for x in range(2,k+1):
  while n>1 and n%x==0:n//=x
 return n
def analyze(t):
 A=t
 for n in t:
  rels=[(n//m,n%m,m) for m in A if 2*m<=n and n//m<1000000]
  r1=[(u if v<m//2 else u+1, v if v<m//2 else v-m, m) for u,v,m in rels if min(v,m-v)<2000]
  r2=sorted([(gcd(n,m),round(n/gcd(n,m),3),round(m/gcd(n,m),3),m) for m in A if m!=n and gcd(n,m)>100],reverse=True)[:2]
  print(f"{n:20} {smooth(n):20}",r1[:3],r2)
for i,s,t,l,f,d in list(puzzles(True))[:5]+[list(puzzles(True))[14]]:
 print(i,s,l,f,d);analyze(t)
print(collections.Counter((max(s)>34,len(t)>=28, min(t)>=10**11, max(t)>=10**17) for i,s,t,l,f,d in puzzles()))
