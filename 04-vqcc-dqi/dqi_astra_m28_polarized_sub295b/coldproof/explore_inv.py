# SPDX-License-Identifier: Apache-2.0
from itertools import combinations
def mul(x,y):
 r=0
 while y:
  if y&1:r^=x
  y>>=1; x<<=1
  if x&8:x^=11
 return r
def inv(x):return mul(mul(x,x),mul(mul(x,x),mul(x,x)))
def pack(f):return [sum(((f(i&7,i>>3)>>k)&1)<<i for i in range(64)) for k in range(3)]
A,B=pack(lambda a,b:a),pack(lambda a,b:b)
def norm(a,b):return mul(a,a)^mul(a,b)^mul(b,b)
G=pack(lambda a,b:inv(norm(a,b)))
U=pack(lambda a,b:mul(a,inv(norm(a,b))))
V=pack(lambda a,b:mul(b,inv(norm(a,b))))
def basis(xs):
 r={}
 for x in xs:
  while x:
   i=x.bit_length()-1
   if i in r:x^=r[i]
   else:r[i]=x;break
 return r
if __name__=='__main__':
 term=[x&y for x in A+B for y in G]
 for src in [A+B+G,A+B+G+[a&b for a in A for b in B],A+B+G+[x&y for x,y in combinations(A+B+G,2) if (x in G)==(y in G)]]:
  print('rank',len(basis(src)),len(basis(src+term)),len(basis(src+U+V)),len(basis(src+U)))

