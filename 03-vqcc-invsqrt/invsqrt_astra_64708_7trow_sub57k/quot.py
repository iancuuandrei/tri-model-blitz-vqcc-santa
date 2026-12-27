# SPDX-License-Identifier: Apache-2.0
"""Partial truth sets lifted to products of affine terms on selector cosets."""
from synthesis import *
from hsearch import spec
from functools import reduce
from operator import xor
def carries():
 P=np.arange(-262144,262144)
 T=P>>7
 u=2*P+spec(8,13,4,-4,0)[T+2048]
 keep=(u<524288)&(u>=-524288)
 U=u[keep];T=T[keep];B=U>>8
 C=B-T
 return {name:chart([(C>>i)&1 for i in range(low)]+[(U>>7)&1]*(low==1)+[((A^(A>>15))>>(10-i))&1 for i in range(5 if low==1 else 3)],y) for name,low,A,y in [
 ('c1',1,B,(C>>1)&1),('lift2',2,T,(C>>2)&1),('lift3',2,T,(C>>3)&1),('lift2b',2,B,(C>>2)&1),('lift3b',2,B,(C>>3)&1)]}
