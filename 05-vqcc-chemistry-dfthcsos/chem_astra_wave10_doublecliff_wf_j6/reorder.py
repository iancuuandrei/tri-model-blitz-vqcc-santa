# SPDX-License-Identifier: Apache-2.0
"""Search for concentrated high-factor spans in a moving quotient, using #28 order38."""
from linear import *
def concentrate(W,terms,seed,trials=24000):
    lib=CDLL(str(Path('cuts.dll').resolve()))
    lib.order38.argtypes=[c_int,POINTER(c_uint64),c_int,c_int,c_int,POINTER(c_int),POINTER(c_int)]
    H=[h for _,_,x,y,_ in terms for h in (x,y)]
    S=span(W);r=0;rows=[]
    for h in H:
        v=solve(S,h)
        if v is None:
            v=1<<(len(W)+r);add(S,h,v);r+=1
        rows.append(v>>len(W))
    fixed=0;B={}
    while len(B)<r-64:
        for x in rows[fixed:fixed+2]:add(B,x,1<<len(B))
        fixed+=2
    dim=len(B);buf=[]
    for x in rows[fixed:]:
        v=solve(B,x)
        if v is None:
            v=1<<len(B);add(B,x,v)
        buf.append(v>>dim)
    assert max(buf).bit_length()<=64 and len(buf)<=256
    dual=(c_uint64*len(buf))(*buf)
    out=(c_int*(len(buf)//2))();hist=(c_int*65)()
    price=lib.order38(len(buf)//2,dual,min((r-dim)//2,len(buf)//2),trials,seed,out,hist)
    return terms[:fixed//2]+[terms[i+fixed//2] for i in out]
