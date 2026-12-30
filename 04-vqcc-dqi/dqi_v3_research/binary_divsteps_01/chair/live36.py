# SPDX-License-Identifier: Apache-2.0
"""Exact live-span sweep over all topological orders of an XOR-AND DAG."""
from short36 import *
def pivots(rows):
    d={}
    for x in rows:
        while x:
            t=x.bit_length()-1
            if t not in d:d[t]=x;break
            x^=d[t]
    return tuple(d.values())
def graph(pairs,out):
    need=[];blocked=[0]*len(pairs)
    for i,(l,r) in enumerate(pairs):
        q=(l|r)>>6;need.append(q)
        while q:
            a=q&-q;blocked[a.bit_length()-1]|=1<<i;q^=a
    @cache
    def state(I):
        M=(I<<6)|63
        rows=[x&M for x in out]+[x&M for i,pair in enumerate(pairs) if not (I>>i&1) for x in pair]
        return pivots(rows)
    @cache
    def cost(I):
        if not I:return (6,(),())
        e=[]
        v=state(I)
        for i,pair in enumerate(pairs):
            if not (I>>i&1) or blocked[i]&I:continue
            u=I^(1<<i);x=state(u)
            # If g is forced in the span of the post-state and both
            # controls, a new target is needed. Else overwrite is possible.
            r=len(pivots(list(v)+list(pair)))
            extra=r-len(x)
            assert extra in (0,1)
            p,seq,h=cost(u)
            e.append((max(p,len(x)+extra),seq+(i,),h+((len(x),len(v),extra),)))
        return min(e)
    P=(1<<len(pairs))-1
    sol=cost(P)
    return sol,state,cost.cache_info().currsize
def main():
    data=[]
    for row in read(ROOT/'receipts/shortened.json')['VERIFIED']['candidates']:
        s,_,n=graph(row['gates'],row['output'])
        print('VERIFIED',row['ix'],s,n)
        data.append(dict(ix=row['ix'],peak=s[0],order=s[1],steps=s[2],cuts=n))
    ds=Counter();chosen={};pool=witnesses()
    for i,w in enumerate(pool[:60] if '--fast' in sys.argv else pool):
        a,b,v,ord0=shortened(w)
        s,_,_=graph(a,b)
        k=str((len(a),s[0]));ds[k]+=1
        chosen.setdefault(k,i)
    print('VERIFIED',ds,chosen)
    save('live',dict(short=data,census=ds,first=chosen),scope='Fixed expressions. Exact algebraic live-span limit in the project-and-retire model. Phase retirement may require longer storage.')
if __name__=='__main__':main()
