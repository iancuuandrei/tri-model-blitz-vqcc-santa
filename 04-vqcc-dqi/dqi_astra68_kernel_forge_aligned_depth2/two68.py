"""Two internal ANDs collapse to depth one for quadratic vector functions.
Check all formal second-gate planes on the first AND and four input variables.
"""
import safety
from itertools import combinations
from pathlib import Path
from collections import Counter
import json
from aligned68 import rank
from lift7 import span,coords,planes,mul
import wires
def anf(y):
    for i in [1,2,4,8]:
        mask=sum(1<<j for j in range(16)if not j&i)
        y^=(y&mask)<<i
    return y
def ok(Y,Z):
    q=sum(1<<i for i in range(16)if i.bit_count()==2)
    B=[anf(Y)&q,anf(Z)&q]
    return (B[0]|B[1]).bit_count()==rank(B)
def check():
    full=(1<<16)-1
    # Coordinate x0,x1 span the first plane. Other variables are x2,x3,
    # after normalizing independent linear forms on the complementary space.
    X=coords(4)
    V=span(X+[X[0]&X[1]])
    pending=set(planes(5));assert len(pending)==155
    examples={}
    n=0
    for a,b in [(1,2),(2,1),(3,1),(1,3),(3,2),(2,3)]:
        for i,j in [(4,8),(4,12),(8,4),(8,12),(12,4),(12,8)]:
            for c in range(4):
                for d in range(4):
                    for e in range(4):
                        S=[V[a]^(-int(e&1!=0)&full),V[b]^(-int(e&2!=0)&full),V[i^c],V[j^d]]
                        assert rank(S+[full])==5
                        G=S[0]&S[1]
                        P=span(S+[G]);n+=1
                        for u,v in list(pending):
                            if ok(G,P[u]&P[v]):
                                examples[str([u,v])]=S
                                pending.remove((u,v))
                        if not pending:break
                    if not pending:break
                if not pending:break
            if not pending:break
        if not pending:break
    assert not pending
    # Check every individual leaf plane in every chosen frame.
    checks=0
    q=sum(1<<i for i in range(16)if i.bit_count()==2)
    for k,S in examples.items():
        u,v=json.loads(k);G=S[0]&S[1];P=span(S+[G]);H=P[u]&P[v]
        avail=span([anf(G)&q,anf(H)&q]);B=span(S+[G,H])
        lin=sum(1<<i for i in range(16)if i.bit_count()<=1)
        for a,b in planes(6):
            # Monomial in ANF is a truth monomial at its support. Apply the
            # involutive Mobius transform again to evaluate the affine part.
            L,R=anf(anf(B[a])&lin),anf(anf(B[b])&lin)
            assert anf((B[a]&B[b])^(L&R))&q in avail
            checks+=1
    # GF64 scalar polar ranks, GF16 upper bound (binary Karatsuba).
    K=wires.GF2Field(6)
    ranks=Counter()
    for m in range(1,64):
        A=[sum((((m&K.mul(1<<i,1<<j)).bit_count())&1)<<j for j in range(6)) for i in range(6)]
        ranks[rank(A)]+=1
    assert ranks=={6:63}
    residual=[dict(minimum=w,punctured_length=14-w,dimension_at_least=5,distance_at_least=(w+1)//2,ball=32*(1+14-w),size=1<<(14-w)) for w in range(6,15)]
    assert all(r['ball']>r['size'] for r in residual)
    cols=[1,6,2,mul(6,2)];co=span(cols);assert len(set(co))==16
    def small(x,y):
        return (3*(x&y&1))^(1*((x&y)>>1))^(2*((x.bit_count()&y.bit_count())&1))
    for x in range(16):
        for y in range(16):
            u,v=co.index(x),co.index(y)
            p=small(u&3,v&3);h=small(u>>2,v>>2);r=small((u^(u>>2))&3,(v^(v>>2))&3)
            assert mul(3,co[p])^mul(6,co[h])^mul(2,co[r])==mul(x,y)
    # Verify a 15-gate upper bound using the five GF4 places of kernel68.
    # Restrict the outer lift to one matrix entry, retaining the underlying
    # five evaluations, before invoking the three binary GF4 products.
    beta=next(a for a in range(2,64)if K.mul(a,a)^a==1)
    columns=[K.mul(K.pow(2,j),p) for j in range(3)for p in (1,beta)]
    rev=span(columns);assert len(set(rev))==64
    def at(x,p):
        if p==4:return x>>4
        return (x&3)^small(x>>2&3,p)^small(x>>4,small(p,p))
    def eval_product(x,y):
        return sum(small(at(x,p),at(y,p))<<(2*p) for p in range(5))
    # Solve the linear output transformation on the ten independent rows.
    lut={}
    for i,x in enumerate(rev):
        for j,y in enumerate(rev):
            word=eval_product(i,j);val=K.mul(x,y)
            while word:
                q=word.bit_length()-1
                if q not in lut:lut[q]=word,val;break
                u,v=lut[q];word^=u;val^=v
            else:assert not val
    assert len(lut)==10
    result=dict(normalized_planes=len(examples),leaf_checks=checks,frames_tried=n,mul64_slice_ranks=ranks,
        residual_Hamming=residual,mul16_upper_bound=9,mul16_pairs=256,mul64_upper_bound=15,mul64_pairs=4096)
    print(result)
    Path('two.json').write_text(json.dumps(result,indent=2)+'\n')
    Path('frames.json').write_text(json.dumps(examples,indent=2)+'\n')
if __name__=='__main__':check()
