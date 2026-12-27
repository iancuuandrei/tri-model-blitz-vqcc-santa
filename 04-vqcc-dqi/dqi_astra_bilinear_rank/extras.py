"""Asymmetric genus-two evaluation and independent-input dot-product seeds."""
from pathlib import Path
import random
from itertools import combinations
from functools import lru_cache
import fields as f
from fields import apply, mul, power, xs, coords, eval_cols, sub, read, layout


def rhs(x, b):
    return power(x,5) ^ power(x,3) ^ (x if b==2 else 0)


@lru_cache(None)
def solve_as(k):
    V=[1<<i for i in range(1,k)]
    inv=coords([mul(e,e)^e for e in V])
    def solve(x):
        try:
            return apply(V,inv(x))
        except KeyError:
            return None
    return solve


def points(b,d):
    for x in sub(b*d):
        for y in sub(b*d):
            if mul(y,y)^y == rhs(x,b):
                yield (x,y)


def space(p,m,h,b):
    # L(m O + h P), P=(0,0), O=infinity, h=0 or 2.
    # ord_O(x)=-2, ord_O(y)=-5.  At P use x as uniformizer.
    pole=[i for i in range(m+1) if i not in (1,3)]
    assert m>=5 and h in (0,2)
    if p is None:
        return [int(i==m) for i in pole]+[0]*h
    x,y=p
    row=[mul(power(x,(i-5)//2),y) if i&1 else power(x,i//2) for i in pole]
    if h==0:
        return row
    if x==0 and y==0:
        return [0]*len(row)+[0,1]
    c=int(b==2)
    if x==0:  # (0,1); y = 1 + c x + c^2 x^2 + O(x^3)
        return row+[c,c]
    inv=power(x,(1<<24)-2)
    v=mul(y^1,inv)
    return row+[v,mul(v^c,inv)]


def ag(b,n,Q,places):
    F,B,V,C,conv,M=layout(b,n)
    # D=(n+1)O; E=(n-1)O+2P; D+E=2nO+2P.
    def rows(p):
        return space(p,n+1,0,b),space(p,n-1,2,b),space(p,2*n,2,b)
    u,v,z=rows(Q)
    left=coords(eval_cols(u,B))
    right=coords(eval_cols(v,B))
    out=eval_cols(z,B)
    assert len(u)==len(v)==n and len(z)==2*n+1
    raw=[0]*len(out)
    pieces=[]
    off=0
    for p,d in places:
        E=f.field_basis(b,d)
        dec=coords(E)
        a,e,c=rows(p)
        for j,h in enumerate(eval_cols(c,B)):
            raw[j]|=dec(h)<<off
        def values(row,transform):
            cols=eval_cols(row,B)
            return [dec(apply(cols,transform(x))) for x in V]
        ls,rs=values(a,left),values(e,right)
        for local,w in f.local_factors(b,E):
            def form(vals):
                def local_dot(t):
                    return F.index(xs(mul(local[j],F[(t>>(b*j))%len(F)]) for j in range(d)))
                return sum(local_dot(t)<<(i*b) for i,t in enumerate(vals))
            pieces.append((form(ls),form(rs),dec(w)<<off))
        off+=b*d
    assert off==len(out)
    inv=coords(raw)
    terms=[(a,b0,conv(apply(out,inv(w)))) for a,b0,w in pieces]
    f.verify(b,n,terms)
    return terms


def genus_pool():
    rng=random.Random(63171)
    for name,b,n in [('a1',2,6),('a3',3,8),('a4',2,12)]:
        rational=[(p,1) for p in [None]+list(points(b,1))]
        quadratic=[(p,2) for p in points(b,2) if p<tuple(power(v,1<<b) for v in p)]
        assert len(rational)==(1<<b)*2+1
        assert len(quadratic)==(8 if b==2 else 24)
        extra=(2*n+1-len(rational))//2
        k=n*b
        count=0
        for attempt in range(500):
            x=rng.randrange(1<<k)
            y=solve_as(k)(rhs(x,b))
            if y is None:
                continue
            places=rational+rng.sample(quadratic,extra)
            try:
                terms=ag(b,n,(x,y),places)
            except ValueError as ex:
                if str(ex)!='dependent columns':
                    raise
                continue
            assert len(terms)=={6:15,8:17,12:33}[n]
            assert any(a!=d for a,d,_ in terms)
            yield name,b,n,count,terms
            count+=1
            if count>=8:
                break
        assert count==8


def write_terms(path,b,n,rows):
    Path(path).write_text(f"{b} {n} {len(rows)}\n"+''.join(f"{u:x} {v:x} {w:x}\n" for u,v,w in rows))


def dot_lift(b,n,terms):
    # Inputs are (a,c), (b,d). The two output blocks are identified.
    F,B,V,C,conv,M=layout(b,n)
    k=b*n
    def linear_form(u):
        def dot(t):
            return xs(M[(u>>(b*i))%len(F)][(t>>(b*i))%len(F)] for i in range(2*n))
        a=[dot(conv(1<<(i%k))<<(i//k*k)) for i in range(2*k)]
        return [sum(((v>>j)&1)<<i for i,v in enumerate(a)) for j in range(b)]
    for u,v,w in terms:
        assert 0<u<1<<(2*k) and 0<v<1<<(2*k) and 0<w<1<<k
        A,D,W=linear_form(u),linear_form(v),apply(C,w)
        for i in range(b):
            yield A[i],D[i],mul(W,mul(B[i],xs(B)))
            for j in range(i):
                yield A[i]^A[j],D[i]^D[j],mul(W,mul(B[i],B[j]))


def verify_dot(rows,k=12):
    for i in range(k*2):
        for j in range(k*2):
            got=xs(w for a,d,w in rows if (a>>i)&1 and (d>>j)&1)
            want=mul(1<<(i%k),1<<(j%k)) if i//k==j//k else 0
            if got!=want:
                raise ValueError(('invalid dot tensor',i,j,got,want))


def dots():
    for key in ('crt00','ec00','crt07','ec03'):
        b,n,t=read('seeds/a1_'+key+'.txt')
        dt=t+[(x<<12,y<<12,z) for x,y,z in t]
        g=list(dot_lift(b,n,dt))
        verify_dot(g)
        write_terms('seeds/dot4_'+key+'.txt',b,2*n,dt)
        write_terms('seeds/dot2_'+key+'.txt',1,24,g)
    # R=7 multiplication of GF(8^4) twice, sharing the output space.
    for i,pl in enumerate(combinations([None]+sub(3),7)):
        t=f.interpolation(3,4,f.poly,2,[(p,1) for p in pl])
        dt=t+[(x<<12,y<<12,z) for x,y,z in t]
        verify_dot(list(dot_lift(3,4,dt)))
        write_terms(f'seeds/dot8_toom{i:02d}.txt',3,8,dt)
        if i==3:
            break
    # Short leaf: a GF(8) dot product with two pairs. Eleven binary products
    # would imply 77 at k=12 via seven evaluation points.
    for b in (2,3):
        F=sub(b);B=[F[1<<i] for i in range(b)]
        t=[]
        for i in range(b):
            t.append((1<<i,1<<i,F.index(mul(B[i],xs(B)))))
            for j in range(i):
                u=(1<<i)^(1<<j)
                t.append((u,u,F.index(mul(B[i],B[j]))))
        dt=t+[(x<<b,y<<b,z) for x,y,z in t]
        write_terms(f'seeds/leaf{1<<b}.txt',1,2*b,dt)


if __name__=='__main__':
    dots()
    for name,b,n,i,t in genus_pool():
        f.save(f'{name}_g2_{i:02d}',b,n,t)
        if i==0:
            print(name,'genus 2',len(t),'terms, unequal inputs',sum(a!=e for a,e,_ in t),flush=True)
