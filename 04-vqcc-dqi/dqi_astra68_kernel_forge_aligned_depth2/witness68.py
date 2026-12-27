"""Recover a genuinely nonlinear six-gate witness from a section catalog.
This is a neutral-cost HMR control. No search for any reciprocal is performed.
"""
import safety,json
from lift7 import *
def decompose(B,F):
    P={}
    def solve(x,y):
        while x:
            k=x.bit_length()-1
            if k not in P:P[k]=(x,y);return None
            a,b=P[k];x^=a;y^=b
        return y
    for i,x in enumerate(B):assert solve(x,1<<i) is None
    return [solve(x,0)for x in F]
def control():
    B0=coords(6)
    polys=basis(B0+[a&b for a,b in combinations(B0,2)])
    pairs,F,S=C[2]
    # Source representation of x is GF4 bits (1,6). Coordinate y over
    # GF16 is (1,2,4,8). Output is the GF16 product, four bits.
    for u,v,_ in S:
        if not red(polys,u) and not red(polys,v):continue
        L=basis(B0+F+[u,v]);B=B0.copy();Z=basis(B);gates=[]
        while len(B)<12:
            V=span(B);done=False
            for i,j in ((i,j)for i in range(1,len(V))for j in range(i+1,len(V))if i^j>j):
                y=V[i]&V[j]
                if not red(L,y) and add(Z,y):
                    gates.append([i,j]);B.append(y);done=True;break
            assert done
        out=decompose(B,F)
        parents={i for i in range(6)if any(((a|b)>>(6+i))&1 for a,b in gates)}
        degrees=[1]*6
        depth=[0]*6
        for g,(a,b) in enumerate(gates):
            depth.append(1+max(depth[i] for i in range(len(depth))if (a|b)>>i&1))
        assert parents and max(depth)>=2 and any(red(polys,y)for y in B)
        rec=dict(base=6,gates=gates,outputs=out,parents=sorted(parents),depth=max(depth),nonquadratic=[i for i in range(6)if red(polys,B[6+i])])
        print(rec);Path('witness.json').write_text(json.dumps(rec,indent=2)+'\n');return
    raise AssertionError('missing nonlinear control')
if __name__=='__main__':control()
