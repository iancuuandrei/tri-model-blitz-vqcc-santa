# SPDX-License-Identifier: Apache-2.0
"""Derive fresh products from numerical subspaces and the guarded table."""
from spaces import *
class Three:
    def __init__(self,k,data):
        self.k=k
        self.V=decode(data['cache']);self.S=decode(data['augmented'])
        self.seed=int(data['anchor'],16)
        self.pts=markers(self.V)
        self.off=[x for x in range(1,16) if x not in self.pts]
        self.mask=ALL^sum(delta(p) for p in self.pts)
        self.D=self.mask&((1<<1216)-1)
        self.VL=span([x&self.D for x in self.V])
        self.full=span(self.S)
        self.rest=span([x&self.mask for x in self.S])
        self.Re=span([x&self.mask for x in self.V])
        self.K=restrict(self.V,lambda x:x&self.mask)
        self.High=restrict(self.V,lambda x:((x&65535)^(-(x&1)))&self.mask&65535)
        self.zero={p:restrict(self.V,lambda x:x&~delta(p)) for p in self.pts}
        self.X={p:allsum([on(x,p) for x in self.zero[p]]) for p in self.pts}
        self.other={p:restrict(self.S,lambda x:x&~delta(p)) for p in self.pts}
        self.free={p:span([on(x,p) for x in self.other[p]]) for p in self.pts}
        assert len(self.K)==11 and sum(len(x) for x in self.other.values())==len(self.S)-len(self.rest)
    def high(self,h):
        return mul(solve(self.VL,lift(h)&self.D),self.V)
    def low(self,m):
        return sum(delta(self.off[j]) for j in bits(m))
    def rank2(self,x):
        (h,g),(m,n)=decompose(x)
        a=self.high(g)^self.low(m);b=self.high(h)^self.low(n)
        code=solve(self.rest,(a&b)&self.mask)
        if code is None:return
        t=mul(code,self.S)
        for p in self.pts:
            y,z,f=[on(x,p) for x in (a,b,t)]
            for u in self.X[p]:
                for v in self.X[p]:
                    if solve(self.free[p],((y^u)&(z^v))^f)!=None:break
                else:continue
                break
            else:return
            a^=point_vec(u,p);b^=point_vec(v,p)
        assert solve(self.full,a&b)!=None
        return a,b
    def singular(self,hm,lm,exception=False):
        # A rank-one mixed table fixes the high projection of one control.
        # All lifts live in a small kernel. Enumerate these and solve the
        # other control *linearly* in the quotient by the augmented space.
        a=self.high(hm);b=self.low(lm)
        if exception:assert bank(a)==hm
        Y=[a]+self.K;X=[b]+self.High
        h=[[reduce0(self.full,x&y) for x in X] for y in Y]
        state=h[0].copy()
        for i in range(1<<len(self.K)):
            if i:
                row=h[(i&-i).bit_length()]
                state=[x^y for x,y in zip(state,row)]
            u=a^mul(i^(i>>1),self.K)
            if exception:
                B=kernel(state[1:])
                for m in B:
                    v=mul(m,self.High)
                    if solve(self.Re,(v&u)&self.mask)==None:break
                else:continue
            else:
                z=solve(span(state[1:]),state[0])
                if z==None:continue
                v=b^mul(z,self.High)
            assert solve(self.full,u&v)!=None
            return u,v
    def solve(self):
        anc=stagea(self.V,self.pts)
        M,r=projected_terms(self.S,self.off,self.k)
        # Work in the quotient by the reconstructed cache and point terms.
        picked={};products=[]
        for x in M:
            if solve(picked,x)!=None:continue
            if mrank(x)==2:pair=self.rank2(x)
            else:
                (h,),ys=decompose(x)
                pair=self.singular(h,ys[0])
            if not pair:continue
            add(picked,x,0); products.append(pair)
        print('extracted',self.k,len(picked),r,flush=True)
        assert len(picked)==r
        p=self.singular(self.seed,0,True)
        assert p is not None
        products.append(p)
        S=span(self.V+[x&y for x,y in products])
        assert len(S)==len(self.V)+r+1
        # Solve the remaining point functions against the actual 35 outputs.
        # Each independent residual on a point is one AND, regardless of fanout.
        target=targets(np.load('inherited/guarded.npz')['angle_words'],self.k)
        points=[]
        for p in self.pts:
            for j in range(p,A,16):points.append((p,j))
        R=span(self.V+[x&y for x,y in products]+[1<<j for p,j in points])
        deficits={p:{} for p in self.pts}
        for t in target:
            v=solve(R,t);assert v is not None
            f=sum(1<<points[j][1] for j in bits(v>>len(S)))
            for p in self.pts:
                a=on(f,p)
                if add(deficits[p],a,0)==None:
                    products.append((delta(p),mul(solve(span([on(v,p) for v in self.V]),a),self.V)))
        F=span(self.V+[x&y for x,y in products])
        assert all(solve(F,t)!=None for t in target)
        print('total',self.k,len(products),[len(x) for x in deficits.values()],flush=True)
        anc.update(planes=[[hex(u),hex(v)] for u,v in products])
        return anc

def recover(k,root):
    data=json.load(open('spaces.json'))
    t=Three(k,data[str(k)])
    ans=t.solve()
    d=generate(k,ans)
    print('finished',k,len(d['pairs']),flush=True)
    (Path(root)/f'data{k}.json').write_text(json.dumps(d)+'\n')
if __name__=='__main__':
    root=Path(sys.argv[1]);root.mkdir(exist_ok=True)
    for k in map(int,sys.argv[2:]):recover(k,root)
