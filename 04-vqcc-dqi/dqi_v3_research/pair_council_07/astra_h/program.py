# SPDX-License-Identifier: Apache-2.0
"""A reversible join for the fixed 35-slot error-correction instance.
No root, rank, cut, or nonzero position is an input to this program.
"""
from gates import *

class Circuit(Machine):
    def lookup(self,ops):
        """One comparison per internal prefix, reused for its two children.
        Controls are exactly the binary value of k. Empty subtrees are public.
        """
        def tree(values,pos,p):
            if not values:return
            if pos<0:
                assert len(values)==1
                a,b,swap=ops[values[0]]
                assert a!=b
                if swap:self.cswap(self.W[a],self.W[b],p)
                else:self.cxmask(self.W[a],self.W[b],p)
                return
            bit=self.k[pos]
            left=[v for v in values if not (v>>pos)&1]
            right=[v for v in values if (v>>pos)&1]
            if p is None:
                # The highest control can be used in either polarity.
                self.v[bit]^=self.one
                tree(left,pos-1,bit)
                self.v[bit]^=self.one
                tree(right,pos-1,bit)
                return
            z=self.alloc(1)[0]
            self.ccx(p,bit,z)
            tree(right,pos-1,z)
            self.v[z]^=self.v[p]
            tree(left,pos-1,z)
            rec=self.measure((z,))
            self.settle(rec,(self.v[p] & (self.one^self.v[bit]),))
        tree(list(ops),5,None)
    def route(self,t,back=False):
        """The fixed point k=(t+1)/2 needs no exception to reflection."""
        def first():
            ops={j:(t,2*j,False) for j in range(max(0,t+1-35),(t+1)//2)}
            ops.update({j:(t,2*(t-j)+1,True) for j in range((t+1)//2+1,min(t,35)+1)})
            self.lookup(ops)
        def last():
            self.lookup({j:(2*(t+1-j),t,False) for j in range((t+2)//2+1,min(t+1,35)+1)})
        (last if back else first)()
        if t<69:
            z=self.alloc(1)[0]
            self.nz(self.W[t],z)
            self.reflect(t,z)
            self.nz(self.W[t],z)
            self.drop((z,))
        (first if back else last)()
    def pivot_swap(self,t):
        """Constant coefficient p is part of the projective representative."""
        if t==69:return
        z,u=self.alloc(2)
        def flag():
            self.le(t//2,u)
            self.v[z]^=self.v[u]
            self.mc((u,)+self.W[t],z,self.W[t])
            self.le(t//2,u)
        flag()
        self.cswap(self.p,self.W[t],z)
        for j in range(1,(69-t)//2+1):
            self.cswap(self.W[t+j],self.W[70-j],z)
        flag()
        self.drop((z,u))
    def shear(self,t):
        """One moving intersection flag for matched nonconstant coefficients."""
        a=self.W[t]
        z=self.alloc(1)[0]
        prev=None
        def interval(low,high):
            self.le(low-1,z)
            self.le(high,z)
        for j in range(1,(69-t)//2+1):
            x,y=self.W[t+j],self.W[70-j]
            assert t+j<70-j
            low,high=t+j-34,35-j
            if low<=0 and high>=min(t,35):
                self.quad(a+y,x,M12)
            else:
                if prev is None:interval(low,high)
                else:
                    assert prev==(low-1,high+1)
                    for bound in prev:
                        if 0<=bound<=min(t,35):self.eq(bound,z)
                prev=(low,high)
                r=self.alloc(12)
                self.cxmask(a,r,z)
                self.quad(r+y,x,M12)
                self.settle(self.measure(r),tuple(u & self.v[z] for u in self.get(a)))
        if prev is not None:interval(*prev)
        self.drop((z,))
    def mirror(self,back=False):
        if not back:self.start_scalar()
        for t in (reversed(range(70)) if back else range(70)):
            if back:
                self.mark('mirror.route')
                self.route(t,True)
                self.mark('mirror.shear')
                self.shear(t)
                self.mark('mirror.scalar')
                self.scale([(self.W[t],1)],False)
                self.mark('mirror.switch')
                self.pivot_swap(t)
            else:
                self.mark('mirror.switch')
                self.pivot_swap(t)
                self.mark('mirror.scalar')
                self.scale([(self.W[t],1)],True)
                self.mark('mirror.shear')
                self.shear(t)
                self.mark('mirror.route')
                self.route(t)
        if back:self.stop_scalar()
    def bridge(self,back=False):
        """Only 35 even marker tests. Share each normalization between 3 words."""
        if not back:self.start_scalar()
        self.mark('bridge')
        ops=[]
        for i in range(36):
            items=[]
            if i:items.extend([(self.W[2*i-2],1),(self.W[2*i-1],2)])
            if i<35:items.append((self.W[2*i],1))
            ops.append(items)
            if i<35:ops.append(i)
        for op in (reversed(ops) if back else ops):
            if isinstance(op,list):
                self.scale(op,not back)
            else:
                w=self.W[2*op]
                z=self.alloc(1)[0]
                self.nz(w,z)
                self.cswap(self.p,w,z)
                self.nz(w,z)
                self.drop((z,))
        if back:self.stop_scalar()
    def form(self,words,pairs):
        y=ZERO
        for i,a in pairs:y=plus(y,cf(self.get(words[i]),a))
        return y
    def part(self,x,n,d,lam):
        """In-place cross product. n is the current subinterval length, not x's.
        x holds (destination indexing, common first window C for Frobenius).
        """
        if n<=d:return
        first,base=x
        _,m,_=plan(n,d)
        self.part((first[m:],base),n-m,d,lam)
        for js,pairs in terms_cross(n,d):
            r=self.alloc(12)
            a=cf(self.form(base,js),1,d)
            b=cf(self.get(lam),1,d)
            self.add(r,mul12(a,b))
            self.count('CCX',42)
            for src,dst in pairs:
                assert all(i<m for i,c in src+js) and all(m<=i<n for i,c in dst)
                assert set(first[i] for i,c in dst).isdisjoint(base[i] for i,c in js)
                z=mul12(self.get(r),self.form(first,src))
                self.count('CCX',42)
                for i,c in dst:self.add(first[i],cf(z,c))
            rec=self.measure(r)
            a=cf(self.form(base,js),1,d)
            b=cf(self.get(lam),1,d)
            self.settle(rec,mul12(a,b))
        self.part((first[:m],base),m,d,lam)
    def top(self,block,d,lam,odd):
        """Exception at the cyclic end. On an odd pivot the last word stays zero."""
        i=len(block)-1
        if i<=d:return
        r=self.alloc(12)
        def pair_sum():
            ans=ZERO
            for j in range(1,i//d+1):
                l=i-d*j
                assert 1<=l<i and 1<=j<i
                a=cf(self.get(block[j]),1,d)
                b=self.get(block[l])
                ans=plus(ans,mul12(a,b))
            return ans
        self.add(r,pair_sum())
        # For j=l both controls live on one word. Independent forms can use CCX.
        # If equal, CX suffices. For this tensor all are distinct.
        assert all(twist(q,d)!=q for q,w in terms)
        self.count('CCX',42*(i//d))
        # Last update only for even pivots. A single measured temporary AND.
        y=[0]*12
        u=cf(self.get(lam),1,d)
        v=self.get(r)
        for a,b,w in prep(M12):
            xx=xsum(u,a)
            yy=xsum(ZERO+v,b)
            z=self.alloc(1)
            self.v[z[0]]^=(self.one^self.v[odd]) & xx
            for j in w:y[j]^=self.v[z[0]] & yy
            rec=self.measure(z)
            self.settle(rec,((self.one^self.v[odd])&xsum(cf(self.get(lam),1,d),a),))
        self.count('CCX',2*42)
        self.add(block[i],y)
        self.settle(self.measure(r),pair_sum())
    def reciprocal(self,t):
        seq=self.W[t:]
        en,odd=self.alloc(2)
        self.mark('series.shift')
        self.le(t//2,en)
        self.mc((en,)+seq[0],odd,seq[0])
        for a,b in zip(seq,seq[1:]):self.cswap(a,b,odd)
        self.mark('series.scalar')
        lam=self.alloc(12)
        self.gated_inverse(seq[0],en,lam)
        for d in (2,4,16):
            if len(seq)<=d:continue
            self.mark('series.top')
            self.top(seq,d,lam,odd)
            self.mark('series.rank')
            self.part((seq[:-1],seq),len(seq)-1,d,lam)
        self.mark('series.scalar')
        self.gated_inverse(seq[0],en,lam)
        self.drop(lam)
        self.mark('series.shift')
        for a,b in reversed(list(zip(seq,seq[1:]))):self.cswap(a,b,odd)
        self.mc((en,)+seq[0],odd,seq[0])
        self.le(t//2,en)
        self.drop((en,odd))
    def series(self,back=False):
        for t in (reversed(range(0,70,2)) if back else range(0,70,2)):
            if not back and t!=68:self.reciprocal(t)
            self.mark('series.route')
            for i in ((t+1,t) if back else (t,t+1)):self.route(i,back)
            if back and t!=68:self.reciprocal(t)
    def meet(self):
        return self.v[:840]+list(self.get(self.k)+self.get(self.p))
    def low(self,reverse=False):
        """Optional R5 adapter, N (descending) <-> S0..S34, leaves D in place."""
        self.mark('low')
        D=self.W[35:][::-1]
        def rec(words):
            n=len(words)
            if n==1:return
            m=n//2
            left,right=words[:m],words[m:]
            rec(right if reverse else left)
            for a,L in enumerate(lagrange(n-1)):
                A=self.form(left,[(j,power(a,m-1-j)) for j in range(m) if a or j==m-1])
                B=self.form(D,[(i,v) for i,v in enumerate(L) if v])
                y=mul12(A,B)
                self.count('CCX',42)
                for j,q in enumerate(right):
                    if j==0 or a:self.add(q,cf(y,power(a,j)))
            rec(left if reverse else right)
        rec(self.W[:35])

@memo(None)
def twist(q,d):
    return sum(((q&v).bit_count()%2)<<j for j,v in enumerate(const(1,d)))




