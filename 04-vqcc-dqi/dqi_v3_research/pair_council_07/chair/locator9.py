# SPDX-License-Identifier: Apache-2.0
"""In-place XOR by the complete projected monic locator without a separate 420-bit array."""
from unit import *
@lru_cache(None)
def grid():
    centers=[int(ELEM[8*j]) for j in range(35)]
    points=[weight(x)^C0 for x in centers]
    assert len(set(points))==35
    rows=[]
    for y in points:
        l=[1];a=1
        for z in points:
            if z==y:continue
            l=[u^mul(v,z) for u,v in zip([0]+l,l+[0])]
            a=mul(a,y^z)
        rows.append([mul(v,power(a,4094)) for v in l])
    for y,l in zip(points,rows):
        for p in points:
            z=0
            for v in reversed(l):z=v^mul(z,p)
            assert z==int(y==p)
    return list(zip(centers,points,rows))

@lru_cache(None)
def eval_plan(center):
    rows=[0]*96
    for j in range(8):
        x=center^int(ELEM[j])
        for i in range(8):
            w=power(x,i)
            for bit in range(12):
                for b in bits(mul(w,1<<bit)):rows[12*j+b]^=1<<(12*i+bit)
    return binary(rows)

class FullXor(Machine):
    def eval_d(self,d,x,y,rev):
        # D = (X^8+X+y)Q + R. Replace the first eight words by D(x+v), v in GF(8).
        low=sum(d[:8],[])
        if rev:self.linear(low,eval_plan(x),True)
        for i in (range(8,36) if rev else range(35,7,-1)):
            self.addterm(d,i-7,i,1);self.addterm(d,i-8,i,y)
        if not rev:self.linear(low,eval_plan(x))
    def point(self,d,target,coeffs):
        # Reserve three clean words. d[8] is a borrowed, generally nonzero quotient word.
        def make(j):return self.product(d[j],0,d[j+1],0)
        def erase(j,tmp):self.product(d[j],0,d[j+1],0,erase=tmp)
        a,b=make(0),make(2)
        p=self.product(a,0,b,0)
        erase(2,b);erase(0,a)
        c,e=make(4),make(6)
        borrowed=d[8];old=self.get_word(borrowed)
        for _ in range(2):
            self.product(c,0,e,0,target=borrowed)
            self.distribute(p,borrowed,target,coeffs)
        assert self.get_word(borrowed)==old
        erase(6,e);erase(4,c)
        a,b=make(0),make(2)
        self.product(a,0,b,0,erase=p)
        erase(2,b);erase(0,a)
    def get_word(self,v):return tuple(self.v[i] for i in v)
    def run(self,reverse):
        t=self.words[:35];d=self.words[35:]
        for x,y,l in (grid()[::-1] if reverse else grid()):
            self.eval_d(d,x,y,False)
            self.point(d,t,l)
            # Strip the monic term of the projected locator before interpolation.
            s=power(y,35)
            for w,h in zip(t,l):
                for j in bits(mul(s,h)):self.x(w[j])
            self.eval_d(d,x,y,True)
            self.mark(str(y))
        out,bill=self.finish(self.words)
        assert self.paid==self.shots*bill['ops']['HMR'] and bill['Q']==876
        assert bill['T']==35*11*42 and bill['ops']['HMR']==35*7*12
        return out,dict(**bill,HMR_lanes_checked=self.paid)
def expected(data):
    q=np.zeros((len(data),35),np.uint16)
    for begin in range(0,len(data),4096):
        sl=slice(begin,begin+4096)
        a=data[sl,:35];z=a
        for _ in range(3):z=vmul(z,z)
        z=z^a
        out=q[sl]
        for j in range(35):
            # Monic leading term is implicit.
            c=out[:,j-1] if j else 0
            out[:,j]=c^z[:,j]
            if j:
                prod=vmul(out[:,:j],z[:,j:j+1])
                prod[:,1:]^=out[:,:j-1]
                out[:,:j]=prod
    return q
def main():
    fast="--fast" in sys.argv
    x=inp(fast)
    if fast:x=x[:118]
    n=len(x);f,_,_=parent(x);del _
    q=expected(x);h=sha(q);start=sha(f)
    a=pack(f);f[:,:35]^=q;goal=pack(f)
    del f,q,x
    y,d=FullXor(a,n).run(False)
    assert y==goal
    print("VERIFIED full projected locator forward",n,d['T'],d['Q'],flush=True)
    b,r=FullXor(y,n).run(True)
    assert a==b
    print("VERIFIED full projected locator inverse",n,r['T'],r['Q'],flush=True)
    if fast:return
    assert start==load(HOME/'receipts'/'thin.json')['ports'][0]['input_sha']
    write('locator9',dict(VERIFIED=dict(scope="D preserved, N XOR all 35 nonmonic coefficients of projected F9. No separate clean projected locator. One occupied quotient word borrowed and restored per site.",
        weighted=102400,directed=n-102400,sha_input=start,sha_F=h,public_grid=[y for x,y,l in grid()],field_products_per_point=11,
        forward=d,inverse=r,T_both=d['T']+r['T'],errors=0,restoration_errors=0,unpaid_HMR=0,peak_RSS_bytes=peak())))
if __name__=="__main__":main()
