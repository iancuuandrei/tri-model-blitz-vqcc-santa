# SPDX-License-Identifier: Apache-2.0
"""The projected unit acts directly on 35 moments and D by a field-transpose schedule.
Tests share the full 70-moment cohorts. Neither the old nor the new numerator is required."""
from unit import *
@lru_cache(None)
def transpose_crt():
    rows=[0]*96
    for j in range(8):
        for b0,b in enumerate(ROOTS):
            for h,y in enumerate(remainder(b)[j]):
                for l in range(12):
                    for z in bits(mul(y,1<<l)):rows[12*j+z]^=1<<(24*b0+12*h+l)
    return binary(rows)

class Transposed(Machine):
    def quotient_t(self,hi,d,rev):
        if rev:self.add(hi[0],hi[-1])
        apply(self,hi,d[::-1],not rev)
        if not rev:self.add(hi[0],hi[-1])
        self.mark("quotient_transpose")
    def middle_t(self,lo,hi,d):
        for order in (range(34,0,-1),range(1,35)):
            for j in order:
                self.addterm(d,j,j+7,1);self.addterm(d,j,j+8,C0)
            if order.step<0:middle(self,lo,hi,d[1:][::-1])
        self.mark("middle_transpose")
    def residues_t(self,hi,d,rev):
        w=sum(hi,[])
        self.linear(w,transpose_crt(),True)
        for j,b in enumerate(ROOTS):
            self.evaluate(d,b)
            x,y=hi[2*j],hi[2*j+1]
            # J=[[0,1],[1,1]] is the extension trace Gram matrix. M^t = J M J^{-1}.
            self.swap(x,y);self.add(y,x)
            self.quadratic(d[0],d[1],x,y,b,rev)
            self.add(y,x);self.swap(x,y)
            self.evaluate(d,b)
        self.linear(w,transpose_crt())
        self.mark("quadratic_residues_transpose")
    def join_t(self,v,rev):
        for i in (range(27) if rev else range(26,-1,-1)):
            self.add(v[1+i],v[8+i]);self.cxmul(v[i],v[8+i],C0)
        self.mark("combine_transpose")
    def run(self,rev):
        v=self.words[:35];d=self.words[35:]
        if not rev:
            self.join_t(v,False);hi,lo=v[:8],v[8:]
            self.residues_t(hi,d,False);self.middle_t(lo,hi,d);self.quotient_t(hi,d,False)
            v=lo+hi
        else:
            lo,hi=v[:27],v[27:]
            self.quotient_t(hi,d,True);self.middle_t(lo,hi,d);self.residues_t(hi,d,True)
            v=hi+lo;self.join_t(v,True)
        out,bill=self.finish(v+d)
        assert self.paid==bill['ops']['HMR']*self.shots
        assert bill['Q']==872 and bill['T']==4678
        return out,dict(**bill,segments=self.sections,unpaid_HMR=0,HMR_lanes_checked=self.paid)

def linear_project(s,n,back=False):
    # Reversible all-70-word preprocessing, replacing S[8:70] by 62 weighted moments.
    # Leave S[0:8] live. Leading coefficient of X^8+X+c is one.
    w=Machine(s,n)
    for i in (range(62) if back else range(61,-1,-1)):
        w.add(w.words[i+1],w.words[i+8]);w.cxmul(w.words[i],w.words[i+8],C0)
    a,b=w.finish(w.words)
    assert b["Q"]==840 and b["T"]==0 and set(b["ops"])=={"CX"}
    return a,b

def main():
    fast="--fast" in sys.argv
    x=inp(fast)
    if fast:x=x[:118]
    n=len(x);f,g,stats=parent(x)
    w=dll("project_unit")
    q=np.empty_like(x);call(w.startS,x,q)
    a=pack(q)
    r,linear=linear_project(a,n)
    back,_=linear_project(r,n,True);assert back==a
    del back
    table=np.array([weight(i) for i in range(4096)],dtype=np.uint16)
    for off in range(0,n,4096):
        sl=slice(off,off+4096)
        x[sl,35:]=vmul(x[sl,35:],table[x[sl,:35]])
    p=np.empty_like(x);call(w.startS,x,p)
    assert pack(p[:,:62])==r[8:] and r[:8]==a[:8]
    ha,hp=sha(q),sha(p)
    del x,q,r
    if not fast:assert ha==load(HOME/'receipts'/'pencil.json')['sha_input']
    d=pack(f[:,35:]);assert np.array_equal(f[:,35:],g[:,35:])
    original=a[:35]+d;want=pack(p[:,:35])+d
    del a,d,f,g,p
    out,down=Transposed(original,n).run(False)
    assert out==want
    print("VERIFIED transpose down",n,down['Q'],down['T'],linear,flush=True)
    back,up=Transposed(out,n).run(True)
    assert back==original
    print("VERIFIED transpose up",n,up['Q'],up['T'],flush=True)
    if fast:return
    write('transpose',dict(VERIFIED=dict(scope="On S_lo,D, exact weighted 35-word shift and inverse. Also reversible 70-input preprocessing with first 62 weighted moments by Clifford alone. No H price.",
        weighted=102400,directed=n-102400,moments_sha=ha,weighted_moments_sha=hp,c=C0,forward=down,inverse=up,T_both=down['T']+up['T'],
        linear_preprocessing_each=linear,errors=0,restoration_errors=0,unpaid_HMR=0,peak_RSS_bytes=peak())))
if __name__=="__main__":main()
