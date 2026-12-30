# SPDX-License-Identifier: Apache-2.0
"""Exact sorted quadratic to pair circuit. Uses the inverse twice, then pays the comparison bit."""
from dual import base,sha,np,inputs,old
import runpy,json,sys
from check import pack,vmul,terms
from boolean import mul,AS
neon=runpy.run_path(str(base/"neon_shared"/"check.py"))
Bare=neon["Quad2Pair"]
rows=[[j for j in range(12) if mul(1<<i,1<<j)&1] for i in range(12)]
assert all(rows)

class Sorted(Bare):
    # All temporary wires use the 36-wire allocator of the local member.
    def bit_product(self,h,a,f,erase):
        if erase:self.measure(f)
        for i,col in enumerate(rows):
            j=col[0]
            for k in col[1:]:self.cx(a[k],a[j])
            if erase:self.pay(h[i],a[j])
            else:self.ccx(h[i],a[j],f)
            for k in col[:0:-1]:self.cx(a[k],a[j])
        if erase:self.finish_measure()
    def compare(self,s,a,f,erase):
        # If s=0 both slots are zero. Else f=a[highest bit of s].
        # E_j is the condition that s[11:j] inclusive is zero.
        for j in range(1,12):self.x(s[j])
        E={11:s[11]}
        for j in range(10,0,-1):
            E[j]=self.alloc()
            self.ccx(E[j+1],s[j],E[j])
        if erase:self.measure(f);self.pay(a[11])
        else:self.cx(a[11],f)
        for j in range(1,12):
            self.cx(a[j-1],a[j])
            if erase:self.pay(E[j],a[j])
            else:self.ccx(E[j],a[j],f)
            self.cx(a[j-1],a[j])
        if erase:self.finish_measure()
        for j in range(1,11):self.remove_and(E[j],s[j],E[j+1])
        for j in range(1,12):self.x(s[j])
    def order(self,s,h,a,u,v,reverse):
        # Before sorting low_bit(h*a)=0. After sorting it is exactly the lost swap flag.
        flag=self.alloc()
        if reverse:self.bit_product(h,a,flag,False)
        else:self.compare(s,a,flag,False)
        self.add(s,a,flag)
        self.swap(u,v,flag)
        if reverse:self.compare(s,a,flag,True)
        else:self.bit_product(h,a,flag,True)
        self.stage("sort and restore phase")
    def solve(self,reverse=False):
        s,p,u,v=self.words
        if reverse:self.add(p,s)
        n,w,h=self.build_inv_s(s)
        self.stage("inverse")
        if not reverse:
            self.transfer(h,1,s,1,p)
            self.transfer(h,0,s,0,v)
            self.linear(p,AS,True)
            assert self.v[p[0]]==0
            self.product(p,0,u,0,target=v)
            self.add(v,u)
            self.transfer(s,0,h,0,p)
            self.stage("two roots and amplitudes")
            self.order(s,h,p,u,v,False)
        else:
            self.order(s,h,p,u,v,True)
            self.transfer(h,0,s,0,p)
            assert self.v[p[0]]==0
            self.add(v,u)
            self.product(p,0,u,0,target=v)
            self.linear(p,AS)
            self.transfer(s,0,h,0,v)
            self.transfer(s,1,h,1,p)
            self.stage("two roots and amplitudes")
        self.drop_inv_s(s,n,w,h)
        if not reverse:self.add(p,s)
        self.stage("release")
        z=self.result()
        assert z["Q"]==876 and z["T"]==(289 if reverse else 288)
        return [[self.v[j] for j in w] for w in self.words],z
def step(t,n,back,klass=Sorted):
    # Interface s,p,M0,M1 -> b,v,a,u and inverse. The permutation is static wiring.
    if back:t=[t[j] for j in (0,2,3,1)]
    out,r=klass(t,n,terms).solve(back)
    if not back:out=[out[j] for j in (0,3,1,2)]
    return out,r
def test(data,compare):
    n=len(data);a,b,u,v=data[:,0],data[:,1],data[:,35],data[:,36]
    src=pack(np.column_stack([a^b,vmul(a,b),u^v,vmul(a,u)^vmul(b,v)]))
    goal=pack(np.column_stack([b,v,a,u]))
    out,f=step(src,n,False)
    assert out==goal
    restored,r=step(out,n,True)
    assert restored==src
    if compare:
        oldf,af=step(src,n,False,Bare)
        oldr,ar=step(goal,n,True,Bare)
        assert oldf==goal and oldr==src and af["T"]==ar["T"]==338 and af["Q"]==ar["Q"]==876
    return f,r
def run():
    from stress import samples
    from dual import directed
    if "--fast" in sys.argv:
        a,b=test(directed(),True)
        print("VERIFIED",a["T"],b["T"],a["ops"]["HMR"],b["ops"]["HMR"]);return
    rows=inputs();f,r=test(rows,True)
    print("VERIFIED canonical",len(rows),f['T'],r['T'],flush=True)
    stats=[]
    for name,x in samples():
        assert test(x,False)==(f,r)
        stats.append([name,len(x)])
    # One representative for each nonzero difference, with and without a pad.
    z=np.arange(1,4096,dtype=np.uint16)
    a=np.where(z==1,2,1).astype(np.uint16)
    b=a^z
    p=np.zeros((len(z)*2+1,70),dtype=np.uint16)
    p[:4095,1]=z;p[:4095,36]=z
    p[4095:-1,0]=np.minimum(a,b);p[4095:-1,1]=np.maximum(a,b)
    p[4095:-1,35:37]=z[:,None]
    assert test(p,True)==(f,r)
    stats.append(["all_differences_plus_empty",len(p)])
    summary=dict(scope="s,p,M0,M1 only. Known symmetric data are not inferred by this converter.",
        old_ordered_both_T=676,new_ordered_both_T=f["T"]+r["T"],peak_Q=876,
        same_weighted=102400,same_directed=40,new_directed=114,extra=stats,
        cohort_sha256=sha(rows[:102440]),forward=f,reverse=r,
        weighted_HMR_coefficients=102400*(f['ops']['HMR']+r['ops']['HMR']),unpaid_HMR=0,value_reset_errors=0)
    (base/"receipts"/"quad.json").write_text(json.dumps({"VERIFIED":summary},indent=2)+"\n",encoding="utf-8")
    print("VERIFIED",stats,summary["weighted_HMR_coefficients"])
if __name__=="__main__":run()
