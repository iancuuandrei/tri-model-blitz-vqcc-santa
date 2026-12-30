# SPDX-License-Identifier: Apache-2.0
"""Single-pass addition of L*R' into an occupied numerator, without any root/degree oracle."""
from fixtures import HOME,R5,load,save,sys,C,sha,pack,np,psutil,mul,matrix_ops,unpack
from tower import fixtures
from tail import Gates,Machine
from contextlib import ExitStack
from chart import Fused
from triangular import adapter
from boolean import SQ,bits
import importlib.util
spec=importlib.util.spec_from_file_location('r5_linear',R5/'astra_selector'/'check.py')
fft=importlib.util.module_from_spec(spec)
spec.loader.exec_module(fft)

class MomentMask(Gates):
    def __init__(self,data,n,degree=None):
        self.with_degree=degree is not None
        degree=[] if degree is None else degree
        payload=[b for w in data for b in w]+degree
        assert len(data)==70 and len(degree) in (0,6)
        Machine.__init__(self,payload,n,876-len(payload),len(payload))
        ids=list(range(len(payload)))
        self.A=[ids[12*i:12*i+12] for i in range(35)]
        self.D=[ids[12*i:12*i+12] for i in range(35,70)]
        self.Z=ids[840:]
        # Leading coefficient is public, hence translated into X gates on its targets.
        self.D.append(fft.fpow(fft.N[35][35],4094))
    def add(self,out,src,c):
        if not c:return
        if isinstance(src,int):
            for i in bits(mul(c,src)):self.x(out[i])
        else:
            for j,row in enumerate(fft.matrix(c)):
                for i in row:self.cx(src[i],out[j])
    def bases(self,back):
        for j in (range(36) if back else range(35,-1,-1)):
            col=fft.N[j]
            if j<35:
                a=self.D[j]
                ops=fft.mat_diag(fft.fpow(col[j],4094))
                if not back:
                    for i,k in ops:self.cx(a[i],a[k])
            for i,c in enumerate(col[:-1]):
                self.add(self.D[i],self.D[j],c)
            if j<35 and back:
                for i,k in reversed(ops):self.cx(a[i],a[k])
    def xor_square(self,back):
        for j in (range(1,18) if back else range(17,0,-1)):
            a=self.A[j];b=self.A[2*j]
            for i,k in SQ:self.cx(a[i],a[k])
            for i in range(12):self.cx(a[i],b[i])
            for i,k in reversed(SQ):self.cx(a[i],a[k])
    def add_hit(self,h):
        # z <- z+h mod 64. Carry into bit 5 can be used as a single CCX.
        t=[h]
        for j in range(4):
            q=self.alloc();self.ccx(t[-1],self.Z[j],q);t.append(q)
        self.ccx(t[-1],self.Z[4],self.Z[5])
        self.cx(t[-1],self.Z[4])
        for j in range(3,-1,-1):
            self.remove_and(t[j+1],t[j],self.Z[j])
            self.cx(t[j],self.Z[j])
    def point(self,x):
        d=self.D[0]
        for u in d:self.x(u)
        with ExitStack() as stack:
            h=d[0]
            for u in d[1:]:h=stack.enter_context(self.and_bit(h,u))
            if self.with_degree:self.add_hit(h)
            p=x;c=mul(x,x)
            for j in range(1,35,2):
                for i in bits(p):self.cx(h,self.A[j][i])
                p=mul(p,c)
        for u in d:self.x(u)
    def walk(self,h,p,n):
        if h==0:
            assert n==1 and p>=2048
            return self.point(p)
        k=h-1;s=1<<k;b=n-s
        if b<=0:
            self.walk(k,p,n);self.walk(k,p+s,n)
            return
        assert 0<b<=s
        g=fft.gamma(k,p)
        def shear(c):
            for j in range(b):self.add(self.D[j],self.D[j+s],c)
        shear(g)
        self.walk(k,p,s)
        shear(1)
        self.walk(k,p+s,s)
        shear(g^1)
    def run(self,reverse=False):
        self.xor_square(False)
        self.cx(self.D[34][11],self.A[0][0])
        if reverse:
            for u in self.Z:self.x(u)
        self.bases(False)
        self.walk(11,2048,36)
        self.bases(True)
        if reverse:
            for u in self.Z:self.x(u)
        self.xor_square(True)
        s=self.stats()
        assert s['Q']==(861 if self.with_degree else 851)
        assert s['T']==2048*(16 if self.with_degree else 11)
        assert s['ops']['HMR']==2048*(15 if self.with_degree else 11)
        assert s['HMR_lanes_checked']==self.n*s['ops']['HMR']
        return [[self.v[j] for j in w] for w in self.A+self.D[:-1]],[self.v[i] for i in self.Z],s

def main():
    fast='--fast' in sys.argv
    x=fixtures(fast)
    if fast:x=np.vstack([x[:114],x[2165:2237]])
    n=len(x)
    w=C.CDLL(str(HOME/'tmp'/'chart.dll'))
    w.chart_trial.argtypes=[C.c_int]+[C.c_void_p]*6
    w.startS.argtypes=[C.c_int,C.c_void_p,C.c_void_p]
    parent=np.empty_like(x);m=np.empty((n,35),np.uint16)
    z=np.empty_like(m);small=np.empty((n,17),np.uint16);stats=np.zeros(5,np.int64)
    assert not w.chart_trial(n,*(v.ctypes.data for v in [x,parent,m,z,small,stats]))
    if not fast:
        h=load(HOME/'receipts'/'chart.json')
        assert sha(parent)==h['sha_parent'] and sha(small)==h['projection_sha256']
    del z,small
    s=np.empty_like(x)
    assert not w.startS(n,x.ctypes.data,s.ctypes.data)
    counts=(x[:,:35]>=2048).sum(axis=1).astype(np.uint8)
    assert len(set(counts))==36
    degree=[int.from_bytes(np.packbits((counts>>i)&1,bitorder="little"),"little") for i in range(6)]
    h=sha(parent);ms=sha(m)
    del x
    init=pack(parent);ref=pack(m)
    del parent,m
    a,t0=adapter(init,n,True)
    assert pack(s[:,:35])==a[:35] and a[35:]==init[35:]
    del s
    out,unused,raw=MomentMask(a,n).run()
    assert not unused and out[35:]==a[35:]
    target,t1=adapter(out,n,False)
    assert target[:35]==ref and target[35:]==init[35:]
    assert t0["Q"]==t1["Q"]==840 and t0["T"]==t1["T"]==6174
    print("VERIFIED moment XOR",n,raw["T"],raw["Q"],flush=True)
    b,t2=adapter(target,n,True)
    assert b==out and t2==t0
    del target,b
    back,_,rev=MomentMask(out,n).run(True)
    assert back==a and rev==raw
    original,t3=adapter(back,n,False)
    assert original==init and t3==t1
    del original,init,ref,back
    print("VERIFIED numerator involution",n,raw['T']+12348,flush=True)
    new,cnt,live=MomentMask(a,n,[0]*6).run()
    assert new==out and cnt==degree
    orig,clean,clear=MomentMask(new,n,cnt).run(True)
    assert orig==a and not any(clean)
    assert live['T']==clear['T'] and live['Q']==clear['Q']
    print("VERIFIED counted",n,live['T'],live['Q'],flush=True)
    if fast:return
    save("mask.json",dict(scope="D-controlled XOR of L R' on the occupied N word bank, or directly in first 35 moments. Optional degree. No child factors or H in the circuit.",
        weighted=102400,directed=n-102400,sha_parent=h,masked_sha256=ms,count_sha256=sha(counts),right_degree_histogram=np.bincount(counts,minlength=36).tolist(),
        moments=raw,moments_inverse=rev,adapter_to_moments=t0,adapter_to_numerator=t1,
        counted_moments=live,counted_moments_inverse=clear,numerator_T_each=raw['T']+12348,counted_numerator_T_each=live['T']+12348,
        errors=0,unpaid_HMR=0,restoration_errors=0,peak_RSS_bytes=psutil.Process().memory_info().peak_wset))
if __name__=="__main__":main()
