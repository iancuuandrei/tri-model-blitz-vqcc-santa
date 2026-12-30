# SPDX-License-Identifier: Apache-2.0
"""Count and displace by the logarithmic derivative of the smaller child. No clean factor oracle."""
from fixtures import HOME,load,save,sys,C,sha,pack,np,psutil,unpack
from mask import MomentMask,adapter
from tower import fixtures
from subspace import compress
from contextlib import ExitStack

def bits(value):
    while value:
        low=value&-value
        yield low.bit_length()-1
        value^=low

class Compressed(MomentMask):
    def coords(self):
        return [i for t in self.A[1::2] for i in t]
    def xor_square(self,back):
        ref,self.rows,self.kept,dep=compress()
        odd=self.coords()
        if not back:
            super().xor_square(False)
            for i in bits(ref):self.cx(self.D[34][11],odd[i])
        for j,m in dep:
            for i in bits(m):self.cx(odd[i],odd[j])
        if back:super().xor_square(True)
    def point(self,x):
        d=self.D[0]
        for u in d:self.x(u)
        with ExitStack() as stack:
            h=d[0]
            for u in d[1:]:h=stack.enter_context(self.and_bit(h,u))
            self.add_hit(h)
            odd=self.coords()
            for j in bits(self.rows[x-2048]&self.kept):self.cx(h,odd[j])
        for u in d:self.x(u)

class Orient(MomentMask):
    def adjust(self):
        z=self.Z
        # On 0..35, n>=18 is z5 XOR (z4 AND (z1 OR z2 OR z3)).
        for u in z[1:4]:self.x(u)
        with self.and_bit(z[1],z[2]) as a, self.and_bit(a,z[3]) as b:
            self.x(b)
            with self.and_bit(b,z[4]) as flag:
                self.cx(z[5],flag)
                for i in range(17):
                    for j in range(12):self.ccx(flag,self.D[2*i+1][j],self.A[2*i][j])
                self.cx(flag,self.A[34][0])
                self.cx(z[5],flag)
            self.x(b)
        for u in z[1:4]:self.x(u)
        s=self.stats()
        assert s['Q']==849 and s['T']==207 and s['HMR_lanes_checked']==self.n*3
        return [[self.v[j] for j in w] for w in self.A+self.D[:-1]],[self.v[i] for i in z],s

def main():
    fast='--fast' in sys.argv
    x=fixtures(fast)
    if fast:x=np.vstack([x[:114],x[2165:2237]])
    n=len(x)
    w=C.CDLL(str(HOME/'tmp'/'small.dll'))
    w.chart_trial.argtypes=[C.c_int]+[C.c_void_p]*6
    w.recover_small.argtypes=[C.c_int]+[C.c_void_p]*5
    parent=np.empty_like(x);m=np.empty((n,35),np.uint16)
    z=np.empty_like(m);small=np.empty((n,17),np.uint16);stats=np.zeros(6,np.int64)
    assert not w.chart_trial(n,*(v.ctypes.data for v in [x,parent,m,z,small,stats]))
    counts=(x[:,:35]>=2048).sum(axis=1).astype(np.uint8)
    del x,z,small
    if not fast:
        h=load(HOME/'receipts'/'mask.json')
        assert sha(parent)==h['sha_parent'] and sha(m)==h['masked_sha256'] and sha(counts)==h['count_sha256']
    degree=[int.from_bytes(np.packbits((counts>>i)&1,bitorder="little"),"little") for i in range(6)]
    assert len(set(counts))==36
    init=pack(parent)
    a,t0=adapter(init,n,True)
    y,c,f=Compressed(a,n,[0]*6).run()
    assert c==degree and y[35:]==a[35:]
    del a
    b,t1=adapter(y,n,False)
    assert b[:35]==pack(m) and b[35:]==init[35:]
    del m,y
    target,q,o=Orient(b,n,c).adjust()
    assert q==degree and target[35:]==init[35:]
    changed=unpack(target[:35],n)
    stats[:]=0
    children=np.empty_like(changed)
    rc=w.recover_small(n,*(v.ctypes.data for v in [parent,changed,counts,children,stats]))
    assert rc==0,rc
    signs=sha(changed);child=sha(children);ph=sha(parent)
    del children,changed,parent
    print("VERIFIED smaller",n,stats.tolist(),flush=True)
    b2,c2,o2=Orient(target,n,q).adjust()
    assert b2==b and c2==degree and o2==o
    del b,target
    y2,t2=adapter(b2,n,True)
    del b2
    a2,zero,r=Compressed(y2,n,c2).run(True)
    original,t3=adapter(a2,n,False)
    assert original==init and not any(zero) and t0==t2 and t1==t3
    assert t0["Q"]==t1["Q"]==840 and t0["T"]==t1["T"]==6174
    price=t0['T']+f['T']+t1['T']+o['T']
    assert price==45323 and r["T"]==f["T"]
    print("VERIFIED smaller return",price,f["Q"],flush=True)
    if fast:return
    save('small.json',dict(scope="Reversible (N,D,0) to (N XOR D*F'/F,D,n), F the smaller factor. Recovery of L,R from tester-side input/output difference is CPU only.",
      weighted=102400,directed=n-102400,sha_parent=ph,displaced_sha256=signs,cpu_children_sha256=child,degree_histogram=np.bincount(counts,minlength=36).tolist(),
      reduced_binary_span=198,adapter_to_moments=t0,adapter_to_numerator=t1,scan_down=f,scan_up=r,decision=o,
      T_each=price,Q=max(f["Q"],r["Q"],o["Q"],t0["Q"],t1["Q"]),HMR_each=f['ops']['HMR']+o['ops']['HMR'],
      smaller_right=int(stats[0]),smaller_left=int(stats[1]),empty_smaller=int(stats[2]),degree_seventeen=int(stats[3]),
      small_includes_padding=int(stats[4]),odd_padding=int(stats[5]),cpu_child_errors=0,errors=0,unpaid_HMR=0,restoration_errors=0,peak_RSS_bytes=psutil.Process().memory_info().peak_wset))
if __name__=="__main__":main()
