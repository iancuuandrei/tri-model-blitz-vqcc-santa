# SPDX-License-Identifier: Apache-2.0
"""Linear, mask-controlled routing into an existing target for the proposed dual trace.
No classical branching on a quantum word. Phase circuit is still disqualified by width."""
from trace_width import experiment
from native76 import native
from cross_move import ev,rx
from field_gate import *
def pack(a):return [int.from_bytes(np.packbits((a>>j)&1,bitorder="little").tobytes(),"little") for j in range(24)]
def unpack(z,n):
    a=np.zeros(n,np.uint32)
    for i,x in enumerate(z):a^=np.unpackbits(np.frombuffer(x.to_bytes((n+7)//8,"little"),np.uint8),bitorder='little')[:n].astype(np.uint32)<<i
    return a
def live(a):
    # Choose one fixed depth per sample, stratified, for each of W8 and W9.
    x=np.empty((6,len(a)),np.uint32)
    for k in range(0,len(a),2048):
        D=a[k:k+2048,:36].T.astype(np.int32);N=a[k:k+2048,36:].T.astype(np.int32)
        A,B=S[D[1::2]],S[D[::2]]
        g=mul(B[-1],I[A[-1]])
        U,W=S[N[::2]],S[N[1::2]]
        Y=[(U^mul(A,mul(U[-1],I[A[-1]])))[:-1],W]
        B=(B^mul(g,A))[:-1]
        for j,d in enumerate(places()):
            r,C=stress.step(A,B,d);q,E=stress.step(B,C,d)
            shift=next(t for t in range(4096) if M.mul(t,t)^t==d^2048)
            def nt(pair):
                u,v=ev(pair,d)
                return (u^mul(shift,v)).astype(np.uint32)^(v.astype(np.uint32)<<12)
            sub=np.arange(j,D.shape[1],8)
            for i,z in enumerate([C,B,*Y,B,A]):x[i,k+sub]=nt(z)[sub]
            A,B=C,E
            Y=[stress.step(y,C,d)[1] for y in Y]
    assert x[0].all() and x[4].all()
    return x
def matrix(mu):
    # Each entry of multiplication by mu is a parity of HMR bits. Only classical XOR is needed.
    r=[[0]*24 for _ in range(24)]
    for j in range(24):
        for k,x in enumerate(mu):
            for i in bits(prod24(1<<j,1<<k,2048)):r[i][j]^=x
    return r
def schedule(mu,allbits):
    mat=matrix(mu);ops=[]
    def add(i,j,c):
        assert i!=j
        for v in range(24):mat[j][v]^=mat[i][v]&c
        ops.append((i,j,c))
    for j in range(24):
        for k in range(j+1,24):
            add(k,j,(allbits^mat[j][j])&mat[k][j])
        assert mat[j][j]==allbits
        for i in range(24):
            if i!=j:add(j,i,mat[i][j])
    assert all(v==(allbits if i==j else 0) for i,row in enumerate(mat) for j,v in enumerate(row))
    return ops
def lower(w,t,m):
    n=len(t[0]);allbits=(1<<n)-1
    old=[pack(v) for v in t];regs=[a.copy() for a in old]
    cols=w.trace_dual_maps()[1]
    mus=[]
    for mask in m:
        z=pack(mask);mu=[0]*24
        for q,col in zip(z,cols):
            for j in bits(col):mu[j]^=q
        mus.append(mu)
    seen=0;sel=[]
    for v in mus:
        has=0
        for y in v:has|=y
        sel.append(has&(allbits^seen));seen|=has
    def swap(i):
        # Three CX with a classical condition implement each wire swap. Swap the mask metadata too.
        for arr in (regs,mus):
            for j in range(24):
                a=(arr[0][j]^arr[i][j])&sel[i]
                arr[0][j]^=a;arr[i][j]^=a
    for i in range(1,len(t)):swap(i)
    # Use identity for the all-zero case. In that branch the gates addressed to T read no input.
    mu=mus[0].copy();mu[0]^=allbits^seen
    ops=schedule(mu,allbits)
    for i,j,c in reversed(ops):regs[0][j]^=regs[0][i]&c
    def accumulate(i):
        mix=matrix(mus[i])
        for j,col in enumerate(mix):
            for k,cond in enumerate(col):regs[0][j]^=regs[i][k]&cond
    for i in range(1,len(t)):accumulate(i)
    routed=unpack([v&seen for v in regs[0]],n)
    for i in reversed(range(1,len(t))):accumulate(i)
    for i,j,c in ops:regs[0][j]^=regs[0][i]&c
    for i in reversed(range(1,len(t))):swap(i)
    assert regs==old
    # Compare to a separately computed scalar trace dual. The simulator never selects a pivot by data.
    raw=[unpack(z,n) for z in mus]
    ref=np.zeros(n,np.uint32)
    for j,v in enumerate(raw):
        ref^=np.fromiter((w.mul24(int(a),int(b)) for a,b in zip(v,t[j],strict=True)),np.uint32,count=n)
        assert np.array_equal(v,np.fromiter((lin(cols,int(u)) for u in m[j]),np.uint32,count=n))
    assert np.array_equal(ref,routed)
    return routed,dict(pivot_counts=[v.bit_count() for v in sel],no_pivot=n-seen.bit_count(),
        conditioned_CX_upper=2*(len(ops)+(len(t)-1)*(3*24+24*24)),gauss_classical_coeffs=len(ops),
        extra_qubits=0,extra_T=0,restoration_errors=0,linear_value_errors=0)
def main():
    fast='--fast' in sys.argv
    w=experiment()
    a=native(fast);v=live(a)
    rng=np.random.default_rng(0xB31076)
    n=len(a)
    results={}
    for name,u,ts in [('W8',v[0],v[1:4]),('W9',v[4],v[5:6])]:
        m=rng.integers(1<<24,size=ts.shape,dtype=np.uint32)
        # Exercise every classical route, notably all masks zero with the scalar still active.
        for i in range(len(ts)+1):m[:i,i::113]=0
        s=rng.integers(1<<12,size=n,dtype=np.uint32)
        z,stats=lower(w,ts,m)
        assert stats['no_pivot'] and all(stats['pivot_counts'])
        # Test all 45 dual HMR coefficients per sample. This reference includes the original bit masks.
        checked=w.run_dual_trace_158(u,list(ts),list(m),s)
        assert checked['phase_errors']==checked['hmr_error_lanes']==0 and checked['T']==158
        assert checked['hmr_checked_lanes']==n*45 and checked['peak_Q']==910
        # The dual-one mask is the ordinary field trace, so its numerator is exactly z.
        mask_one=sum(int(w.TR12[(1<<j)>>12])<<j for j in range(24))
        assert lin(w.trace_dual_maps()[1],mask_one)==1
        check_z=w.run_dual_trace_158(u,[z],[np.full(n,mask_one,np.uint32)],s)
        assert check_z==checked
        results[name]=dict(control_samples=n,controls=stats,phase=checked,numerator_sha256=sha(z))
        print('VERIFIED route',name,stats,checked['T'],checked['peak_Q'],flush=True)
    if fast:return
    save("trace_route",dict(VERIFIED=dict(scope="Native F10 scale. One depth per shot per call family, independent masks with forced zero cases. Classical Gaussian conditions simulated, no classical bytecode lowering. Only the two isolated calls.",
        weighted=102400,historical=14,seed=0xB31076,sha_input=sha(a),source_contracts_sha256=sha(v),cases=results),
        PROJECTED=dict(peak_Q_full=None,classical_B_full=None,net_saving=None,build=False)))
if __name__=="__main__":main()
