# SPDX-License-Identifier: Apache-2.0
"""Isolated reversible leading Hankel 2x2 pivot. Fixed program, exact word and HMR tests.
Two RHS are present. Their PUBLIC exchange, if desired, is outside this solve.
The input frame contains the three Hankel entries and four RHS words in existing slots.
"""
from core import *
import importlib.util
def load_gate_library():
    path=C1/'neon_walk'/'check.py'
    decl=importlib.util.spec_from_file_location('width_gate_library',path)
    mod=importlib.util.module_from_spec(decl);decl.loader.exec_module(mod)
    return mod
g=load_gate_library()
mulTerms={12:g.tensor_gf4096_42()[0],6:g.tensor_gf64_15()[0],3:g.tensor_gf8_6()}
def xorprod(sim,x,y,z):sim.emit_bipartite(x,y,z,mulTerms[len(x)])
def payprod(sim,x,y,z):sim.pay_bipartite_hmr(x,y,z,mulTerms[len(x)])
def add(sim,x,y):
    for i,j in zip(x,y,strict=True):sim.cx(i,j)
def linear_inv3():
    f=g.INV3
    lin=[f[1<<i] for i in range(3)]
    qt=[(i,j,f[(1<<i)^(1<<j)]^lin[i]^lin[j]) for i in range(3) for j in range(i+1,3)]
    for v in range(8):
        t=0
        for i in range(3):
            if v>>i&1:t^=lin[i]
        for i,j,c in qt:
            if (v>>i&1) and (v>>j&1):t^=c
        assert t==f[v]
    return lin,qt
class TestSim(g.ExactGateSim):
    def __init__(self,a,bits_free,base_live):
        super().__init__([q for row in a for q in bitpack(row)],len(a[0]),bits_free,base_live)
        self.nonzero=[];self.hmr_peak=0
    def hmr(self,wires,release=True):
        mids=super().hmr(wires,release)
        self.hmr_peak=max(self.hmr_peak,len(self.hmr_targets))
        self.nonzero.extend(bool(self.hmr_targets[i]) for i in mids)
        return mids
def inv_into(sim,x):
    """Out-of-place reciprocal. Keep the norm tower for zero-T measurement in reverse."""
    n=len(x);k=n//2
    if n==3:
        z=sim.alloc(3)
        add(sim,x,z);g.emit_inv3_inplace(sim,z)
        def finish():
            ms=sim.hmr(z);linear,quads=linear_inv3();sim.pay_linear_hmr(x,ms,linear)
            for i,j,value in quads:
                for b in g.bits(value):sim.pay_cz(ms[b],x[i],x[j])
            sim.settle(ms)
        return z,finish
    basis=g.quad_basis(n)
    sim.apply_linear(x,basis['to_ops']);lo,hi=x[:k],x[k:]
    norm=sim.alloc(k)
    for w,col in zip((lo,hi),g.norm_cols(k,basis['delta'])):sim.xor_linear_cols(w,norm,col)
    xorprod(sim,lo,hi,norm)
    inv,release=inv_into(sim,norm)
    z=sim.alloc(n)
    add(sim,hi,lo)
    for arg,out in ((lo,z[:k]),(hi,z[k:])):xorprod(sim,arg,inv,out)
    add(sim,hi,lo)
    for w in (x,z):sim.apply_linear(w,basis['from_ops'])
    def finish():
        for w in (x,z):sim.apply_linear(w,basis['to_ops'])
        add(sim,hi,lo)
        masks=sim.hmr(z)
        for arg,target in ((lo,masks[:k]),(hi,masks[k:])):payprod(sim,arg,inv,target)
        sim.settle(masks)
        add(sim,hi,lo)
        release()
        sim.erase_norm_hmr(lo,hi,norm,basis['delta'],k)
        sim.apply_linear(x,basis['from_ops'])
    return z,finish
def zero(sim,x,dst,control=None):
    """XOR [x=0] or control*[x=0] into dst. Erase every intermediate immediately."""
    for q in x:sim.x(q)
    q=([control] if control is not None else [])+x
    left=q[0];book=[]
    for right in q[1:-1]:
        t=sim.alloc(1);sim.ccx(left,right,t);book.append((left,right,t));left=t
    sim.ccx(left,q[-1],dst)
    for a,b,t in reversed(book):
        m=sim.hmr(t);sim.pay_cz(m[0],a,b);sim.settle(m)
    for q in x:sim.x(q)
def coeffs(sim,a,b,c):
    """Flag z=singular, g=no admissible 1- or 2-step pivot. Bypass on g=1."""
    delta=sim.alloc(12)
    xorprod(sim,a,c,delta)
    sqcol=g.norm_cols(12,1)[0]
    sim.xor_linear_cols(b,delta,sqcol)
    z=sim.alloc(1);zero(sim,delta,z)
    gap=sim.alloc(1);zero(sim,a,gap,z)
    sim.cx(gap,a[0])
    # a*=a + gap. On z we want diag(a*,1). Otherwise keep H.
    for i,k in zip(a,delta):sim.ccx(z,i,k)
    b1=sim.alloc(12);c1=sim.alloc(12)
    sim.x(z)
    for src,dst in [(b,b1),(c,c1)]:
        for i,j in zip(src,dst):sim.ccx(z,i,j)
    sim.x(z);sim.cx(z,c1[0])
    inv,free_inv=inv_into(sim,delta)
    def finish():
        free_inv()
        sim.cx(z,c1[0]);sim.x(z)
        for src,dst in [(b,b1),(c,c1)]:
            mids=sim.hmr(dst)
            for i,m in zip(src,mids):sim.pay_cz(m,z,i)
            sim.settle(mids)
        sim.x(z)
        for i,k in zip(a,delta):sim.ccx(z,i,k)
        sim.cx(gap,a[0])
        zero(sim,a,gap,z);sim.release(gap)
        zero(sim,delta,z);sim.release(z)
        mask=sim.hmr(delta);payprod(sim,a,c,mask);sim.pay_linear_hmr(b,mask,sqcol);sim.settle(mask)
    return (a,b1,c1),delta,inv,z,gap,finish
def sym(sim,coeff,xx):
    a,b,c=coeff;x,y=xx
    out=sim.alloc(24);u,v=out[:12],out[12:]
    add(sim,b,a);add(sim,b,c)
    xorprod(sim,a,x,u);xorprod(sim,c,y,v)
    add(sim,b,c);add(sim,b,a)
    add(sim,y,x);add(sim,u,v)
    xorprod(sim,b,x,u)
    add(sim,u,v);add(sim,y,x)
    sim.swap(x+y,out)
    return sim.hmr(out)
def pay_mat(sim,coeff,xx,ms):
    a,b,c=coeff;x,y=xx
    for p,q,w in [(a,x,ms[:12]),(b,y,ms[:12]),(b,x,ms[12:]),(c,y,ms[12:])]:payprod(sim,p,q,w)
    sim.settle(ms)
def kernel(sim,reverse=False,regs=None):
    if regs is None:regs=[list(range(j,j+12)) for j in range(0,84,12)]
    assert len(set(q for word in regs for q in word))==84
    a,b,c,x,y,v,w=regs
    mat,det,inv,z,gap,finish=coeffs(sim,a,b,c)
    # Flags are available for external conditional scheduling while controls are live.
    marks=(sim.v[z],sim.v[gap])
    adj=mat[::-1]
    for pair in ((x,y),(v,w)):
        if not reverse:
            old=sym(sim,adj,pair)
            for part in pair:
                tmp=sim.alloc(12)
                xorprod(sim,part,inv,tmp);sim.swap(tmp,part)
                mid=sim.hmr(tmp);payprod(sim,part,det,mid);sim.settle(mid)
            pay_mat(sim,mat,pair,old)
        else:
            old=sym(sim,mat,pair)
            # Pay H^-1 x by projecting the adjugate against x_j/det one word at a time.
            for j,part in enumerate(pair):
                tmp=sim.alloc(12);xorprod(sim,part,inv,tmp)
                payprod(sim,adj[j],tmp,old[:12]);payprod(sim,adj[j+1],tmp,old[12:])
                m=sim.hmr(tmp);payprod(sim,part,inv,m);sim.settle(m)
            sim.settle(old)
    finish();sim.check_clean()
    return marks
def bitpack(z):
    return [int.from_bytes(np.packbits((z>>k)&1,bitorder="little").tobytes(),"little") for k in range(12)]
def expected(ex):
    a,b,c,x,y,v,w=ex
    det=mul(a,c)^sq(b)
    z=det==0;gap=(a==0)&z
    denom=np.where(z,a^gap,det)
    assert denom.all()
    ca=a^gap;cb=np.where(z,0,b);cc=np.where(z,1,c)
    out=[a,b,c]
    for f,h in [(x,y),(v,w)]:
        out.extend([mul(mul(f,cc)^mul(h,cb),I[denom]),mul(mul(h,ca)^mul(f,cb),I[denom])])
    return np.array(out),z,gap
def test(ex):
    expected_out,z,gap=expected(ex)
    bits=TestSim(ex,100,840)
    old=bits.v.copy()
    marks=kernel(bits)
    assert marks==(bitpack(z.astype(np.int32))[0],bitpack(gap.astype(np.int32))[0])
    assert bits.v[:84]==[w for row in expected_out for w in bitpack(row)]
    initial=bits.t_count();mid=bits.next_mid
    # Globally arbitrary linear phase on the transformed packet, measured here on a fixed sample.
    # All HMR coefficients are checked independently, without mask sampling.
    external=0
    for i in range(36,84,3):bits.z_ext(i,bits.one);external^=bits.v[i]
    assert kernel(bits,True)==marks and bits.v==old and bits.phase==external
    ledger=dict(base=840,peak=bits.peak,aux=bits.peak-840,forward=initial,reverse=bits.t_count()-initial,
        HMR_before=mid,HMR_total=bits.next_mid,max_pending_HMR=bits.hmr_peak,ops=dict(bits.ops))
    assert bits.hmr_checked_lanes==bits.next_mid*len(ex[0])
    return ledger,dict(rows=len(z),singular_two=pop(z),single_fallback=pop(z&~gap),zero_pair_needs_longer=pop(gap),
        zero_first_honest_two=pop((ex[0]==0)&~z),checked_coefficients=bits.hmr_checked_lanes,
        observable_payment_columns=sum(bits.nonzero),value_errors=0,phase_errors=0)
def sites():
    x=np.load(ROOT/'tmp'/'S.npy',mmap_mode='r')
    assert sha(x)==read(ROOT/'receipts'/'direct.json')['VERIFIED']['raw_70_moments_sha256']
    a=data()
    if '--fast' in sys.argv:x=np.vstack([x[::101][:1000],x[-14:]])
    # Actual first Hankel pair on the moments. Two right-hand sides from the key equation.
    yield "key",x[:,[0,1,2,35,36,37,38]].T.astype(np.int32)
    # Leading pair for the trace transform after the degree-one singleton has been removed.
    D=a[:,:36].T.astype(np.int32);D=mul(D,I[D[-1]])
    A,B=S[D[1::2]],S[D[::2]]
    gamma=B[-1]
    b=(B^mul(gamma,A))[:-1]
    u=b[-1];v=b[-2]^mul(u,A[-2]);w=b[-3]^mul(v,A[-2])^mul(u,A[-3])
    mu=S[x[:,:5].T]
    h=[]
    for j in range(4):
        t=mu[j+1]^mul(gamma,mu[j])
        if j>=2:t^=mul(u,mu[j-2])
        h.append(t)
    yield "trace",np.array([u,v,w,h[0],h[2],h[1],h[3]])
    # All 4096 values for each singular and regular shape including fallback, bypass, and both.
    rng=np.random.default_rng(7633)
    ar=rng.integers(0,4096,size=(7,4,4096),dtype=np.int32)
    a,b,c=ar[:3];t=np.arange(4096,dtype=np.int32)
    a[0]=0;b[0]=t;c[0]=1
    a[1]=t;b[1]=1;c[1]=I[t]
    a[2]=0;b[2]=0;c[2]=t
    a[3]=t;b[3]=0;c[3]=1
    yield "directed",ar.reshape(7,-1)
def main():
    report={};ledger=None
    for tag,a in sites():
        new,report[tag]=test(a)
        if ledger is not None:assert ledger==new
        ledger=new
        print("VERIFIED",tag,ledger,report[tag],flush=True)
    assert ledger['forward']==ledger['reverse']==42+46+24+24+66+2*(3+2)*42
    assert ledger['peak']==840+12+2+24+30+24
    store("pivot",dict(VERIFIED=dict(scope="Exact physical 2x2 pivot on pre-existing matrix and two disjoint RHS words pairs. Flags consumed locally. No cut schedule, trace chart or hidden controls credited.",ledger=ledger,cases=report,
        imported_gate_model=digest(C1/'neon_walk'/'check.py'),all_HMR_checked=sum(v['checked_coefficients'] for v in report.values())),
        PROJECTED=dict(need_external_flag_storage_or_interleaving=True,global_Q=None,charged_saving=None,build=False)))
if __name__=='__main__':main()
