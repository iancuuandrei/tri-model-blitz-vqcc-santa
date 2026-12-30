# SPDX-License-Identifier: Apache-2.0
"""Lift the random-mask Hermite comparison to formal independent mask coefficients.
The two nonlinear scalar phase subroutines are tested here at their functional contract."""
from bridge1 import *
from native76 import native
import importlib.util
def build():
    path=HOME/'neon_cross'/'check.py'
    decl=importlib.util.spec_from_file_location('jet_delegate',path)
    mod=importlib.util.module_from_spec(decl);decl.loader.exec_module(mod)
    class Formal(mod.BitPlaneSim):
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw);self.debt=[];self.flags=[]
        def hmr(self,q):
            self.debt.append(self.wires[q].copy())
            self.flags.append(bool(self.wires[q].any()))
            self.wires[q].fill(0)
            self.hmr_bits+=1
            return 1<<(self.hmr_bits-1)
        def pay(self,mask,data):
            for i in bits(mask):self.debt[i]^=data
        def z_c(self,m,q):self.pay(m,self.wires[q])
        def ccz_c(self,m,a,b):self.pay(m,self.wires[a]&self.wires[b])
        def cz_c_reg(self,ms,reg):
            for m,q in zip(ms,reg,strict=True):
                if isinstance(m,np.ndarray):self.phase^=m&self.wires[q] # external arbitrary phase
                else:self.z_c(m,q)
        def phase_tensor(self,l,r,ms,terms):
            x=[self.wires[i] for i in l];y=[self.wires[i] for i in r]
            for a,b,w in terms:self.pay(lin(ms,w),lin(x,a)&lin(y,b))
        def phase_linear(self,r,ms,cols):
            for q,c in zip(r,cols,strict=True):self.z_c(lin(ms,c),q)
        def phase_bits(self):
            if self.debt:
                assert all(not x.any() for x in self.debt)
                assert self.live==865
                rep.append((self.hmr_bits,sum(self.flags)))
            return super().phase_bits()
    rep=[]
    def inverse_contract(sim,r,ms):
        n=len(r);assert n in (6,12) and len(ms)==n
        helper=sim.alloc(n)
        lut=mod.INV64_LUT if n==6 else mod.INV12_LUT
        vals=lut[sim.read_reg(r)]
        sim.write_reg(helper,vals)
        sim.cz_c_reg(ms,helper)
        # One charged aggregate contract for #76's conditional inverse phase. This
        # storage is only the adapter, never claimed as a gate realization.
        for i in helper:sim.wires[i].fill(0)
        sim.free(helper)
        sim.static_T+=4 if n==6 else 27
    scope=dict(vars(mod),BitPlaneSim=Formal,phase_inverse_six_exact=inverse_contract,
               phase_inverse_twelve_exact=inverse_contract)
    # A GF(2) linear form in masks is now an integer bitset, never a sampled uint64 array.
    for fn in ['narrow19_deferred','repay_norm6_entry','repay_norm12_entry','inv12_deferred','run_hermite_cell_bitplanes']:
        src=inspect.getsource(getattr(mod,fn)).replace('np.zeros(sim.n_words, dtype=np.uint64)','0')
        exec(compile(src,'<formal '+fn+'>','exec'),scope)
    return scope['run_hermite_cell_bitplanes'],rep
def collect(a):
    rows=[]
    def probe(i,*xs):
        if i>=0:return
        frames,A,V,g,upper,slots=xs
        a,e=ev(A,d1),ev(V,d1);u,w=slots[0][1],slots[1][1]
        def theta(z):return np.array([mul(M.sqrt(d1),z[0])^mul(d1,z[1]),z[0]^mul(1^M.sqrt(d1),z[1])])
        def nt(z):
            t=next(t for t in range(4096) if M.mul(t,t)^t==d1^2048)
            return ((z[0]^mul(t,z[1]))^(z[1]<<12)).astype(np.uint32)
        # An arbitrary additive H is allowed at this particular trace port. Use the actual boundary.
        rows.append(np.vstack([nt(e^theta(a)),nt(a),nt(u^theta(w)),nt(w),upper.astype(np.uint32)]))
    for k in range(0,len(a),4096):
        run(a[k:k+4096],[collections.Counter() for _ in range(8)],ds,tab,{},probe)
    return np.hstack(rows)
def main():
    fast='--fast' in sys.argv
    fn,rep=build()
    arr=native(fast);v=collect(arr)
    n=len(arr)
    # Padding is duplicates only. No credit for the extra columns.
    test=np.hstack([v,v[:,:(-n)%64]]) if n%64 else v
    results={}
    for var,price,masks in [('incumbent_76',810,244),('s2_shared',823,221)]:
        obj=fn(tuple(test),var,label='native_formal')
        assert obj['T_ret_static']==price and obj['hmr_bits_per_shot']==masks and obj['peak_Q']==889
        assert obj['hmr_phase_errors']==obj['value_errors']==0
        count,nonzero=rep[-1]
        assert count==masks
        results[var]=dict(forward_T=obj['T_fwd'],return_T=price,exposed_HMR=count,nonzero_before_payment=nonzero,
              checked=n*count,remaining_sign_coefficients=0,local_value_errors=0,peak_Q=889)
        print('VERIFIED jet HMR',var,n,results[var],flush=True)
    if not fast:
        save('jet_signs',dict(VERIFIED=dict(scope="Native scale at m1. All exposed HMR coefficients of joint and both inverse models. Scalar guarded phase6 and phase12 tested at exact functional contracts with published static charges, no internal gate claim.",
            weighted=102400,historical=14,sha_input=sha(arr),cell_sha256=sha(v),padding_excluded=test.shape[1]-n,
            agent_source_sha256=digest(HOME/'neon_cross'/'check.py'),comparison=results),
            PROJECTED=dict(static_regression_eight_cells=8*(823-810),net_saving=None,build=False)))
if __name__=='__main__':main()
