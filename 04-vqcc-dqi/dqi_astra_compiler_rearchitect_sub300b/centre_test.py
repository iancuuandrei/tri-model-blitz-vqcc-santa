# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual old and patched eight-frame loops on identical words."""
import ast,sys,json,random
from pathlib import Path
from leaf_test import envs,B,F,Wire,N,ONES,km,linear,rows,xp,pack,vals,fields
from leaf_patch import changed
def body(s):
    f=next(n for n in ast.walk(ast.parse(s)) if isinstance(n,ast.FunctionDef) and n.name=='centre_outer154')
    return f
def test():
    env=envs()
    original=Path('source/polarized_gf16_kernels.py').read_text()
    edited=dict(changed())['polarized_gf16_kernels.py']
    names={'_bits','_invert_gf2_cols','_solve_gf2_system','_mul4','outer2x2_gf12_terms','outer2x2_gf12_154','_emit_bipartite_ccx'}
    ns=[n for n in ast.parse(original).body if getattr(n,'name','')in names or (isinstance(n,ast.Assign)and getattr(n.targets[0],'id',None)=='OUTER2X2_GF4_11')]
    env.update(F12=F,pts=(1,),__name__='test')
    exec(compile(ast.Module(body=ns,type_ignores=[]),'outer','exec'),env)
    def load(s):
        exec(compile(ast.Module(body=[body(s)],type_ignores=[]),'centre','exec'),env)
        return env['centre_outer154']
    old=load(original);new=load(edited)
    def scalar(b,s,ds,rev=False,prior=None):
        factor=vals(s)
        if not rev:factor=list(map(F.inv,factor))
        for t in ds:
            for a,x in zip(t,pack([F.mul(a,v)for a,v in zip(factor,vals(t))])):a.x=x.x
    env['f']=dict(M=F,xor_product=xp,mul_keep=env['mul_keep'],scaleview=lambda b,x,s:linear(b,x,rows([F.mul(1<<i,s)for i in range(12)])),chart=lambda n,d:((1,0),(0,1)),ev=lambda n:((1,),),scalar_div=scalar)
    rng=random.Random(301891)
    def run(seed,rev=False):
        rng.seed(seed)
        def word():return [Wire(rng.getrandbits(N))for _ in range(12)]
        def two():return [word(),word()]
        frames=[(two(),two(),[two(),two()],2048+i)for i in range(8)]
        c=two();ds=[word(),word()]
        for t in ds:
            for w in t:w.x&=~1
        q=frames[-1][1]
        fac=pack(range(N))
        h=[F.mul(u^v,a^b) for u,v,a,b in zip(vals(q[0]),vals(q[1]),vals(c[0]),vals(c[1]))]
        e=pack([F.mul(2055,i)^x for i,x in enumerate(h)])
        def allwords():
            return [*ds,*c,*[w for r,q,h,d in frames for w in (*r,*q,*h[0],*h[1])]]
        def record():return [fields(w) for w in allwords()]
        orig=record();e0=fields(e)
        y=[[v]for v in ds]
        ref=B()
        old(ref,[fac],y,frames,False,None);pred=record()
        assert ref.peak==889 and ref.t==1904 and ref.bits==0 and not any(ref.m)
        old(ref,[fac],y,frames,True,None)
        assert orig==record()and ref.t==3808 and not any(ref.m)
        class Measured(B):
            def __init__(self):super().__init__();self.tau_peak=0
            def ccx(self,a,b,t):
                if 190<=self.t<190+3808:self.tau_peak=max(self.tau_peak,self.num_allocated_qubits)
                super().ccx(a,b,t)
        gate=Measured()
        prior=new(gate,[e],y,frames,False,None,c)
        assert gate.t==2094 and pred==record() and fields(e)==e0
        new(gate,[e],y,frames,True,prior,c)
        assert gate.t==4200 and orig==record() and fields(e)==e0 and gate.peak==889 and gate.tau_peak==865
        assert gate.bits==0 and gate.num_allocated_qubits==865 and not any(gate.m)
        return dict(trials=N,coefficient_checks=len(gate.m)*N,peak=gate.peak,frame_peak=gate.tau_peak,frame_T_each_way=1904,
                    reprojection_matches=True,old_sigma_HMR=len(ref.m),new_sigma_HMR=0,proposed_T=gate.t,phase_residuals=0)
    return run(301891)
if __name__=='__main__':
    r=test();print(r);Path('centre.json').write_text(json.dumps(r,indent=2))
