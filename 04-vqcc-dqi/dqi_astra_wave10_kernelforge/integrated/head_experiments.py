# SPDX-License-Identifier: Apache-2.0
"""Measured head-closure alternatives. The phase-only row is a negative control for restoration."""
from pathlib import Path
import inspect,json,sys
import numpy as np
import test_arithmetic as ta
import kickmix as km
import gf24_nested_norm as A
from quantum_reciprocal import bit_matrix
from tower_inverse import phase_product,kernel
from inverse19 import fresh59
from phase_inverse12 import phase_inverse_twelve_polynomial
from return_pass import stream
from lowspace_field import inverse_three
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'stack/code'))
import npclose

def retained(b,s,y,rec):
    # Hold the GF8 child. This is intentionally allowed to exceed the target here.
    import nested_norm_inverse as nn
    from tower_inverse import init_norm,apply_inplace_linear,quadratic_basis
    from polarized_gf16_kernels import _repay_inv6_with_w3
    code=inspect.getsource(npclose._body)
    start=code.index('    cm = Prior.inverse_six_deferred')
    end=code.index('    Prior.repay_norm_entry',start)
    code=code[:start]+"""    ci=quadratic_basis(6)
    apply_inplace_linear(builder,child,ci['to_tower'])
    l,h=child[:3],child[3:]
    w3=init_norm(builder,l,h,ci['delta'])
    inverse_three(builder,w3)
    cm=[]
    scratch=builder.alloc_qubits(3)
    for part in (l,h):
        xor_product(builder,part,w3,scratch)
        builder.swap(part,scratch)
        sm=builder.alloc_bits(3)
        builder.hmr(scratch,sm);cm.append(sm)
    builder.free(scratch)
    builder.cx(h,l)
    apply_inplace_linear(builder,child,ci['from_tower'])
"""+code[end:]
    code=code.replace('phase_inverse_six(builder, c, child_mask)','_repay_inv6_with_w3(builder,c,w3,child_mask)')
    from inverse19 import geometry
    assert (ci:=quadratic_basis(6))['to_tower']==geometry()[0] and ci['delta']==geometry()[-1]
    ctx=dict(globals(),_repay_inv6_with_w3=_repay_inv6_with_w3)
    exec(compile(code,'<retained-three>','exec'),ctx)
    b.free(ctx['_body'](A,b,s,y,rec))
    rec.closed=True

def half_phase():
    b=km.CircuitBuilder()
    den=b.create_quantum_register(12,'s')
    val=b.create_quantum_register(12,'a')
    mask=b.create_classical_register(12,'m')
    z=fresh59(b,den)
    phase_product(b,val,z,mask,kernel(12))
    h=b.alloc_bits(12);b.hmr(z,h);b.free(z)
    phase_inverse_twelve_polynomial(b,den,h);b.free(h)
    cir=b.finish_circuit()
    assert cir.operation_statistics().num_toffoli_like==86
    f=km.GF2Field(12)
    denv=np.arange(4096,dtype=np.int64)
    trials=errors=0
    for i in range(4):
        rng=np.random.default_rng(77157+i)
        num,ms=rng.integers(4096,size=(2,len(denv)))
        sim=km.Simulator(batch_size=len(denv),seed=i)
        sim.use_same_registers_as(cir)
        for word,data in [(den,denv),(val,num),(mask,ms)]:
            sim.write_across_shots(word,bit_matrix(data,12))
        wires=km.array([km.q(j) for j in range(cir.num_qubits)])
        before=sim.read_across_shots(wires).copy()
        sim.do(cir)
        assert np.array_equal(before,sim.read_across_shots(wires))
        ph=np.array([bool((int(m)&(f.mul(f.invert(j),int(v)) if j else 0)).bit_count()%2) for j,(v,m) in enumerate(zip(num,ms))])
        errors+=int((ph^sim.read_phase_flipped_across_shots().reshape(-1)).sum());trials+=len(denv)
    assert not errors
    return dict(name='scalar_phase_only',bits=12,trials=trials,phase_errors=errors,value_scratch_errors=0,static_T=86,helpers=cir.num_qubits-24)

def check(mode):
    b=km.CircuitBuilder()
    s=b.create_quantum_register(24,'s')
    y=b.create_quantum_register(24,'y')
    rec=A.emit_prefix(b,s,y)
    if mode=='phase_only':
        class Tight:
            force_tight=True
            def __getattr__(self,key):return getattr(b,key)
        stream(Tight(),s,[(y,rec.old_target_mask)])
        A.free_product_mask(b,rec)
    elif mode=='standard':A.emit_closing(b,s,y,rec)
    elif mode=='retained':retained(b,s,y,rec)
    elif mode=='norm_preserved':npclose.emit_closing(A,b,s,y,rec)
    assert rec.closed and b.num_allocated_qubits==48
    cir=b.finish_circuit()
    st=int(cir.operation_statistics().num_toffoli_like)-99
    assert st==dict(phase_only=220,standard=360,retained=339,norm_preserved=340)[mode],(mode,st)
    N=8192;pe=ve=0
    for k in range(3):
        rng=np.random.default_rng(85410+k)
        den,old=rng.integers(1<<24,size=(2,N),dtype=np.int64)
        den[den==0]=1
        den[:25]=[0]+[1<<i for i in range(24)]
        old[0]=0
        sim=km.Simulator(batch_size=N,seed=2800+k)
        sim.use_same_registers_as(cir)
        sim.write_across_shots(s,bit_matrix(den,24))
        sim.write_across_shots(y,bit_matrix(old,24))
        sim.do(cir)
        assert np.array_equal(sim.read_across_shots(s),bit_matrix(den,24))
        assert not sim.read_across_shots([km.q(i) for i in range(48,cir.num_qubits)]).any()
        got=sim.read_across_shots(y)
        vv=int((got^bit_matrix(old,24)).any(axis=0).sum());ve+=vv
        if mode=='phase_only':
            unchanged=np.array([A.mul24(int(a),int(u)) for a,u in zip(den,old)],dtype=np.int64)
            assert np.array_equal(got,bit_matrix(unchanged,24))
        pe+=int(sim.read_phase_flipped_across_shots().sum())
    assert pe==0 and bool(ve)==(mode=='phase_only')
    return dict(name=mode,bits=24,trials=3*N,phase_errors_all_lanes=pe,value_errors=ve,scratch_errors=0,static_T=st,helpers=cir.num_qubits-48,decoder_peak=865+cir.num_qubits-48)
def geometry_test():
    # y = p*d at alpha. The two consecutive divisors can be different even at one root.
    # Choose the next polynomial N=1 and D=1+theta, realized by D=q*0+P_next*N.
    theta=4096
    D=1^theta; p=theta; y=A.mul24(p,D)
    assert A.mul24(y,A.inverse24(D))==p
    assert A.mul24(y,A.inverse24(1))!=p
    # Compare every possible GF4096 rescaling on this explicit phase-equal pair.
    u=3; h=1; v=A.mul24(u,h); m=1
    assert ((v&m).bit_count()^(h&m).bit_count())&1==0 and v!=h
    assert not any(A.mul24(g,y)==p for g in range(1,4096))
    return dict(extension_generator=theta,source=D,head=p,residue=y,adjacent_denominators=[D,1],
                nonzero_base_field_scales=4095,successful_scales=0,equal_phase=dict(mask=m,source=u,head=h,residue=v),
                separate_12bit_inverse_static=2*59,batch_12bit_lowering_static=59+3*42)
if __name__=='__main__':
    data=[half_phase()]
    print(data[0],flush=True)
    for mode in ('phase_only','norm_preserved','standard','retained'):
        d=check(mode);print(d,flush=True);data.append(d)
    report=dict(experiments=data,examples=geometry_test())
    (ROOT/'receipts/head_experiments.json').write_text(json.dumps(report,indent=2)+'\n')
