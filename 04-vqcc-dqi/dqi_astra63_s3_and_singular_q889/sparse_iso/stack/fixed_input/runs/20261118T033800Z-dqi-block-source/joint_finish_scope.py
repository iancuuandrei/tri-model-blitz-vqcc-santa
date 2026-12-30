# SPDX-License-Identifier: Apache-2.0
"""Shared inverse-mask correction for final Hermite cells and scalar quotient consumers."""
from pathlib import Path
import fusion_hook
from tower_inverse import quadratic_basis


def install(V,CE,out):
    original=fusion_hook.arithmetic_scope
    counts={}
    def advanced(V):
        s=original(V);lin=s['apply_inplace_linear'];keep=s['mul_keep'];ph=s['phase_product'];ker=s['kernel'](12);basis=quadratic_basis(12);O=V.P.DirectArithmetic;old=s['scalar_div']
        def reciprocal(b,source,fn):
            inv=b.alloc_qubits(12);b.cx(source,inv);masks=O.A.Prior.inverse_twelve_deferred(b,inv);lin(b,source,basis['to_tower'])
            for w,m in zip((source[:6],source[6:]),masks):b.cz(w,m);b.free(m)
            lin(b,source,basis['from_tower']);result=fn(inv);m=b.alloc_bits(12);b.hmr(inv,m);b.free(inv);O.A.Phase12.phase_inverse_twelve_polynomial(b,source,m);b.free(m);return result
        def scalar(b,source,targets,reverse=False,debt=None):
            key=(b.num_allocated_qubits,len(targets),reverse);counts[key]=counts.get(key,0)+1
            if b.num_allocated_qubits+24>889:return old(b,source,targets,reverse,debt)
            if not reverse:return reciprocal(b,source,lambda inv:[keep(b,inv,w)for w in targets])
            masks=[keep(b,source,w)for w in targets]
            for w,m in zip(targets,debt):b.cz(w,m);b.free(m)
            def settle(inv):
                for w,m in zip(targets,masks):ph(b,inv,w,m,ker);b.free(m)
            reciprocal(b,source,settle)
        s['scalar_div']=scalar
        code=Path(__file__).with_name('emit_finish_member.py').read_text();func=code[code.index('def final_cells'):code.index('\ndef finish_map')];a='du=multi_div(b,sw,[uw]);pay_division(b,sw,[uw],du);';assert a in func;func=func.replace(a,'du=multi_div(b,sw,[uw]);');a='dv=multi_div(b,sw,[vw]);pay_division(b,sw,[vw],dv);';assert a in func;func=func.replace(a,"dv=multi_div(b,sw,[vw]);b.cx(dv[0].inverse_norm_mask,du[0].inverse_norm_mask);b.free(dv[0].inverse_norm_mask);dv[0].inverse_norm_mask=None;pay_division(b,sw,[uw,vw],du+dv);");exec(compile(func,'<shared final reciprocal masks>','exec'),s);return s
    fusion_hook.arithmetic_scope=advanced;fusion_hook.install(V,CE,out)
    import atexit,json
    def report():(out/'joint_finish_scope.json').write_text(json.dumps([dict(active=a,targets=l,reverse=r,number=c)for (a,l,r),c in counts.items()],indent=2)+'\n')
    atexit.register(report)
