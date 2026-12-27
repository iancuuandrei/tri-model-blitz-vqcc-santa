# SPDX-License-Identifier: Apache-2.0
"""Diagnostic source hooks. No changed operations or control flow in the arithmetic."""
from functools import wraps
import inspect
def install(V, CE, inst, b):
    stage=lambda:b.stages[-1]['stage']
    def mark(name,*ws):
        b.info_tag('probe/'+stage()+'/'+name+'/'+'/'.join(','.join(str(q.id)for q in w)for w in ws))
    def hook(ns,k,indices,tag=None):
        fn=ns[k]
        @wraps(fn)
        def run(*a,**kw):
            label=tag or k
            w=[a[j] for j in indices]
            mark('in_'+label,*w)
            ans=fn(*a,**kw)
            mark('out_'+label,*w)
            return ans
        ns[k]=run
    O=V.P.DirectArithmetic
    A=O.A
    for k,i in [('inverse_deferred',[1]),('inverse_closed',[1]),('emit_prefix',[1,2]),('emit_closing',[1,2])]:
        hook(vars(A),k,i)
    hook(vars(O),'_adjoint_consume',[1,2])
    hook(vars(CE.flip_payment),'forward',[2,3,4])
    hook(vars(CE.flip_payment),'reverse',[2])
    import polarized_gf16_kernels as wave
    hook(vars(wave),'gf24_inverse_deferred_169',[2])
    hook(vars(wave),'gf24_inverse_closed_231',[2])
    import endnode as EN
    for at,pass_obj in [('zero',inst['prefix'].__closure__),('none',None)]:pass
    old=EN.Pass.forward
    def forward(self,b,h,n,d,e):
        v=old(self,b,h,n,d,e)
        mark('pass'+str(self.at_zero),*v)
        return v
    EN.Pass.forward=forward
    import converter as cv,fused_cell
    hook(vars(cv),'reverse_pair',[2,3,4,5])
    hook(vars(fused_cell),'reverse_pair_fused0',[2,3,4,5])
    native=inspect.getclosurevars(V.emit).nonlocals['native']
    f=inspect.getclosurevars(native).nonlocals['run'].__globals__
    hook(f,'scalar_div',[1])
    hook(f,'jet_prefix',[1,2,3,4])
    hook(f,'multi_div',[1])
    hook(f,'restore_divide',[1])
    hook(f,'source_reentry',[1,2])
    hook(f,'source_to_payloads',[1,2])
    fn=V.P.Synthesis.emit_prefix
    def syn(b,N,D,P,i,**kw):
        mark('p_'+str(i),f['flat'](P))
        return fn(b,N,D,P,i,**kw)
    V.P.Synthesis.emit_prefix=syn
    close=V.P.Synthesis.emit_closing
    def ret(b,N,D,P,rec):
        ans=close(b,N,D,P,rec)
        mark('p_'+str(rec.node_index),f['flat'](P))
        return ans
    V.P.Synthesis.emit_closing=ret
    native_k=V.emit_key_prefix
    def key(*a,**kw):
        result=native_k(*a,**kw)
        mark('key',f['flat'](result['D']),f['flat'](result['N']))
        return result
    V.emit_key_prefix=key
    oldret=V.emit_key_closing
    def keyret(b,key,**kw):
        mark('key',f['flat'](key['D']),f['flat'](key['N']))
        return oldret(b,key,**kw)
    V.emit_key_closing=keyret
