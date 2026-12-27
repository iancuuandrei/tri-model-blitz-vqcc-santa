# SPDX-License-Identifier: Apache-2.0
"""Isolated S1 source bindings. No binary generation or verifier dependencies."""
import os,sys,inspect,textwrap,types,time,json,random
from pathlib import Path
from types import SimpleNamespace as NS
from functools import cache
from collections import Counter
import numpy as np
from logic import *
import logic
sys.modules['kickmix']=logic
W=Path(__file__).resolve().parent
parent_run=len(sys.argv)>1 and sys.argv[-1]=='parent'
G=W/('original' if parent_run else 'generator')
S=G/'stack'
U=S/'conf_build/dqi_source/src/controller_work'
R=S/'fixed_input/runs'
sys.path[:0]=[str(p) for p in (G,S/'code',U/'after_c5/integration_v3',U/'after_v3/integration_v7',R/'20261119T020200Z-return-payments',R/'20261119T020000Z-dqi-peak')]
import integration_paths,v7_paths
v7_paths.enable_new_sources()
import gf24_nested_norm as A, nested_norm_inverse as nn
import direct_carry_arithmetic as O,rolling_tail_deferred as tail
import quotient_phase84_mask_guard as Phase
import last_return_retained_norm as Last
O.A=A
O.Prior=nn
A.inverse_closed=Phase.inverse_closed
P=NS(Arithmetic=A,DirectArithmetic=O,Extractor=NS(Arithmetic=Last),Tail=tail)
V=NS(P=P,Phase=Phase,Last=Last,emit_key_prefix=None,emit_key_closing=None)
import rank_one_endpoint as endpoint
endpoint.install()
import confluent_ext as ce
import polarized_gf16_kernels as pk
ce._divide_two_fused16=pk.divide_two_fused_chart16
ce._w3_pre=pk
import extract_factor_order
extract_factor_order.bind(ce,W)
import source_fusion_native as sf
src=textwrap.dedent(sf.patch(inspect.getsource(ce.Ext.prefix),False))
if not parent_run:
    import s1_dual
    src=s1_dual.prefix_source(src)
exec(compile(src,'<prefix55>','exec'),ce.__dict__)
ce.Ext.prefix=ce.prefix
ext=ce.Ext(V)
inst={'ext':ext}
import stack_core,phase6,return_pass,inverse20,quotient_phase62,phase17_component
orig=nn.inverse_twelve_deferred
def deferred(builder,source):
    if builder.num_allocated_qubits+18<=889:
        return stack_core.neon.inverse_twelve_deferred_61(builder,source)
    if builder.num_allocated_qubits+13==889:
        from lift64 import inverse12
        return inverse12(builder,source)
    return orig(builder,source)
nn.inverse_twelve_deferred=deferred
stack_core.install_returns(V,ce)
phase6.install(V)
quotient_phase62.phase_trace_quotient_six=phase17_component.phase_trace_quotient_six
pk.install_extractor_hooks(ce)
pk.install_hoist_block4_opt_and_pa(V,ce,inst,pk.counts)
return_pass.install(V,ce,inst,None)
inverse20.install()
def profile(builder):
    b=builder
    S=[b.alloc_qubits(12) for i in range(70)]
    heads=[S[2*j]+S[2*j+1] for j in range(33)]
    ext._pa_raw=(S[66],S[67])
    def stage(name):
        print(name,b.T,b.num_allocated_qubits,b.peak,b.cb,flush=True)
    rec=ext.prefix(b,heads,None,stage=stage)
    carry=rec['_wide_carry']
    g=tail.gauge_prefix(b,carry)
    stage('gauge_prefix')
    tail.gauge_return(b,carry,g)
    stage('gauge_return')
    E=b.alloc_qubits(1)[0]
    b.free(rec.pop('mE31'))
    rec['E']=E
    rec['mz']=b.alloc_bits(1)
    rec['rz']={s:b.alloc_bits(1) for s in range(16,31,2)}
    ext.closing(b,heads,carry,rec,stage=stage)
    print(b.T,b.peak,b.cb)
if __name__=='__main__':profile(Builder())
