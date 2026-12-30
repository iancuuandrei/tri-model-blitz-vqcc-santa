# SPDX-License-Identifier: Apache-2.0
"""Measure retained held stages and selectively substitute one converter-owned operation."""
from functools import wraps
from pathlib import Path


def wrap(owner,name,label):
    original=owner[name]
    @wraps(original)
    def counted(b,*args,**kwargs):
        with b.mark('held/'+label):
            return original(b,*args,**kwargs)
    owner[name]=counted


def install(V,CE,out,base='joint',profile=True,variant='default'):
    import fusion_hook
    import joint_finish_scope
    original_install=fusion_hook.install
    def advanced(v,ce,target):
        oldscope=fusion_hook.arithmetic_scope
        def scope(v):
            own=oldscope(v)
            if variant!='default':
                from held_phase_splice import change
                change(own,variant)
            if profile:
                for name in ('finish_map','final_cells','fwalk','centre_fused','with_normalized_head',
                             'update_residues','xform','multi_div','restore_divide','scalar_div',
                             'top_trace','qi_component'):
                    wrap(own,name,name)
            return own
        fusion_hook.arithmetic_scope=scope
        original_install(v,ce,target)
    fusion_hook.install=advanced
    if base=='joint':joint_finish_scope.install(V,CE,out)
    else:advanced(V,CE,out)
    if profile:
        for mod,names in ((V,('emit_key_prefix','emit_key_closing')),
                          (V.Adaptive,('open_gauge','close_gauge','emit_scan'))):
            for name in names:wrap(vars(mod),name,name)
