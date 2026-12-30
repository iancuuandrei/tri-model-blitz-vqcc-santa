# SPDX-License-Identifier: Apache-2.0
"""Normalize the original extractor natively while storing the reciprocal pivot across each node."""
from dataclasses import dataclass


@dataclass
class ReciprocalHeads:
    old_source: object
    old_first: object
    old_second: object


def forward(O,b,u,t1,t2):
    A=O.A
    rec=ReciprocalHeads(A.inverse_deferred(b,u),A.emit_prefix(b,u,t1),A.emit_prefix(b,u,t2))
    return rec,None


phase_payment=None


def reverse(O,b,u,targets,next_words,next_records,negative=False):
    A=O.A
    first,tok=targets[0];second,_=targets[1]
    restored=A.inverse_deferred(b,u)
    A.repay_source_masks(b,u,tok.old_source)
    ws=[first,second,*next_words]
    masks=[tok.old_first,tok.old_second,*next_records]
    new=[A.emit_prefix(b,u,w) for w in ws]
    for w,rec in zip(ws,masks):
        A.repay_product_input(b,w,rec)
    debt=[(w,r.old_target_mask) for w,r in zip(ws,new)]
    if negative:debt=debt[:-1]
    settle=phase_payment or A.phase_affine_quotient
    settle(b,u,debt,A.source_mask(restored))
    A.free_source_masks(b,restored)
    for r in new:A.free_product_mask(b,r)


def install(CE,cut=15,negative=False):
    """Change 1..cut, leaving the final ordinary end-pivot intact when cut<16."""
    import inspect
    original_f=CE.Ext.prefix
    original_r=CE.Ext.closing
    f=inspect.getsource(original_f)
    r=inspect.getsource(original_r)
    import textwrap
    f=textwrap.dedent(f).replace('divide_two(self.Original, b, W1, carry, W2)',
        '(flip_in if a<=flip_cut else divide_two)(self.Original, b, W1, carry, W2)')
    r=textwrap.dedent(r).replace('restore_multi(self.Original, b, W1,',
        '(flip_out if a<=flip_cut else restore_multi)(self.Original, b, W1,')
    assert 'flip_in' in f and 'flip_out' in r
    env=dict(original_f.__globals__,flip_cut=cut,flip_in=forward,flip_out=lambda *args:reverse(*args,negative=negative))
    exec(compile(f+'\n'+r,'<reciprocal carry source>','exec'),env)
    CE.Ext.prefix=env['prefix']
    CE.Ext.closing=env['closing']
