# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
# Uses Syed Asad Ali's Apache-2.0 paired_phase62 primitives; new arbitrary-target batching.
"""Pay sum_j <mask_j, target_j / factor> with one variable-numerator quotient phase.
Classical first-nonzero-mask selection borrows one target reversibly as the numerator.
The factor, all targets and masks are restored. Zero masks take the identity branch.
"""
from paired_phase62 import classical_word,classical_inverse,classical_scale,trace_columns
from quantum_reciprocal import xor_linear
from tower_inverse import xor_product
from quotient_phase62 import phase_inverse_trace_twelve

def emit(builder,factor,targets,inverse_mask=None):
    from paired_phase62 import classical_word,classical_inverse,classical_scale,trace_columns
    from quantum_reciprocal import xor_linear
    from tower_inverse import xor_product
    from quotient_phase62 import phase_inverse_trace_twelve
    assert len(targets)>=1 and len(factor)==12
    polynomial,_=trace_columns()
    words=[];mus=[]
    for word,mask in targets:
        assert len(word)==len(mask)==12
        words.append(word)
        mu=classical_word(builder)
        xor_linear(builder,mask,mu,polynomial)
        mus.append(mu)
    extra=None
    if inverse_mask is not None:
        extra=classical_word(builder)
        xor_linear(builder,inverse_mask,extra,polynomial)
    seen=classical_word(builder,1)
    picks=[]
    for i,mu in enumerate(mus):
        has=classical_word(builder,1)
        builder.bit_store(has[0],True,control=mu)
        pick=classical_word(builder,1)
        builder.x(seen)
        builder.push_condition(has[0]);builder.push_condition(seen[0])
        builder.bit_store(pick[0],True)
        builder.pop_condition();builder.pop_condition();builder.x(seen)
        builder.cx(pick,seen)
        builder.free(has);picks.append(pick)
    def exchange(j):
        builder.push_condition(picks[j][0])
        builder.swap(words[0],words[j])
        builder.swap(mus[0],mus[j])
        builder.pop_condition()
    for j in range(1,len(words)):exchange(j)
    builder.push_condition(seen[0])
    x=words[0]
    reciprocal,owned=classical_inverse(builder,mus[0])
    classical_scale(builder,x,mus[0],reciprocal)
    for j in range(1,len(words)):xor_product(builder,words[j],mus[j],x)
    if extra is not None:builder.cx(extra,x)
    phase_inverse_trace_twelve(builder,factor,x)
    if extra is not None:builder.cx(extra,x)
    for j in reversed(range(1,len(words))):xor_product(builder,words[j],mus[j],x)
    classical_scale(builder,x,reciprocal,mus[0])
    for word in owned:builder.free(word)
    builder.pop_condition()
    for j in reversed(range(1,len(words))):exchange(j)
    for word in picks+mus:builder.free(word)
    if extra is not None:
        from phase_inverse12 import phase_inverse_twelve_polynomial
        builder.x(seen);builder.push_condition(seen[0])
        phase_inverse_twelve_polynomial(builder,factor,inverse_mask)
        builder.pop_condition();builder.free(extra);builder.free(inverse_mask)
    builder.free(seen)

