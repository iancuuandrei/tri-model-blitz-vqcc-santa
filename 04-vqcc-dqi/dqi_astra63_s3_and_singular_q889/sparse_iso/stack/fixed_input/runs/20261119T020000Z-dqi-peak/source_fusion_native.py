# SPDX-License-Identifier: Apache-2.0
"""Consume two genuine GF(2^24) raw syndrome words at the initial Wronskian boundary."""
import kickmix as km
from field_tensor import accumulate_product
from quantum_reciprocal import xor_linear
from source_fusion166 import fusion


def prefix(arithmetic,builder,unit,raw_value,raw_derivative,node,negative=False):
    terms,shear=fusion(node,True)
    # Undo the shear on the original derivative before measuring it. Its retained
    # mask still applies to the raw syndrome at the original return payment.
    scratch=builder.alloc_qubits(24)
    xor_linear(builder,raw_value,raw_derivative,shear)
    arithmetic.product(builder,unit,raw_derivative,scratch)
    if not negative:xor_linear(builder,raw_value,raw_derivative,shear)
    builder.swap(raw_derivative,scratch)
    old_derivative=builder.alloc_bits(24)
    builder.hmr(scratch,old_derivative)
    accumulate_product(builder,unit,raw_value,km.array([*scratch,*raw_derivative]),terms)
    builder.swap(raw_value,scratch)
    old_value=builder.alloc_bits(24)
    builder.hmr(scratch,old_value)
    builder.free(scratch)
    return arithmetic.make_record(builder,old_value),arithmetic.make_record(builder,old_derivative)


def patch(source,negative=False):
    start="                rec['in1'][a] = A.emit_prefix(b, carry, W1)\n                rec['in2'][a] = A.emit_prefix(b, carry, W2)"
    assert source.count(start)==1
    lines="                if a>=7:\n                    from source_fusion_native import prefix as fused_source\n                    rec['in1'][a],rec['in2'][a]=fused_source(A,b,carry,W1,W2,a,"+str(negative)+" and a==7)\n                else:\n"+'\n'.join('    '+line for line in start.splitlines())
    source=source.replace(start,lines)
    old="            self.single(words, a, W1, W2, carry)\n"
    # The parent adds this initial gauge immediately before 'self.single' when
    # it materializes aligned_native.patch. Move just this call onto a unique
    # conditional so the fused prefix supplies it and the true return keeps it.
    line=next(line for line in source.splitlines() if line.strip().endswith('aligned.update(self,W1,W2,carry,a,True)'))
    assert source.count(line+'\n'+old)==1
    source = source.replace(line+'\n'+old,old)
    import polarized_gf16_kernels as _w3
    return _w3.patch_prefix_source(source)
