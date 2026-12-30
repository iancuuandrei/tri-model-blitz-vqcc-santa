# SPDX-License-Identifier: Apache-2.0
"""Settle first-pass source measurements when the same quotients reappear after the scan."""


def install(scope):
    arithmetic=scope['O']
    products=arithmetic.A
    km=scope['km']

    def consume_division(b,source,target,record):
        assert not record.closed and record.source==tuple(source) and record.target==tuple(target)
        b.cz(record.old_target_mask,target)
        b.free(record.old_target_mask)
        b.cx(source[12:],source[:12])
        masks=km.array([*record.adjoint_masks[0],*record.adjoint_masks[1]])
        scope['phase_product'](b,source,target,masks,products.tensor24(2048))
        b.cx(source[12:],source[:12])
        for mask in record.adjoint_masks:
            b.free(mask)
        record.closed=True

    def source_return(b,source,target,record):
        new=products.emit_prefix(b,source,target,2048)
        consume_division(b,source,target,record)
        return (new,record.inverse_norm_mask)

    def source_reentry(b,source,target,pending):
        previous,old_inverse=pending
        old=arithmetic._adjoint_consume(b,source,target,2048)
        inverse=arithmetic._inverse_norm(b,source,2048)
        assert old_inverse is not None
        b.cz(old_inverse,inverse)
        b.free(old_inverse)
        halves=arithmetic._consume_halves(b,inverse,target)
        products.repay_product_input(b,target,previous)
        mask=b.alloc_bits(12)
        b.hmr(inverse,mask)
        b.free(inverse)
        return arithmetic.DivisionRecord(id(b),tuple(source),tuple(target),old,halves,mask,2048)

    def source_to_payloads(b,source,target,record,words):
        previous=products.emit_prefix(b,source,target,2048)
        old=[arithmetic._adjoint_consume(b,source,w,2048) for w in words]
        inverse=arithmetic._inverse_norm(b,source,2048)
        halves=[arithmetic._consume_halves(b,inverse,w) for w in words]
        consume_division(b,source,target,record)
        assert record.inverse_norm_mask is not None
        b.cz(record.inverse_norm_mask,inverse)
        b.free(record.inverse_norm_mask)
        mask=b.alloc_bits(12)
        b.hmr(inverse,mask)
        b.free(inverse)
        debts=[arithmetic.DivisionRecord(id(b),tuple(source),tuple(w),o,h,mask if j==0 else None,2048)
               for j,(w,o,h) in enumerate(zip(words,old,halves))]
        return previous,debts

    scope.update(source_return=source_return,source_reentry=source_reentry,source_to_payloads=source_to_payloads)
