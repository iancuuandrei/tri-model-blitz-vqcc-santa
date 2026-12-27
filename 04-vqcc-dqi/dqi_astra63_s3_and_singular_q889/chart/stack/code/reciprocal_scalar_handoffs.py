# SPDX-License-Identifier: Apache-2.0
"""Repay five measured scalar inverse masks when the original source restores their values."""
import json


def install(V,out,negative=False,trace=False,only_unconditional=False):
    op=V.P.DirectArithmetic
    phase=op.Phase12.phase_inverse_twelve_polynomial
    inverse=op.A.Prior.inverse_twelve_deferred
    # The fixed source operands are the pair of terminal units, the outer lead,
    # and the final scalar divisor in the occupied 17-degree two-payload map.
    origin={1:840,2:816,3:12,4:48,13:12}
    at_inverse_argument={32:2,33:1}
    at_reciprocal_return={76:3,93:4,110:13}
    if only_unconditional:
        # Both terminal call sites execute inside conditional branches. The
        # corresponding mask can be repaid only under its original condition.
        origin={j:q for j,q in origin.items() if j in (3,4,13)}
        at_inverse_argument={}
    waiting={};charges=[];nphase=2;ninverse=0
    markers=[]
    def mark(b,action,j,word,mask):
        if trace:
            b.info_tag(f'@handoff:{len(markers)}')
            markers.append(dict(action=action,j=j,source=[q.id for q in word],mask=[m.id for m in mask]))

    def pay(b,j,word):
        mask=waiting.pop(j)
        mark(b,'pay',j,word,mask)
        if not (negative and j==(3 if only_unconditional else 1)):b.cz(mask,word)
        b.free(mask)
        charges.append(j)

    def deferred_phase(b,source,mask):
        nonlocal nphase
        nphase+=1
        if nphase in at_inverse_argument:
            j=at_inverse_argument[nphase]
            assert [q.id for q in source]==list(range(origin[j],origin[j]+12))
            pay(b,j,source)
        if nphase in origin:
            assert [q.id for q in source]==list(range(origin[nphase],origin[nphase]+12))
            saved=b.alloc_bits(12);b.bit_store(saved,False);b.cx(mask,saved)
            waiting[nphase]=saved
            mark(b,'measure',nphase,source,saved)
        else:phase(b,source,mask)

    def live_inverse(b,word):
        nonlocal ninverse
        ninverse+=1;j=ninverse
        result=inverse(b,word)
        if j in at_reciprocal_return:pay(b,at_reciprocal_return[j],word)
        return result

    op.Phase12.phase_inverse_twelve_polynomial=deferred_phase
    op.A.Prior.inverse_twelve_deferred=live_inverse
    def verify():
        (out/'reciprocal_handoff_counts.json').write_text(json.dumps(dict(phase_calls=nphase,inverse_calls=ninverse,paid=charges,waiting=list(waiting)),indent=1)+'\n')
        assert not waiting and sorted(charges)==sorted(origin)
        assert (nphase,ninverse)==(49,158)
        if trace:(out/'handoff_trace.json').write_text(json.dumps(markers,indent=2)+'\n')
        (out/'scalar_handoffs.json').write_text(json.dumps(dict(repaid=charges,origin=origin,phase_calls=nphase,
                    inverse_calls=ninverse,negative=negative,only_unconditional=only_unconditional),indent=2)+'\n')
    return verify
