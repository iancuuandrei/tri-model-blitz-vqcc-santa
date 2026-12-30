# SPDX-License-Identifier: Apache-2.0
"""Repay both terminal selector zero tests on the same two restored ripple heads."""
from collections import defaultdict
from contextlib import contextmanager
import kickmix as km

debts=defaultdict(list)


@contextmanager
def selected(builder,tail,heads,N,D,slot):
    witnesses=[]
    for loc in (slot+1,slot+3):
        z=builder.alloc_qubits(1)[0]
        word=heads[loc]
        if builder.num_allocated_qubits+22<=889:
            tail.zero_xor(builder,word,z)
        else:
            halves=builder.alloc_qubits(2)
            for part,flag in zip((word[:12],word[12:]),halves):tail.zero_xor(builder,part,flag)
            builder.ccx(halves[0],halves[1],z)
            for part,flag in zip((word[:12],word[12:]),halves):tail.erase_zero_flag(builder,part,flag)
            builder.free(halves)
        witnesses.append(z)
    first,last=witnesses
    builder.x(last)
    positive=builder.alloc_qubits(1)[0]
    builder.init_and(first,last,positive)
    yield positive
    builder.del_and(first,last,positive)
    builder.free(km.array([positive]))
    builder.x(last)
    for loc,z in zip((slot+1,slot+3),witnesses):
        mask=builder.alloc_bits(1)
        builder.hmr(km.array([z]),mask)
        builder.free(km.array([z]))
        debts[loc].append(mask)


def pay(builder,loc,witness):
    for mask in debts.pop(loc,[]):
        builder.cz(mask[0],witness)
        builder.free(mask)


def patch(source):
    witness='        Tail.zero_xor(b, heads[sl + 1], z)'
    assert source.count(witness)==1
    return source.replace(witness,witness+'\n        import ripple_mask_handoff as _rm;_rm.pay(b,sl+1,z)')
