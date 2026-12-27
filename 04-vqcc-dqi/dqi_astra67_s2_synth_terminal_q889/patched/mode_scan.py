# SPDX-License-Identifier: Apache-2.0
"""Exact maximum occupancy over all 4096 labels of the one-parameter mask gauge.

A separate copy is sorted, never the active mask. All instructions are classical.
No random testing, hash, sampling, or data-dependent code generation is used.
"""
from functools import lru_cache

def merges(start,n,s):
    step=s*2
    if step<n:
        yield from merges(start,n,step)
        yield from merges(start+s,n,step)
        yield from ((j,j+s) for j in range(start+s,start+n-s,step))
    else:yield start,start+s

def network(n):
    def rec(start,length):
        if length>1:
            yield from rec(start,length//2)
            yield from rec(start+length//2,length//2)
            yield from merges(start,length,1)
    # Sentinels are +infinity, so every omitted comparator is the identity.
    for i,j in rec(0,1<<(n-1).bit_length()):
        if j<n:yield i,j

def select(builder, normalized_words, *,stage=lambda _:None):
    width=12
    n=len(normalized_words)+1
    assert 1<n<4096 and all(len(w)==width for w in normalized_words)
    start=builder.num_allocated_qubits
    cx,put=builder.cx,builder.bit_store
    push,pop=builder.push_condition,builder.pop_condition
    scratch=builder.alloc_bits(width*n)
    words=[tuple(scratch[i:i+width]) for i in range(0,n*width,width)]
    put(scratch,False)
    for w,q in zip(normalized_words,words[1:],strict=True):
        for a,b in zip(w,q):cx(a,b)
    # Position zero is the virtual pivot. Zero is also the first tie winner.
    work=builder.alloc_bits(3*width+2)
    put(work,False)
    gt,neq=work[-2:]
    run,best,carry=work[:width],work[width:2*width],work[2*width:3*width]
    label=builder.alloc_bits(width)
    put(label,False)
    def greater(a,b):
        # On the highest differing bit, gt=a_bit. On equal bits it holds.
        put(gt,False)
        for u,v in zip(a,b):
            cx(u,v)
            cx(u,gt)
            put(gt,False,control=v)
            cx(u,gt)
            cx(u,v)
    count=0
    for i,j in network(n):
        a,b=words[i],words[j]
        # Keep a XOR b in b until after the conditional exchange.
        put(gt,False)
        for u,v in zip(a,b):
            cx(u,v)
            cx(u,gt)
            put(gt,False,control=v)
            cx(u,gt)
        push(gt)
        for u,v in zip(a,b):cx(v,u)
        pop()
        for u,v in zip(a,b):cx(u,v)
        count+=1
    stage(dict(stage='sorted_gauge',comparators=count))
    for j,w in enumerate(words):
        if j:
            put(neq,False)
            for u,v in zip(words[j-1],w):
                cx(u,v)
                put(neq,True,control=v)
                cx(u,v)
            push(neq)
            put(run,False)
            pop()
        put(carry[0],True)
        for k in range(width):
            if k+1<width:
                put(carry[k+1],False)
                push(carry[k])
                cx(run[k],carry[k+1])
                pop()
            cx(carry[k],run[k])
        greater(run,best)
        push(gt)
        put(best,False)
        put(label,False)
        for i in range(width):cx(run[i],best[i]);cx(w[i],label[i])
        pop()
    put(scratch,False)
    put(work,False)
    builder.free(scratch)
    builder.free(work)
    assert builder.num_allocated_qubits==start
    return label,dict(method='exact full mode, odd-even merge',candidate_count=4096,
                      comparators=count,static_T=0,additional_qubits=0,cap=n)

def install(adaptive):
    adaptive.LABEL_BITS=12
    adaptive.LABELS=4096
    adaptive.select_capped64=select

