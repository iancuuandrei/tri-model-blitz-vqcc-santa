# SPDX-License-Identifier: Apache-2.0
"""Virtualize an affine low position to free an extra carry wire."""
from core import ONE

def parity(c,T,target,mask):
    if mask>>12:c.x(target)
    for j,w in enumerate(T):
        if mask>>j&1:c.cx(w,target)

def pivot_for(p,word,cin):
    # Find a direction v on which the old guard changes and every
    # operand stays fixed. Enumerating this 12-bit space is inexpensive.
    if p&4095:
        for v in range(1,4096):
            if (v&p).bit_count()%2 and not any((v&w).bit_count()%2 for w in [cin]+word):
                return v
    return 0

def accumulate(c,T,L,rows,correct,packed_row,config):
    guard,slot=L[:2]
    c.free_([guard,slot])
    # Initially the two discarded fractional positions are empty. Schedule
    # upper-only and then second-position rows to use both free wires.
    for word,carry in rows:
        if not (word[0] or word[1]):packed_row(c,T,L,word,carry)
    c.reclaim([slot])
    for word,carry in rows:
        if not word[0] and word[1]:packed_row(c,T,L,word,carry)
    todo=[z for z in rows if z[0][0]]
    word,carry=next(z for z in todo if z[1]==0)
    todo.remove((word,carry))
    last=word
    p=4096
    while todo:
        # Plan each basis jointly with the next parity. Avoid consuming a
        # row whose affine operand span would force a materialized guard.
        options=[]
        for i,(word,cin) in enumerate(todo):
            v=pivot_for(p,word,cin)
            p2=p^word[0]^cin
            nxt=sum(bool(pivot_for(p2,w,k)) for j,(w,k) in enumerate(todo) if j!=i)
            options.append((int(v!=0),nxt,-v.bit_count(),-i,v))
        _,_,_,ii,v=max(options)
        word,cin=todo.pop(-ii)
        if not v:
            tmp=c.alloc()[0]
            parity(c,T,tmp,p)
            packed_row(c,T,[tmp]+L[1:],word,cin)
            parity(c,T,tmp,p^word[0]^cin)
            c.free_([tmp])
        else:
            j=((p&v)&-(p&v)).bit_length()-1
            q=T[j]
            i0=len(c.ops)
            for i,t in enumerate(T):
                if i!=j and v>>i&1:c.cx(q,t)
            parity(c,T,q,p^(1<<j))
            undo=c.mirror(c.ops[i0:])
            mask=~(1<<j)
            packed_row(c,T,[q]+L[1:],[w&mask for w in word],cin&mask)
            parity(c,T,q,(word[0]^cin)&mask)
            c.ops.extend(undo)
        p^=word[0]^cin
    c.reclaim([guard])
    # p - a - g = (1-g) - a - (1-p). This inserts the sole
    # nonlinear rounding decision only in the final column-zero row.
    c.x(guard)
    correct(c,T,guard,c.ccx,config)
    packed_row(c,T,L,last,p^4096)
