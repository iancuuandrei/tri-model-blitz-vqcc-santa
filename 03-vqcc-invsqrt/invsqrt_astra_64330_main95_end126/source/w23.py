# SPDX-License-Identifier: Apache-2.0
"""Leading digit using reversible shears and a majority on operand lines."""
from core import ONE

def digit(c, ins, out):
    a,b,d,e,f,g=ins
    assert len(c.free)>=1
    dual=len(c.free)>=2
    # p=(b+g)(d+g), q=(e+g)(f+g). The outer product is
    # (a+b+e+f+g+p)(d+p+q+(b+p+q)(d+e+g+p+q)).
    start=len(c.ops)
    c.cx(g,b);c.cx(g,d)
    p=c.and_compute(b,d)
    c.cx(g,b);c.cx(g,d)
    if dual:
        c.cx(g,e);c.cx(g,f)
        q=c.and_compute(e,f)
        c.cx(g,e);c.cx(g,f)
        c.cx(q,p)
        c.xor(out,ONE,a,b,d,g,q)
    else:
        # Conjugate q onto the direction (a,b,d), leaving both factors
        # of q invariant. Their result is available as a basis change.
        c.cx(g,e);c.cx(g,f)
        c.cx(b,a);c.cx(b,d);c.ccx(e,f,b);c.cx(b,a);c.cx(b,d)
        c.cx(g,e);c.cx(g,f)
        c.xor(out,ONE,a,b,d,g)
    # Keep the outer left factor in a. The next product can then
    # be written in place on p after moving its factors to b and e.
    c.xor(a,b,e,f,g,p,q if dual else None)
    c.cx(p,b)
    c.xor(e,d,g,p)
    c.ccx(b,e,p)
    c.cx(p,d)
    undo=c.mirror([x for x in c.ops[start:] if not (x[0] in ('CX','X') and x[-2]==out)])
    c.ccx(a,d,out)
    c.ops.extend(undo)
    c.free_([p]+([q] if dual else []))
