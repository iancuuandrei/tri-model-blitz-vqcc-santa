# SPDX-License-Identifier: Apache-2.0
"""A local signed carry-save phase emitter with a binary quotient-row control."""
from core import K, Tape, ONE, ROOT, row, np
import json

def rot(c,w,j):
    c.zp(w,1<<(54+j))

def circuit(redundant):
    # Reserve 18 local data lines. An exact adder has seven scratch lines.
    c=Tape(27 if redundant else 25)
    c.live=c.peak=18
    c.free=list(range(c.cap-1,17,-1))
    s=10
    x=list(range(10))
    v=list(range(11,18))
    d=[ONE]+v+[ONE]
    c.tag("row")
    if redundant:
        z=c.alloc(9)
        for j,t in enumerate(z):
            c.xor(x[j],s,ONE)
            if d[j]==ONE:
                c.cx(x[j],t)
            else:
                c.and_compute(x[j],d[j],t)
            c.xor(x[j],s,ONE,d[j])
    else:
        row(c,s,d,x)
    back=c.rev(c.ops)
    f=c.toffolis_exp()
    b=c.toffolis_exp(back)
    for j,w in enumerate(x):
        rot(c,w,j)
    if redundant:
        # A negative correction uses the complement of the nine higher bits.
        # The bias is -1022 modulo 1024, which is +2.
        c.x(s)
        for j,t in enumerate(z):
            c.cx(s,t)
            rot(c,t,j+1)
            c.cx(s,t)
        rot(c,s,1)
        c.x(s)
    c.ops.extend(back)
    units=[a[2] for a in c.ops if a[0]=='ZP']
    return c,dict(peak=c.peak,forward=f,undo=b,rotations=sum(bool(a%(1<<61)) for a in units),
                  T=sum(a%(1<<62)==1<<61 for a in units))

def main():
    report={}
    for redundant in [False,True]:
        c,data=circuit(redundant)
        for a in range(0,1<<18,32768):
            words=np.arange(a,a+32768,dtype=np.int64)
            d=257+2*(words>>11)
            r=((words&1023)+(2*((words>>10)&1)-1)*d)&1023
            s=K.Sim(len(words),c.peak)
            s.set_word(range(18),words)
            s.run(c.ops)
            assert np.array_equal(s.get_word(range(18)),words)
            assert not s.q[18:].any() and not s.sign.any()
            assert np.array_equal(s.ang,r.astype(np.uint64)<<54)
        report["signed_carry_save" if redundant else "binary"]=data
    report["inputs"]=1<<18
    print(report,flush=True)
    (ROOT/"analysis/carrysave.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    main()
