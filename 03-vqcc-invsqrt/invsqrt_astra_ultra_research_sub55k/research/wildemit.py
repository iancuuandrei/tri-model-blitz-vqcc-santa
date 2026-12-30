# SPDX-License-Identifier: Apache-2.0
"""Cross-stage truncated Padé pipeline. Includes signed feedback from denominator
quantization, one nonrestoring quotient, two phase options, complete cleanup."""
from wildanf import *
import wildpade as wp, wildpalette as wq
def assemble(g=4,v=14,r31=False,together=True,cap=242):
    r,w=6,12
    tab=wp.tables(r,w,g,v)
    aw,bw,_,jw=[int(z).bit_length() for z in tab.max(axis=0)]
    c=Tape(cap);c.tag('input_shift')
    q,k=normalize(c);addr=q[15:21]+k[:2]
    c.tag('divisor_and_residue')
    delta=q[:15];c.x(delta[-1])
    R=c.alloc(17)
    for s,t in zip(sext(delta,17),R):c.cx(s,t)
    plus(c,sext(delta,16),R[1:])
    plus(c,[ONE],R[11:])
    c.x(R[11]);c.x(R[16])
    e=R[:12];d=R[12:]+q[15:21]+[ONE]
    c.tag('coefficients')
    B=c.alloc(bw);J=c.alloc(jw)
    vals=[b|(j<<bw)for a,b,_,j in tab.tolist()]
    av=[a+(1<<(g-1))for a,_,_,_ in tab.tolist()]
    if together:
        A=c.alloc(aw+1)
        vals=[z|(a<<(bw+jw))for z,a in zip(vals,av)]
    lookup(c,addr,B+J+(A if together else []),vals)
    c.tag('numerator_feedback')
    P=signed_product(c,J,e)
    plus(c,sext(P[v:],bw),B,P[v-1])
    c.tag('local_product')
    Z=signed_product(c,B,delta)
    c.tag('one_division')
    quotient=divide(c,Z,d)
    if not together:
        c.tag('offset_load');A=c.alloc(aw+1);lookup(c,addr,A,av)
    c.tag('offset')
    plus(c,sext(quotient,len(A)),A)
    c.tag('phase_shift')
    z=scale(c,A[g:],k[2:])
    cc,info=finish(c,z,r31)
    info.update(table_sha256=digest(tab.tobytes()),widths=[aw,bw,w,jw],quotient_width=len(quotient))
    return cc,info
def expected(x,g,v,r31):
    p,l,a,C,delta,d,e=wp.shifted(x,6,12)
    A,B,_,J=wp.tables(6,12,g,v)[a].T
    B=B+((-J*e+(1<<(v-1)))>>v)
    val=(((A+((-B*delta)//d)+(1<<(g-1)))>>g)<<(2*p)).astype(U)
    return wq.quant(val) if r31 else val<<29
def run(r31=False,together=True,quick=False):
    name=f'wildemit_R{32-int(r31)}'+('' if together else '_split')
    cc,info=assemble(r31=r31,together=together)
    test(name,cc,info,lambda x:expected(x,4,14,r31),dict(r=6,w=12,g=4,v=14,feedback_tie='positive',together=together,r31=r31),quick)
if __name__=='__main__':run(*[bool(int(x)) for x in sys.argv[1:]])
