"""Combine an affine part of the curved step with the existing d operand."""
from stream import *
from close import create

def combined_step(c,i,r,sig):
    if i==5:return step(c,i,r,sig)
    h=5-i;s=r[i+11];L=h+1 if i>=0 else 4
    low=max(2*i-6,-6)
    for j in range(-1,low-1,-1):
        if j not in r:r[j]=c.alloc()[0]
    target=[r[t]for t in range(low+(i==-1),i+11)]
    z=sig[::-1];c.flip(z[:-1])
    frame(c,s,target)
    if i>=0:
        t=c.alloc()[0];c.xor(t,ONE,s)
        a=([ONE,t,s,t]+z)[:L]
    else:a=[ONE]+z[:3]
    plus(c,a+[ONE]+V+[ONE],target)
    if i>=0:c.xor(t,ONE,s);c.free_([t])
    # Combine the upper 3 bits of both weighted words. The new upper
    # adjustment takes one of eight values, shared across all later rows.
    if h>=3:
        x=z[-3:]
        table=np.arange(8,dtype=np.int64)
        w=((table+4)%8)-4
        value=w+(w>>1)
        low_operand=([ONE]+z[:h-2]) if i>=0 else z[:4]
    else:
        x=z+[s]
        arg=np.arange(1<<len(x))
        sv=1-2*(arg>>h);m=2*wrap(arg%(1<<h),h)+1
        value=((4*m)>>L)+((8*m+3*sv)>>L)
        low_operand=[] if h==1 else [ONE]
    width=4 if h<3 else 3
    work=c.alloc(width)
    at=len(c.ops)
    lookup(c,x,work,value)
    undo=c.mirror(c.ops[at:])
    src=low_operand+work+([x[-1]] if h>=3 else [])
    if i>=0:wide_add(c,src,target[2:])
    else:
        c.x(s);wide_add(c,src,target,s);c.x(s)
    c.ops.extend(undo);c.free_(work)
    frame(c,s,target);c.flip(z[:-1]);sig.append(s)
    if i==0:folded_cube(c,sig,target[1:])

def build(cap):
    c=Tape(cap);c.variant='root'
    c.tag('RELEASE')
    c.alloc(4);c.rare=c.alloc()[0]
    at=len(c.ops);c.and_erase(22,25,c.rare);c.install(at,lambda:None)
    D=div1(c,combined_step,slope,low_replay,keep=True)
    return c,D
if __name__=='__main__':
    cap=int(sys.argv[1]) if len(sys.argv)>1 else 43
    run('combined'+str(cap),lambda:build(cap))

