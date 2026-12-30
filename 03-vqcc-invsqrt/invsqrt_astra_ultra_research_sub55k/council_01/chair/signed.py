# SPDX-License-Identifier: Apache-2.0
"""Two fine digits combined with a signed, three-place terminal word.
All angles are adjusted on the current oracle and verified in integer units."""
from rotation import *
def fine(R,mode):
    w=R['W'];k=R['k'].astype(I);v=R['lo'].astype(I)
    y=(v>>((-k)&3))&1
    if mode=='inflight':f=(w&1).astype(I)
    elif mode=='pre':f=y^((k>>1)&1)
    elif mode=='simple':f=y
    else:raise ValueError(mode)
    return (f & (k<5)).astype(U),(((w>>1)&1).astype(I)&(k<5)).astype(U)
def encode_chunk(R,sl,mode='pre',sticky=0):
    w=R['W'];f0,f1=fine(R,mode)
    x,y,z=[w>>i&1 for i in [30,31,32]]
    t=y&z;u=t&x
    p0=x^t^f0;n0=y^z^u^f0;p1=y^t^u^f1;n1=z^f1
    if sticky:
        # Alternative equivalent codes on the indicated high digits.
        H=((w>>30)&7)
        for mask,c0,c1 in [(1,0,1),(3,1,0),(5,1,0),(7,0,1)]:
            if not sticky>>(mask//2)&1:continue
            if c0:p0^=(H==mask);n0^=(H==mask)
            if c1:p1^=(H==mask);n1^=(H==mask)
    W=((w>>2)&((1<<28)-1))|(p0<<28)|(n0<<29)|(p1<<30)|(n1<<31)
    # The coarse sum is exact modulo the upper eighth. The fine bits
    # are the negative selectors of the two signed pairs.
    assert np.array_equal(((p0+n1*5+n0*7+p1*3)&7),(w>>30)&7)
    base=(((w&np.uint64(0xfffffffffffffffc))|n0|(n1<<1))<<28)+R['bias']
    E=(base-refs()[sl,0]).view(I)
    return W,E
def run(name,code=1):
    code=int(code)
    R=get(name,code);start=seed(R,read(name+'_basis')['model'])
    r={}
    for mode in ('pre','inflight','simple'):
        ss=[];ee=[]
        for i in range(0,N,65536):
            sl=slice(i,min(i+65536,N))
            w,e=encode_chunk(R[sl],sl,mode)
            ss.append(w);ee.append(e)
        W=np.concatenate(ss);E=np.concatenate(ee);del ss,ee
        t=screen(W,E,refs()[:,1].view(I),32,start)
        r[mode]=t
        print(name,code,mode,t['min_margin'],t['failures'],t['price'],len(t.get('support',[])),flush=True)
        del W,E
    dump('signed_'+name+'_'+str(code),dict(profile=name,code=code,tests=r))
if __name__=='__main__':run(*sys.argv[1:])
