# SPDX-License-Identifier: Apache-2.0
"""Physical frames for the unshifted dual solve. Only the two external intervals are measured."""
from dual35 import *

def inlet(s,w,back):
    d=w[:36];payload=w[36:];B=d[1::2]
    if not back:sqrt_words(s,w)
    u=make(s,B[17],False)
    t=payload[34]
    if not back:scale(s,B[17],u,t,True)
    for x,y in zip(payload[:34:2],B):xorprod(s,t,y,x)
    if back:scale(s,B[17],u,t,False)
    clear(s,B[17],u,False)
    if back:sqrt_words(s,w,True)
    s.check_clean()
def outlet(s,w,back):
    d=w[:36];payload=w[36:]
    # D is still in its componentwise square-root basis at the internal cut.
    if back:sqrt_words(s,w)
    diag=d[35]
    u=make(s,diag,False)
    def last():
        for x,y in zip(d[2::2],payload[1:34:2]):
            xorprod(s,x,y,payload[-1])
    if not back:last()
    triangle(s,d[::-1][1:],payload[:34],1,back,(diag,u))
    if back:last()
    clear(s,diag,u,False)
    if not back:sqrt_words(s,w,True)
    s.check_clean()
def exercise(rows,P,L,post):
    n=len(rows)
    X=rows[:,:36]
    w=[list(range(12*i,12*(i+1))) for i in range(71)]
    if post:source=np.hstack((ref.sqrt_table[X],L)).astype(np.uint16)
    else:source=np.hstack((X,P)).astype(np.uint16)
    s=g.ExactGateSim(pack(source.T),n,37,852)
    before=s.v.copy();fn=outlet if post else inlet
    fn(s,w,False)
    if post:
        equal(s,w[:36],X.T);equal(s,w[36:][::-1],rows[:,71:].T)
        partial=sha(np.hstack((X,rows[:,71:])))
    else:
        z=ref.sqrt_table[X.T];b=z[1::2]
        t=mul(ref.sqrt_table[P.T[34]],I[b[-1]])
        u=ref.sqrt_table[P.T]
        u[:34:2]^=mul(b[:17],t);u[-1]=t
        equal(s,w[:36],z);equal(s,w[36:],u)
        partial=sha(np.vstack((z,u)).T.astype(np.uint16))
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    fn(s,w,True)
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    assert a==rec['return_T']==102+42*(34+plan(34,1)[0]+17 if post else 18)
    rec.update(input_sha=sha(source),output_sha=partial,solver_live_Q=852,budget_remaining_Q=37)
    print('VERIFIED',post,n,rec['peak_Q'],a,rec['return_T'],rec['sign_lane_pairs'],flush=True)
    return rec
def main():
    check7();fast='--fast' in sys.argv
    rows,p=data()
    if fast:
        rows=rows[:846];p=p[:846]
        L=encode(rows[:,:36].T.astype(np.int32),p.T.astype(np.int32),Counter()).T.astype(np.uint16)
    else:
        proof=read(R9/'receipts'/'dual35.json')['VERIFIED']
        loc=R9/'tmp'/'dual35-u16.bin'
        assert digest(loc)==proof['fixture_sha256']
        L=np.memmap(loc,dtype='<u2',mode='r',shape=(103078,35))
    pre=exercise(rows,p,L,False);post=exercise(rows,p,L,True)
    if fast:return
    finish9('dual_frame35',dict(pre=pre,post=post,fixture_sha256=proof['fixture_sha256'],
              scope='Gate fragments on both sides of the unpriced two-input dual solve. No shift, eta, support or retained tag.'),
              dict(missing=['in-place common dual solve','tape, long jumps, scan and global accounting'],
                    full_T=None,full_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
