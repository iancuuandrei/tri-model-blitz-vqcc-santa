# SPDX-License-Identifier: Apache-2.0
"""All balanced walks with a flat step allowed only at zero. Independent
checks of stack links, inverted history and conditional blank positions.
The artificial input carries the event bits purely for testing a controller.
"""
from queue_fold import *
import math

def runs(m=17,r=0,path=()):
    if m==1:
        assert r==0
        yield path
        return
    yield from runs(m-1,max(0,r-1),path+((m,r,0),))
    if r<=m-3:
        yield from runs(m-1,r+1,path+((m,r,1),))

def plane(v):
    return int.from_bytes(np.packbits(v,bitorder='little').tobytes(),'little')

def walks(park,keep):
    z=np.array(list(runs()),np.uint16)
    n=len(z);assert n==math.comb(16,8)
    steps={m:z[:,17-m,1:].T for m in range(2,18)}
    rng=np.random.default_rng(20261230)
    words=rng.integers(0,4096,size=(71,n),dtype=np.uint16)
    regs=[list(range(12*i,12*(i+1))) for i in range(71)]
    tape={m:regs[2*m-4:2*m-2] for m in steps}
    for m,(r,b) in steps.items():
        words[2*m-4:2*m-2,b==1]=0
        # Include ordinary zeros adjacent to special zero digits.
        words[2*m-4:2*m-2,::37]=0
        words[32+m,:]=b
    s=nr.g.ExactGateSim(nr.pack(words),n,37,852)
    before=s.v.copy()
    h=s.alloc(4);d=s.alloc(4);bitconst(s,d,15)
    blank=0;usage=Counter();runs_max=0
    for up in (False,True):
        for m in (range(2,18) if up else range(17,1,-1)):
            r,b=steps[m]
            f=(r>0)&(b==0)
            a=s.alloc(1)
            if up:
                pick(s,m,h,a)
                if m>2:push(s,m,tape,h,d,a,True)
            else:s.cx(regs[32+m][0],a)
            assert s.v[a]==plane(b)
            nf=s.alloc(1);toggle_f(s,m,d,a,nf)
            assert s.v[nf]==plane(f)
            if up:park(s,m,tape,nf,d=d)
            nr.equal(s,tape[m],words[2*m-4:2*m-2])
            for i in range(1,nr.r_cap(m)+1):
                if not keep and i>1:break
                p=plane(r>=i)
                for w in tape[m+i][1]:assert not (s.v[w]&p),(m,i,up)
                blank+=p.bit_count()
            if not up:park(s,m,tape,nf,d=d)
            toggle_f(s,m,d,a,nf);s.release(nf)
            if not up:
                if m>2:push(s,m,tape,h,d,a,False)
                pick(s,m,h,a)
                usage[m]=int(b.sum());runs_max=max(runs_max,int(r.max()))
            else:s.cx(regs[32+m][0],a)
            s.release(a)
        if not up:
            t=s.t_count();mid=s.next_mid
            par=nr.ag.phase_probe(s,852)
    bitconst(s,d,15);s.release(d);s.release(h)
    assert s.v==before and s.phase==par and s.live==852
    s.check_clean();assert not s.hmr_targets and s.hmr_checked_lanes==s.next_mid*n
    return dict(paths=n,bad_counts=dict(usage),max_height=runs_max,
       checked_conditional_zero_words=blank,failed=0,sign_lane_pairs=s.hmr_checked_lanes,
       HMR_forward=mid,HMR_return=s.next_mid-mid,peak_Q=s.peak,
       test_forward_T=t,test_return_T=s.t_count()-t)

def main():
    check7()
    a=walks(lambda s,m,t,nf,d:move_blank(s,m,t,nf),False)
    b=walks(park_run,True)
    assert a['paths']==b['paths']==12870
    assert a['max_height']==b['max_height']==8
    print('VERIFIED',a,b,flush=True)
    finish15('paths',dict(single=a,run=b,scope='Exhaustive walk topology only. The supplied transition labels and artificial zero digits are test inputs, not an arithmetic path or a score.'))
if __name__=='__main__':main()
