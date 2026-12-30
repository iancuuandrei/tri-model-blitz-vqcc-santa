# SPDX-License-Identifier: Apache-2.0
"""A measured, reversible triangular exit shared by both degree-17 right-hand sides.
Includes B_17 scale, the preparation and restoration of theta, and squarings.
"""
from defer13 import *
from chart import sqrt_words,plan
import terminal35 as ref

def cross(s,c,x,y):
    # Middle product. The coefficients c are live qubits.
    a,b=len(x),len(y)
    assert len(c)==a+b-1
    for pt,left in enumerate(table(a+b-1)):
        l,close1=hold(s,c,left)
        r,close2=hold(s,x,powrow(pt,a)[::-1])
        ag.spread(s,l,r,y,powrow(pt,b))
        close2();close1()
def triangle(s,c,x,step,back,diag=None):
    if len(x)==1:
        if diag is not None:scale(s,diag[0],diag[1],x[0],back)
        return
    _,k=plan(len(x),step)
    def join():
        for j in range(step):
            S=list(range(j,k,step));D=[i for i in range(k,len(x)) if (i-1)%step==j]
            if not S or not D:continue
            base=(D[0]-S[-1]-1)//step
            co=c[base:base+len(S)+len(D)-1]
            cross(s,co,[x[i] for i in S],[x[i] for i in D])
    if back:
        triangle(s,c,x[:k],step,True,diag);join();triangle(s,c,x[k:],step,True,diag)
    else:
        triangle(s,c,x[k:],step,False,diag);join();triangle(s,c,x[:k],step,False,diag)
def operate(s,d,h,back):
    # h is the interleaved high-to-low sequence beta16,alpha16,...,beta0,alpha0,t.
    a=d[2::2][::-1];b=d[1::2][::-1]
    assert len(a)==17 and len(b)==18
    start=s.t_count()
    if back:sqrt_words(s,h)
    sqrt_words(s,d)
    u=make(s,b[0],False)
    t=s.t_count()
    triangle(s,b[1:],a,1,True,(b[0],u))
    low=s.t_count()
    triangle(s,a,h,2,back)
    high=s.t_count()
    triangle(s,b[1:],a,1,False,(b[0],u))
    end=s.t_count()
    clear(s,b[0],u,False)
    sqrt_words(s,d,True)
    if not back:sqrt_words(s,h,True)
    s.check_clean()
    ledger=dict(prepare=low-t,exit=high-low,restore=end-high,inverse=t-start+s.t_count()-end)
    assert ledger['prepare']==ledger['restore']==42*(17+plan(17,1)[0])
    assert ledger['exit']==42*plan(35,2)[0] and ledger['inverse']==102
    return ledger
def exercise(rows):
    n=len(rows)
    regs=[list(range(12*i,12*(i+1))) for i in range(71)]
    d=regs[:36];h=regs[36:]
    s=g.ExactGateSim(pack(rows[:,:71].T),n,37,852)
    before=s.v.copy()
    f=operate(s,d,h,False)
    equal(s,d,rows[:,:36].T);equal(s,h[::-1],rows[:,71:].T)
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    b=operate(s,d,h,True)
    assert f==b
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    rec.update(ledger=f)
    print('VERIFIED',n,rec['peak_Q'],a,rec['return_T'],rec['ledger'],rec['sign_lane_pairs'],flush=True)
    return rec
def random_inputs(n):
    rng=np.random.default_rng(97037)
    d=rng.integers(0,4096,size=(36,n),dtype=np.int32)
    d[-1]=np.arange(n)%4095+1
    h=rng.integers(0,4096,size=(35,n),dtype=np.int32)
    a=ref.sqrt_table[d[::2]];b=ref.sqrt_table[d[1::2]]
    y=sq(series(ref.triangle(a,b),h,35)[::-1])
    return np.vstack((d,h,y)).T.astype(np.uint16)
def main():
    check7();fast='--fast' in sys.argv
    art=exercise(random_inputs(101 if fast else 4095))
    if fast:return
    loc=R9/'tmp'/'terminal35-u16.bin'
    src=read(R9/'receipts'/'terminal35.json')['VERIFIED']
    assert digest(loc)==src['fixture_sha256']
    rows=np.memmap(loc,dtype='<u2',mode='r',shape=(103078,106))
    idx=0
    for name in ('historical','directed','weighted'):
        n=src['cohorts'][name]['rows']
        x=rows[idx:idx+n]
        assert sha(np.hstack((x[:,:36],x[:,71:])))==src['cohorts'][name]['hashes']['all_D_K']
        idx+=n
    assert idx==len(rows)
    rec=exercise(rows)
    assert art['ledger']==rec['ledger']
    finish9('terminal_sweep',dict(physical=rec,synthetic=art,fixture_sha256=src['fixture_sha256'],
              scope='One connected gates-only interval after the two common modular solves. Returns the weighted scan words, checks external probe, and undoes the interval.'),
              dict(missing=['shared degree-17 modular division','degree stripping and regularization','tape, long jumps, Chien and global integration'],
                    full_T=None,full_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
