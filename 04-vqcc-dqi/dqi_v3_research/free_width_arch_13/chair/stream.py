# SPDX-License-Identifier: Apache-2.0
"""Stream a left code 0,A,B to the right code B,0,A with one rolling bit.
A is nonzero. B may vanish. All padding stays at the same end. The reverse
scanner can identify every center from a two-place predicate without history.
"""
from odd import *
from narrow import cswap
from first_column import fixture

def predicate(s,L,R,c):
    a=s.alloc(1);zero(s,L,a);s.cx(a,c);zero(s,R,c,a);zero(s,L,a);s.release(a)
def rotate(s,regs,c,i,back):
    def exchange(j):
        cswap(s,c,regs[j],regs[j+1])
    if not back:exchange(i+1);exchange(i)
    else:exchange(i);exchange(i+1)
def transcode(s,w,back):
    c=s.alloc(1)
    if back:predicate(s,w[-2],w[-1],c)
    for i in (range(32,-1,-1) if back else range(33)):
        if back:rotate(s,w,c,i,True)
        predicate(s,w[i],w[i+1],c)
        if not back:rotate(s,w,c,i,False)
    if not back:predicate(s,w[-2],w[-1],c)
    s.release(c)

def desired(t):
    ends,m=marks(t);ok=(ends<=2).all(axis=0)
    y=t[:,ok].copy();jumps=ends[:,ok]==2
    for i in range(33):
        a=jumps[i+2];u=y[2*i:2*i+6,a].copy()
        y[2*i:2*i+6,a]=u[[4,5,0,1,2,3]]
    z=~y.reshape(35,2,-1).any(axis=1)
    eq(jumps[2:],z[1:-1]&~z[2:])
    return ok,y,int(jumps.sum())

def exercise(t,y):
    n=t.shape[1];s=g.ExactGateSim(pack(t),n,37,840);before=s.v.copy()
    w=[list(range(i*24,i*24+24)) for i in range(35)]
    transcode(s,w,False)
    reg=[list(range(i*12,i*12+12)) for i in range(70)]
    equal(s,reg,y);s.check_clean()
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    phase=ag.phase_probe(s,840);after=s.ops.copy()
    transcode(s,w,True)
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    assert a==rec['return_T']==33*(70+48)+70
    rec.update(input_sha=sha(t.T),output_sha=sha(y.T))
    print('VERIFIED',n,rec['peak_Q'],a,rec['return_T'],rec['sign_lane_pairs'],flush=True)
    return rec

def arbitrary(quick):
    n=256 if quick else 32768
    rng=np.random.default_rng(76301342)
    t=blank(70,n)
    # Difficult ties: a zero last coefficient followed immediately by
    # another jump or a single, and an arbitrary suffix of empty digits.
    left=rng.integers(0,36,n);pos=np.zeros(n,np.int32)
    for _ in range(35):
        h=np.where((left>=3)&(rng.integers(0,3,n)>0),3,(left>0).astype(np.int32))
        kk=np.flatnonzero(h>0)
        if not len(kk):break
        j=2*pos[kk]+(h[kk]-1)
        vals=rng.integers(1,1<<24,len(kk),dtype=np.int32)
        t[j,kk]=vals&4095;t[j+1,kk]=vals>>12
        u=np.flatnonzero((h==3)&(rng.integers(0,2,n)>0))
        v=rng.integers(1,1<<24,len(u),dtype=np.int32)
        t[2*pos[u]+4,u]=v&4095;t[2*pos[u]+5,u]=v>>12
        pos+=h;left-=h
    assert not left.any()
    return t

def main():
    check7();quick='--fast' in sys.argv
    hold=read(ROOT13/'receipts'/'distribution.json')['VERIFIED']
    fresh=np.hstack([moments(np.array(r['roots'],np.int32)[:,None],np.array(r['amplitudes'],np.int32)[:,None]) for r in hold['examples']])
    sources=[('held_out',all_digits(fresh)[0]),('historical',all_digits(data6()[COHORTS['historical']][:,:70].T.astype(np.int32))[0]),
             ('directed',all_digits(data6()[COHORTS['directed']][:,:70].T.astype(np.int32))[0]),
             ('weighted',fixture(quick)[-(1297 if quick else 102400):,:70].T),('synthetic',arbitrary(quick))]
    cur={};inputs=[];outputs=[]
    for name,t in sources:
        ok,y,j=desired(t)
        if name!='directed':assert ok.all()
        cur[name]=dict(rows=len(ok),admitted=pop(ok),jumps=j,excluded=pop(~ok))
        inputs.append(t[:,ok].astype(np.uint16));outputs.append(y.astype(np.uint16))
    assert cur['held_out']['jumps']==6
    print(cur,flush=True)
    rec=exercise(np.hstack(inputs),np.hstack(outputs))
    finish13('stream',dict(physical=rec,cohorts=cur,
        scope='Recode an already supplied tape of simple/triple blocks. No advice or degree passed to the reversible transducer. This test ends at a probe phase.'),
        dict(build=False,new_score=None,net_saving=None,missing=['coherent choice of arithmetic on the recoded tape','larger blocks','input preparation and exceptional pivots']))
if __name__=='__main__':main()
