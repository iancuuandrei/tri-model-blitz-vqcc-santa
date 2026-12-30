# SPDX-License-Identifier: Apache-2.0
"""At each proposed control change, keep both propagated branches. Count
true disagreements on 255 special words, lower bounds and code ranks."""
from wildcasc import *
def front(mask1=512,mask2=0,index=1,start=50):
    v=[(j,j+start)for j in list(range(7,18))+list(range(32,39))]
    opts={p:pp(mask1,mask2,j) for j,p in v}
    prep('wt_'+str(start),opts,165000000)
def fullword(code=1):
    a=read('wc_initial')['candidates'][str(code)]
    name='wfull'+str(code)
    physical=BASE/f'scratch/wca{1000+code}.bin'
    if not physical.exists():prep(name,{1000+code:a},0)
    assert physical.stat().st_size==N*40
    t=np.memmap(physical,mode='r',dtype=np.dtype(TS.descr[4:]),shape=(N,))
    s=read('wco_'+str(code))['winner'];q=terms(code)
    assert np.array_equal(t['W0'][q['x']-1],q['W0']) and np.array_equal(t['W1'][q['x']-1],q['W1'])
    z=allmask(t,s['taps'])
    sol=full_response(t,t,z,np.unique(np.r_[np.arange(255),np.array(s['indices'])-1]))
    s['fit']=sol
    print(name,sol['min_margin'],sol['min_x'],sol['failures'],sol['bound'],len(sol.get('support',[])),flush=True)
    write(name,dict(sha256=sha(physical),configuration=a,winner=s))
if __name__=='__main__':
    if len(sys.argv)>1:front()
    else:fullword()
