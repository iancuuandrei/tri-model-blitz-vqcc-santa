# SPDX-License-Identifier: Apache-2.0
"""Negative tests at the exact marker cut. Catch only a proven nonzero wire,
never an unrelated failure. This does not assign a score to a failed lane.
"""
from exceptional import *
from marker import mark,param

class DirtyEvent(Exception):pass
class Trace(g.ExactGateSim):
    def release(self,ids):
        if isinstance(ids,int) and self.v[ids]:
            assert self.v[ids]==self.one and ids==853
            assert not self.hmr_targets and not self.hmr_paid
            raise DirtyEvent
        super().release(ids)

def check_one(case):
    d=lift(np.array(case['roots'],np.int32)[:,None])
    x=ref.sqrt_table[d];a,b=x[::2],x[1::2]
    c=a[:-1]^mul(b[:-1],a[-1])
    event=case['first_nonunit_m']
    for m in range(17,event,-1):
        q=mp.ext(mp.reciprocal(eval_q(c)),eval_q(b))
        b,c=c,quotient(b,c,q)
    assert c.any() and not eval_q(c).any() and eval_q(b).any()
    assert len(b)==event+1 and len(c)==event
    bg=mp.const('grid',b,False,False);cg=mp.const('grid',c,False,False)
    eq(bg[:2],eval_q(b));eq(cg[:2],eval_q(c))
    data=np.vstack((bg[-1],bg[0],cg[:2]))
    mismatch=int(data[1,0]^mul(data[0,0],param(event)))
    assert mismatch
    w=[list(range(i*12,(i+1)*12)) for i in range(4)]
    s=Trace(pack(data)+[0]*(853-48),1,24,853)
    try:mark(s,event,*w,852,False)
    except DirtyEvent:
        assert s.t_count()==47 and s.peak==876 and s.hmr_checked_lanes==s.next_mid==33
        return dict(m=event,weight=len(case['roots']),grid_head=data[:,0].tolist(),difference=mismatch,
                    local_T=s.t_count(),local_Q=s.peak,paid_signs=s.next_mid,unclean_control=1)
    raise AssertionError('missing negative control')

def main():
    check7()
    docs=[read(ROOT12/'receipts'/(k+'.json'))['VERIFIED'] for k in ('exceptional','second_support')]
    rows=[docs[0]['directed']['chosen_place']]
    for group in docs:rows.extend(group['support_holdout']['examples'])
    results=[check_one(x) for x in rows]
    print('VERIFIED negative controls',len(rows),[r['m'] for r in results],flush=True)
    finish12('negative',dict(cases=results,scope='Nonzero released wire at the local stop test. These are deliberately failed marker trials and not a complete execution.'),
               dict(build=False,new_score=None,net_saving=None,missing=['coherent exception handling']))
if __name__=='__main__':main()
