# SPDX-License-Identifier: Apache-2.0
"""Independent full input test of the framed odd-divisor row and cost comparison."""
from core import Tape,K,ONE,NW,row,ROOT,np
from build import make
from oracle import config
from collections import Counter
import json

def exercise(C):
    tape=Tape()
    tape.alloc(14-C);tape.tag('test')
    src=[ONE]+list(range(10,17))+[ONE]
    tgt=list(range(10))
    row(tape,17,src,tgt)
    f=tape.ops.copy();r=tape.rev(f)
    for start in range(0,1<<18,1<<14):
        x=np.arange(start,start+(1<<14),dtype=np.int64)
        sim=K.Sim(len(x),36,seed=start+1)
        sim.set_word(range(18),x);before=sim.q.copy()
        sim.run(f)
        d=257+2*((x>>10)&127)
        expected=((x&1023)+(2*(x>>17)-1)*d)&1023
        assert np.array_equal(sim.get_word(tgt),expected)
        assert np.array_equal(sim.q[10:],before[10:])
        sim.run(r)
        assert np.array_equal(sim.q,before) and not sim.sign.any()
    count=Counter(o[4] for o in r if o[0]=='CANDC')
    charged=Counter(o[0] for o in r if o[0] in ('ANDC','CCX','CSWAP','CCZ'))
    price=tape.toffolis_exp(r)
    if C==4:
        assert sum(charged.values())==8 and sorted(count.values())==[1,2]
        assert price==9.5 and tape.toffolis(r)==11
    return dict(clean=C,assignments=1<<18,failures=0,
                forward=tape.toffolis_exp(f),reverse=price,static_reverse=tape.toffolis(r),
                unconditional=sum(charged.values()),repairs=sorted(count.values()),
                shared_repair_cancellations=sum(o[0]=='CREDIT' for o in r),
                checkpoints=NW.sched(7,C)[0],moves=NW.plan(7,C)[0])

def main():
    report=dict(row=[exercise(3),exercise(4)])
    try:
        for alt in (False,True):
            Tape.fourbank=alt
            c,d=make(config('root'))
            stages={s[0]:s[-1] for s in d['stages']}
            lines=[a[-1] for a in c.rows if a[0]=='BM']
            report['four' if alt else 'three']=dict(full_row_reverse=lines,
                sign_recovery=stages['BM']-sum(lines),tail=stages['BM_TAIL'],
                full_row_and_sign=stages['BM'],total_raw=d['estimate'])
    finally:
        del Tape.fourbank
    a,b=report['three'],report['four']
    report.update(rows_saved=sum(a['full_row_reverse'])-sum(b['full_row_reverse']),
        extra_recovery=b['sign_recovery']-a['sign_recovery'],tail_saved=a['tail']-b['tail'],
        net_increase=b['total_raw']-a['total_raw'])
    assert b['full_row_reverse'].count(9.5)==12 and report['net_increase']==26.75
    print(report)
    (ROOT/'output'/'row_audit.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
