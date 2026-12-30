"""Verify the actual input/output functions of all new reversible blocks."""
from finalize import *
import joint_dag
from decoder_fit import reenter
import time

def inspect():
    with final_rule():
        t0=time.monotonic()
        g36=candidate(36)
        g43=candidate(43)
        all_bits=joint_dag.direct(287,True)
        d=fitted_inverse(36)
        stats=[]
        for name,c in [('q36',g36),('q43',g43),('direct287',all_bits)]:
            start=time.monotonic()
            for x in test_batches():shift.check_shift(c,x)
            stats.append(dict(name=name,inputs=N,forward_errors=0,reverse_errors=0,sign_errors=0,
                              dirty_scratch=0,forward=price(c),reverse=price(c,c.rev(c.ops))))
            print(name,round(time.monotonic()-start,1),'s',flush=True)
        for x in test_batches():decode.check_decoder(d,x)
        print('all blocks',round(time.monotonic()-t0,1),'s',flush=True)
        save('checks.json',dict(transfer=stats,decoder=dict(inputs=N,sign_choice_errors=0,
            high_address_errors=0,two_low_digit_errors=0,output_errors=0,dirty_scratch=0,sign_errors=0,
            price=price(d)),physical_shots_per_x=1))
def inspect_last():
    from lastpass import last_rule
    with last_rule() as (net,cap):
        info=[]
        for sz in (43,44):
            c=adapt(sz,net)
            for x in test_batches():shift.check_shift(c,x)
            info.append(dict(width=sz,inputs=N,forward_errors=0,reverse_errors=0,dirty_scratch=0,
                       sign_errors=0,forward=price(c),reverse=price(c,c.rev(c.ops))))
        save('checks83.json',info)

if __name__=='__main__':
    inspect()
    inspect_last()

