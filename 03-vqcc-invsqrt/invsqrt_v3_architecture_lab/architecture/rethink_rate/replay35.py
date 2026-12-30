"""Cross the emitted 23-bit head and its body with the new 12/8 mapping."""
from handover import *
import outside
def validate():
    model=read(HERE/'bridge12.json')
    old=W.copy();quick='--quick' in sys.argv
    try:
        W[:]=np.load(HERE/'W12.npy');outside.classes.cache_clear()
        rule=read(HERE/'handover.json')['rule']
        front,p=vt.build(35);front.variant='root'
        saved=w.classes;w.classes=outside.classes
        try:w.saturate(front,p)
        finally:w.classes=saved
        cost=front.toffolis_exp()+front.toffolis_exp(front.rev(front.ops))
        assert not model['fit']['actual_failed']
        out=dict(phase=model['fit']['charge'],front=cost)
        for tag,keep in [('keep',True),('release',False)]:
            out[tag]=check(keep,rule,8192 if quick else N)
            print(tag,out[tag],flush=True)
        if not quick:save('replay35.json',out)
    finally:
        W[:]=old;outside.classes.cache_clear()
if __name__=='__main__':validate()

