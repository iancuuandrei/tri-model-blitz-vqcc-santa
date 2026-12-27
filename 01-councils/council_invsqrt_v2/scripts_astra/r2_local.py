"""Literal reverse-adder experiment. True HMR, plus symbolic checks of all
transcripts, including joint high/low flags. The only output is a receipt."""
from r2_patch import *
import re
from itertools import permutations
def prepare():
    sys.path.insert(0,str(SRC))
    import core as C,build as B
    for free in permutations([35,32,27]):
        c=C.Tape(36);c.free=list(free);c.live=33;c.nbits=321;c.tag('LIFT')
        source=[31,33,34]+[26]*8;tgt=list(range(4,15))
        C.plus(c,source,tgt)
        fw=C.K.kmx_text(c,list(range(22))).splitlines()[23:]
        c.ops=c.rev(c.ops)
        rev=C.K.kmx_text(c,list(range(22))).splitlines()[23:]
        while True:
            new=B.simplify(rev)
            if new==rev:break
            rev=new
        try:newrev,info=fix5(rev)
        except (ValueError,AssertionError):continue
        mapping={x:j for j,x in enumerate(tgt+[31,33,34,26]+list(free))}
        def relabel(lines):
            return [re.sub(r'q(\d+)',lambda m:'q'+str(mapping[int(m[1])]),line) for line in lines]
        return relabel(fw),relabel(rev),relabel(newrev),free
    raise AssertionError('no matching assignment')
def test():
    f,b,r,free=prepare()
    K=1<<15
    x=np.arange(K,dtype=I)
    # top source bit repeated; sign-extended four-bit pattern
    a=x>>11;t=x&2047
    want=((t+sx(a,4))&2047)|(a<<11)
    receipt={}
    for tag,inv in [('original',b),('ccz',r)]:
        prog=program(f+inv);stats=symbolic_stats(prog)
        assert not np.any(run(prog,x))
        parts=[km.Circuit('\n'.join(p)) for p in (f,inv)]
        actual=0
        for offset in range(0,K,1024):
            sel=slice(offset,offset+1024)
            sim=km.Simulator(batch_size=1024,seed=offset+101,counting_operations=True)
            sim.clear_for_shot()
            for j in range(15):sim.write_across_shots(km.q(j),((x[sel]>>j)&1).astype(bool))
            for c,y in zip(parts,[want,x]):
                sim.do(c)
                for j in range(18):
                    assert np.array_equal(sim.read_across_shots(km.q(j)),(y[sel]>>j)&1),j
            assert not sim.read_phase_flipped_across_shots(out=int)
            actual+=sim.operation_statistics().num_toffoli_like
        stats.update(domain=K,sampled_mean=actual/K,all_sign_errors=0,all_output_errors=0,
                     fwd=cost(f),rev=cost(inv),frame=list(free),fw_text=f,rev_text=inv)
        receipt[tag]=stats
        print(tag,stats['fwd'],stats['rev'],stats['measurements'],stats['assignments'],actual/K)
    assert cost(r)['expected']==13.75 and cost(b)['expected']==14.25
    report('local',receipt,[HERE/'r2_patch.py',HERE/'r2_sign.py',SRC/'core.py',SRC/'vendor/invsqrt_fc_narrow.py'])
if __name__=='__main__':test()
