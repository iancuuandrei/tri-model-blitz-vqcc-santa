# SPDX-License-Identifier: Apache-2.0
from check_two import *
from trifold import scale_in,multiply
def test():
    out=[]
    for op in ('third','coupled'):
        c=Tape(36);c.tag('check')
        if op=='third':
            x=np.arange(512,dtype=I)
            c.alloc(9)
            arr=list(range(9))
            scale_in(c,arr)
            want=x*171%512
        else:
            x=np.arange(4096,dtype=I);x|=(x&7)<<12
            c.alloc(12)
            arr=list(range(3,12))
            def restore():
                for j in range(3):c.cx(12+j,j)
            multiply(c,list(range(12)),restore)
            want=((3*(x&4095)+1)>>3)&511
        f=len(c.ops);u=c.rev(c.ops);c.ops.extend(u)
        for seed in (9,313,984):
            s=K.Sim(len(x),36,seed=seed);s.set_word(range(22),x);initial=s.q.copy()
            s.run(c.ops[:f])
            y=s.get_word(arr,False);zz=np.flatnonzero(y!=want)
            assert np.array_equal(y,want),(op,len(zz),zz[:10],y[zz[:10]],want[zz[:10]])
            s.run(u);assert np.array_equal(s.q,initial) and not s.sign.any(),(op,np.count_nonzero(s.q^initial),np.count_nonzero(s.sign))
        raw=K.kmx_text(c,range(22),qmax=35);g=km.Circuit(raw)
        sim=km.Simulator(batch_size=len(x),seed=14731,counting_operations=True,debug_print=False)
        bit=official().to_bits(x.astype(U),22);qs=[km.q(i) for i in range(22)]
        sim.clear_for_shot();sim.write_across_shots(qs,bit);sim.do(g)
        assert np.array_equal(sim.read_across_shots(qs),bit)
        assert not sim.read_across_shots([km.q(i) for i in range(22,36)]).any()
        assert all(official().half_turns_to_units(sim.read_shot_phase(i))==0 for i in range(len(x)))
        item=dict(op=op,all=len(x),fwd=c.toffolis_exp(c.ops[:f]),inv=c.toffolis_exp(u),native=sim.operation_statistics().num_toffoli_like/len(x),ops=len(g),kmx=digest(raw.encode()),basis_and_sign='PASS')
        out.append(item);print(item,flush=True)
    write('dd_tri',dict(rows=out))
if __name__=='__main__':test()
