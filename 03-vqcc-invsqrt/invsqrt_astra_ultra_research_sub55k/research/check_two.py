# SPDX-License-Identifier: Apache-2.0
from common import *
sys.path.insert(0,str(BASE/'work/cube3'))
from core import Tape,K,ONE
import kickmix as km
from two_clean import add,expected
def run():
    data=[]
    for n in range(4,13):
        for kind in range(3):
            c=Tape(36);c.tag('check')
            src=[(n+(j%8)) if kind==0 or (kind==1 and j<=3) else (ONE if kind==2 or j&1 else None) for j in range(n)]
            cin=21 if kind!=0 else None
            if kind==2:src[0]=18
            used=c.alloc(12)
            tgt=list(range(n))
            add(c,src,tgt,cin);cut=len(c.ops)
            inv=c.rev(c.ops)
            cost=c.toffolis_exp(inv)
            assert cost==float(expected(n-2))+1,(n,kind,cost)
            x=np.random.default_rng(9000+n).integers(0,1<<22,8192,dtype=I)
            s=K.Sim(len(x),36,seed=7139);s.set_word(range(22),x);initial=s.q.copy()
            word=sum((0 if a is None else 1 if a==ONE else ((x>>a)&1))<<i for i,a in enumerate(src))
            want=((x&((1<<n)-1))+word+(0 if cin is None else ((x>>cin)&1)))&((1<<n)-1)
            s.run(c.ops);assert np.array_equal(s.get_word(tgt,False),want)
            s.run(inv);assert np.array_equal(s.q,initial) and not s.sign.any()
            c.ops.extend(inv)
            program=km.Circuit(K.kmx_text(c,range(22),qmax=35))
            sim=km.Simulator(batch_size=len(x),seed=77993+n,counting_operations=True,debug_print=False)
            bit=official().to_bits(x.astype(U),22);qs=[km.q(i) for i in range(22)]
            sim.clear_for_shot();sim.write_across_shots(qs,bit);sim.do(program)
            assert np.array_equal(sim.read_across_shots(qs),bit)
            assert not sim.read_across_shots([km.q(i) for i in range(22,36)]).any()
            assert all(official().half_turns_to_units(sim.read_shot_phase(i))==0 for i in range(len(x)))
            data.append(dict(n=n,kind=kind,inputs=len(x),clean=2,forward=n-1,reverse=cost,
                sample=sim.operation_statistics().num_toffoli_like/len(x),ops=len(program)))
        print(n,cost,len(program),data[-1]['sample'],flush=True)
    write('two_clean',dict(tests=data))
if __name__=='__main__':run()
