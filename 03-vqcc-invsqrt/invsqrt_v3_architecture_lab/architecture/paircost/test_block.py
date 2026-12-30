"""Exhaustive reversible block test with unrelated borrowed words and fresh HMR outcomes."""
from run import *

def test_variant(name,limit=1<<19):
    cap,fn=variants[name]
    c,P=vt.build(36);c.variant='root'
    F=saturate(c,P)
    c.cap=cap;c.next=cap;c.free=list(range(cap-1,35,-1))+c.free
    at=len(c.ops)
    U=fn(c,P)
    ops=c.ops[at:];rev=c.rev(ops)
    marks=[(start-at,key)for start,key,_ in c.tags if start>=at]+[(len(ops),'END')]
    bank=V+F
    free=c.free.copy()
    record=json.loads((HERE/name/'cost.json').read_text())
    assert record['correction']['fwd']==c.toffolis_exp(ops)
    assert record['correction']['reverse']==c.toffolis_exp(rev)
    n=0;worst=0
    shape=len(c.pair_accumulator)
    for i in range(0,limit,32768):
        seed=1000027+int(name[1:])*127+i
        p=np.arange(i,min(i+32768,limit),dtype=np.int64)-(1<<18)
        s=K.Sim(len(p),cap,seed=seed)
        s.set_word(P,p)
        s.set_word(bank,np.random.default_rng(seed+1).integers(0,1024,len(p)))
        before=s.q.copy()
        goal=oracle(p)
        k=(p>>7)&15;idx=(p>>11)+128
        # Derive the two checkpoints independently from the four individual
        # signed partial products, prior to the 1-or-3 recoding.
        base=16*(p%128)+T[idx]+8*(1-(k&1))
        low=np.zeros_like(p)
        for j in range(2):
            for l in range(4-j,8):
                low+=(1-2*(((B[idx]>>l)^(k>>j))&1))<<(l+j-4)
        one=(base+low)>>1
        final=traces(p)[2]
        assert np.array_equal(((p>>7)*256+2*(final>>3)+(k&1)),goal)
        assert np.array_equal(one,traces(p)[1])
        for (start,key),(stop,_) in zip(marks,marks[1:]):
            s.run(ops[start:stop])
            if key in ['PAIR0','PAIR2']:
                exp=one if key=='PAIR0' else final
                got=s.get_word(c.pair_accumulator)
                assert np.array_equal(got,exp&((1<<shape)-1)),(key,i,np.flatnonzero(got!=(exp&((1<<shape)-1)))[:3])
        assert np.array_equal(s.get_word(U),goal&1048575)
        assert not s.q[free].any() and np.array_equal(s.q[bank],before[bank])
        s.run(rev)
        assert np.array_equal(s.q,before) and not s.sign.any() and not s.ang.any() and not s.stack
        n+=len(p)
    return dict(codes=n,variant=name,accumulator_bits=shape,borrowed_bits=len(bank),
                sampled_histories_per_code=1,first_pair_errors=0,second_pair_errors=0,
                output_mod_2_20_errors=0,restoration_errors=0,phase_errors=0)
if __name__=='__main__':
    for name in sys.argv[1:] or ['q54','q36','q71','q76']:
        r=test_variant(name)
        (HERE/name/'block.json').write_text(json.dumps(r,indent=2)+'\n')
        print(r,flush=True)

