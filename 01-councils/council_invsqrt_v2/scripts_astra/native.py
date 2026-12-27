"""Read the two EXISTING binaries. Do not write, alter or invoke a verifier."""
from common import *
import kickmix as km
from collections import Counter
from fractions import Fraction
def inspect_circuit(p,margin):
    c=km.Circuit.from_file(str(p.with_suffix('.kmb')))
    txt=p.with_suffix('.kmx').read_text().splitlines()
    ops=Counter(row.split()[0] for row in txt if row)
    stats=c.operation_statistics()
    assert c.num_registers==1 and list(c.register_data['x'])==[km.q(i) for i in range(22)]
    assert len(c)==sum(ops.values())-ops['REGISTER']-ops['APPEND_TO_REGISTER']
    register=c.register_data['x']
    scratch=km.array([km.q(i) for i in range(22,c.num_qubits)])
    g=dict(q=c.num_qubits,kmx=ops,static_products=stats.num_toffoli_like,t=stats.num_t_like,R=stats.num_z_pow(min_clifford_hierarchy_level=4))
    total=0
    def phase(i):
        n,d=sim.read_shot_phase(i).as_integer_ratio()
        return ((((n<<64)//d)+1)>>1)&MASK
    for x in chunks(8192):
        sim=km.Simulator(batch_size=len(x),counting_operations=True,seed=int(x[0])+16001,debug_print=False)
        bits=(x[None,:]>>np.arange(22)[:,None]&1)==1
        sim.clear_for_shot()
        sim.write_across_shots(register,bits)
        sim.do(c)
        assert np.array_equal(sim.read_across_shots(register),bits)
        assert not sim.read_across_shots(scratch).any()
        theta=np.fromiter(map(phase,range(len(x))),U,len(x))
        check(g,'phase',x,theta,reference(x))
        st=sim.operation_statistics()
        total+=int(st.num_toffoli_like)
        assert st.num_t_like==g['t']*len(x) and st.num_z_pow(min_clifford_hierarchy_level=4)==g['R']*len(x)
    assert g['phase']['margin']==margin and g['phase']['failures']==0
    g.update(mean_one_draw=total/N,score_one_draw=(total/N+price(margin,g['R'],g['t']))*c.num_qubits,restore_failures=0)
    print(g,flush=True)
    return g
if __name__=='__main__':
    items=[(LOW/'lowtof',17348404),(OUT/'invsqrt',71998893)]
    res={p.stem:inspect_circuit(p,m) for p,m in items}
    dump('native',res,[p.with_suffix(e) for p,m in items for e in ['.kmx','.kmb']])
