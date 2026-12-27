"""Replay composed Lane1 KMX, transient text directly to the Windows simulator.
No KMB writer, file output, hash-based official seed or official verifier."""
from r2_fuse import build_layer,cost
from r2_env import *
import kickmix as km
def main():
    after,info=build_layer(LS,LO)
    header=(LO/'invsqrt.kmx').read_text().splitlines()[:23]
    text='\n'.join(header+after)+'\n'
    c=km.Circuit(text)
    assert c.num_qubits==36 and c.num_registers==1 and list(c.register_data['x'])==[km.q(i) for i in range(22)]
    count=cost(after)
    assert count['products']==1470.75
    data=dict(canonical_text_digest=hashlib.sha256(text.encode('ascii')).hexdigest(),Q=c.num_qubits,
           actual_ops=len(c),counts=count,expected=count['products'],shots=N,seed_rule='1901 + first x in batch of 8192')
    total=0;xq=c.register_data['x'];scratch=km.array([km.q(i) for i in range(22,36)])
    for x in chunks(8192):
        s=km.Simulator(batch_size=len(x),seed=1901+int(x[0]),counting_operations=True,debug_print=False)
        b=((x[None,:]>>np.arange(22)[:,None])&1)!=0
        s.clear_for_shot();s.write_across_shots(xq,b);s.do(c)
        assert np.array_equal(s.read_across_shots(xq),b)
        assert not s.read_across_shots(scratch).any()
        def u(j):
            a,d=s.read_shot_phase(j).as_integer_ratio()
            return ((((a<<64)//d)+1)>>1)&MASK
        phase=np.fromiter(map(u,range(len(x))),U,len(x))
        check(data,'phase',x,phase,reference(x))
        stats=s.operation_statistics()
        total+=int(stats.num_toffoli_like)
        assert stats.num_z_pow(min_clifford_hierarchy_level=4)==33*len(x) and stats.num_t_like==2*len(x)
    assert data['phase']['failures']==0 and data['phase']['margin']==71998893
    data.update(sampled_products=total/N,sampled_score=36*(total/N+price(71998893,33,2)),
                expected_score=36*(1470.75+price(71998893,33,2)),restore_errors=0,dirty=0)
    print(data)
    report('native',data,[HERE/'r2_fuse.py',HERE/'r2_fuse_lane.json',LO/'invsqrt.kmx',Path(km.__file__)])
if __name__=='__main__':main()
