"""Unserialized component tests on the official Kickmix Linux extension.
Run from the assigned folder in WSL with the competition venv and python -B."""
import os,sys,resource,time,json,hashlib
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
resource.setrlimit(resource.RLIMIT_AS,(390000000,390000000))
here=Path(__file__).resolve().parent
official=here.parents[1]/'data/official/kickmix'
sys.path[:0]=[str(official),str(here/'patched'),str(here/'clean')]
import numpy as np,kickmix as km
import kernel68 as k
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
assert sha(k.__file__)==sha(here/'kernel68.py')
assert sha(km.__file__)=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
def matrix(a,n):
    return (((a[:,None]>>np.arange(n,dtype=np.uint32))&1).astype(np.bool_)).T.copy()
def test(d,m):
    t0=time.monotonic()
    b=km.CircuitBuilder()
    b.set_max_qubits(889)
    src=d*(m+2);dst=2*m*d
    x=b.create_quantum_register(src,'src')
    t=b.create_quantum_register(dst,'dirty')
    # Force the entire available width to be occupied. The kernel must
    # require no additional allocation. No KMB/KMX file is ever written.
    rest=b.create_quantum_register(889-src-dst,'idle')
    words=[t[i:i+d]for i in range(0,dst,d)]
    kcost=k.outer(b,[x[i*d:i*d+d]for i in range(m)],[x[m*d:m*d+d],x[m*d+d:]], [words[2*i:2*i+2]for i in range(m)])
    c=b.finish_circuit()
    assert c.num_qubits==889 and c.num_bits==0,(c.num_qubits,c.num_bits)
    assert c.operation_statistics().num_toffoli_like==kcost
    field=km.GF2Field(d)
    f=np.array([[field.mul(i,j)for j in range(1<<d)]for i in range(1<<d)],dtype=np.uint32)
    count=1<<src;size=min(count,1<<15)
    sim=km.Simulator(batch_size=size,seed=6800+m+d,counting_operations=True)
    sim.use_same_registers_as(c)
    rng=np.random.default_rng(680000+m*100+d)
    for i in range(0,count,size):
        inp=np.arange(i,i+size,dtype=np.uint32)
        old=rng.integers(0,1<<dst,size=size,dtype=np.uint32)
        X=matrix(inp,src);T=matrix(old,dst)
        sim.write_across_shots(x,X);sim.write_across_shots(t,T)
        sim.do(c)
        expected=old.copy()
        q=[(inp>>(j*d))&((1<<d)-1)for j in range(m+2)]
        for a in range(m):
            for j in range(2):expected^=f[q[a],q[m+j]]<<((2*a+j)*d)
        assert np.array_equal(sim.read_across_shots(x),X)
        assert np.array_equal(sim.read_across_shots(t),matrix(expected,dst))
        assert not sim.read_phase_flipped_across_shots().any()
        # The source emitter can only address x and t. Also sample the
        # entire idle register at both ends of each test.
        if i in (0,count-size):assert not sim.read_across_shots(rest).any()
    row=dict(d=d,m=m,T=kcost,Q=c.num_qubits,B=c.num_bits,inputs=count,dirty=True,
             value_errors=0,phase_errors=0,scratch_wires=0,source_errors=0,seconds=round(time.monotonic()-t0,3),
             peak_rss=resource.getrusage(0).ru_maxrss*1024)
    print(row,flush=True)
    return row
def dag():
    g=json.load(open('witness.json'))
    b=km.CircuitBuilder()
    b.set_max_qubits(889)
    x=b.create_quantum_register(6,'x')
    y=b.create_quantum_register(4,'t')
    idle=b.create_quantum_register(876,'idle')
    assert k.xor_dag(b,x,y,g['gates'],g['outputs'])==3
    c=b.finish_circuit()
    assert c.num_qubits==889 and c.num_bits==1
    assert c.operation_statistics().num_toffoli_like==6
    f=km.GF2Field(4)
    inputs=np.arange(1024,dtype=np.uint32)
    expected=matrix(np.array([int(v>>6)^f.mul((0,1,6,7)[int(v)&3],(int(v)>>2)&15)for v in inputs],dtype=np.uint32),4)
    for seed in range(16):
        sim=km.Simulator(batch_size=1024,seed=seed,counting_operations=True)
        sim.use_same_registers_as(c)
        sim.write_across_shots(x,matrix(inputs,6))
        sim.write_across_shots(y,matrix(inputs>>6,4))
        sim.do(c)
        assert np.array_equal(sim.read_across_shots(x),matrix(inputs,6))
        assert np.array_equal(sim.read_across_shots(y),expected)
        assert not sim.read_across_shots([km.q(i) for i in range(886,889)]).any()
        assert not sim.read_phase_flipped_across_shots().any()
    row=dict(T=6,Q=c.num_qubits,B=c.num_bits,inputs=64,dirty_assignments=16,seeds=16,
             value_errors=0,phase_errors=0,scratch_errors=0)
    print(row,flush=True)
    return row
if __name__=='__main__':
    control=dag()
    rows=[test(d,m)for d,m in [(3,2),(4,2),(4,3),(6,2)]]
    Path('native_checks.json').write_text(json.dumps(dict(kickmix=sha(km.__file__),source=sha(k.__file__),results=rows,hmr=control),indent=2)+'\n')
