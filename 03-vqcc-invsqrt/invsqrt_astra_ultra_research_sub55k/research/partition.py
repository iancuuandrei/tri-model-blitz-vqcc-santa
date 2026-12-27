# SPDX-License-Identifier: Apache-2.0
"""Make a local #69-based generator's optional QHDL checks operate in disjoint batches.
Does not alter any external source or the verifier.
"""
from prototype import *
def patch(z):
    f=z/'branches.py'
    replace(f,'def proof(path):','def proof_batch(path, rows):')
    replace(f,'B.BitSim(ops, num_qubits=nq','B.BitSim(ops, rows=rows, num_qubits=nq')
    replace(f,'    print(report, flush=True)','''    return report


def proof(path):
    # The simulator retains all 1,000+ classical bit arrays. Cap the live rows.
    start=time.monotonic()
    report=None
    N=3133452
    coverage=[]
    for lo in range(1,N+1,393216):
        hi=min(lo+393216,N+1)
        batch=proof_batch(path,np.arange(lo,hi,dtype=np.int64))
        assert batch['domain']==hi-lo and lo==(1 if not coverage else coverage[-1][1]+1)
        coverage.append([lo,hi-1])
        if report is None:report=batch
        else:
            assert all(batch[k]==v for k,v in report.items() if k not in ('domain','seconds'))
            report['domain']+=batch['domain']
    assert report['domain']==N and coverage[-1][1]==N
    report.update(batches=coverage,seconds=time.monotonic()-start)
    print(report, flush=True)''')
    f=z/'affine_erase.py'
    replace(f,'    s=B.BitSim(ops,num_qubits=36,x_qubits=xq,outcome=\'zero\')\n','')
    replace(f,'''        if not mismatches:proved[j]=commands[j]
        print(j,line,mismatches,flush=True)
    s.run(snaps=[i-len(header) for i in sorted(commands)],on_snap=check)
    assert s.x_restored() and s.scratch_clean()
''','''        assert not mismatches,(j,line,mismatches)
        proved[j]=commands[j]
    coverage=0
    for lo in range(1,3133453,393216):
        rows=np.arange(lo,min(lo+393216,3133453),dtype=np.int64)
        assert lo==1+coverage
        s=B.BitSim(ops,rows=rows,num_qubits=36,x_qubits=xq,outcome='zero')
        s.run(snaps=[i-len(header) for i in sorted(commands)],on_snap=check)
        assert s.x_restored() and s.scratch_clean()
        coverage+=s.n
        del s
    assert coverage==3133452
''')
    f=z/'domain.py'
    replace(f,"    sim=B.BitSim(ops,num_qubits=nq,x_qubits=xq,outcome='zero')\n","")
    replace(f,"((features>>j)&1)","((features[sl]>>j)&1)")
    replace(f,'''    sim.run(snaps=list(picks),on_snap=capture)
    assert sim.x_restored() and sim.scratch_clean() and not sim.dirty
    assert np.array_equal(sim.phase_units(),expected)''','''    coverage=0
    for lo in range(1,N+1,393216):
        rows=np.arange(lo,min(lo+393216,N+1),dtype=np.int64)
        assert lo==1+coverage
        sl=slice(coverage,coverage+len(rows))
        sim=B.BitSim(ops,rows=rows,num_qubits=nq,x_qubits=xq,outcome='zero')
        sim.run(snaps=list(picks),on_snap=capture)
        assert sim.x_restored() and sim.scratch_clean() and not sim.dirty
        assert np.array_equal(sim.phase_units(),expected[sl])
        coverage+=sim.n
        del sim
    assert coverage==N''')
if __name__=='__main__':patch(BASE/'work'/sys.argv[1])
