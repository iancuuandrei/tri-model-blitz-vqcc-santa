# SPDX-License-Identifier: Apache-2.0
"""Emit fresh KMBs from this run's address data. No downloaded circuit inputs."""
from pathlib import Path
import numpy as np,json,hashlib,sys,ctypes as ct
from solver.emit import emit
from rank import deltas

def wide_init():
    import wide
    lib=ct.CDLL(str(Path('fast_meet.so').resolve()))
    fn=lib.hash_pairsearch
    P=ct.POINTER(ct.c_uint32);I=ct.c_int;A=ct.POINTER(I)
    fn.argtypes=[P,P,I,P,P,I,I,I,I,A,A];fn.restype=I
    wide.fn=fn
    return wide

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def compile_all(folder,plan47=None,plan38=None):
    f=Path(folder)
    z=np.load(f/'submission.npz',allow_pickle=False)
    b=int(z['brot'])
    out=[]
    ds=deltas(z['angle_words'])
    if b>=9:
        wide=wide_init()
        dest=Path(folder+'.local')
        dest.mkdir(exist_ok=True)
    for k,d in enumerate(ds):
        nm=f'angle_k_{k}.plan'
        if b==7:
            choices=[Path(p)/nm for p in (plan47,plan38) if p is not None and (Path(p)/nm).is_file()]
            assert choices
            plan=min(choices,key=lambda p:sum(l.startswith('s ') for l in p.read_text().splitlines()))
            gen={'method':'3+8' if plan38 and plan.parent==Path(plan38) else '4+7'}
        elif 9<=b<=12:
            plan=dest/nm
            gen=wide.compile_plan(d,b,plan)
        else:raise ValueError(b)
        cir=emit(plan,b)
        file=f/f'angle_k_{k}.kmb'
        cir.to_file(file,format='kmb')
        ccx=cir.operation_statistics().num_toffoli_like
        assert ccx==sum(l.startswith('s ') for l in plan.read_text().splitlines())
        row=dict(k=k,ccx=ccx,qubits=cir.num_qubits,ops=len(cir),sha256=sha(file),plan_hash=sha(plan),generation=gen)
        out.append(row)
        print(k,ccx,cir.num_qubits,gen,flush=True)
    stats=dict(ccx=sum(q['ccx'] for q in out),loaders=out,word_bits=b)
    assert len(out)==15 and max(row['qubits'] for row in out)<=128
    Path(folder+'.compile.json').write_text(json.dumps(stats,indent=2)+'\n')
    print('CCX per pass',stats['ccx'],flush=True)
if __name__=='__main__':compile_all(*sys.argv[1:])
