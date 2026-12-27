# SPDX-License-Identifier: Apache-2.0
"""Decode each serialized KMB with Kickmix, then stream it to the AVX interpreter."""
from pathlib import Path
import numpy as np
import kickmix as km
import subprocess,json,sys,hashlib
def run(folder):
    p=Path(folder)
    f=np.load(p/'submission.npz')
    t=f['angle_words']
    b=int(f['brot'])
    a=len(t)
    ns=(a-1).bit_length()
    proof=json.loads(Path(folder+'.proof.json').read_text())
    assert hashlib.sha256((p/'submission.npz').read_bytes()).hexdigest()==proof['submission_npz_sha256']
    program=subprocess.Popen(['./avxproof'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    stream=program.stdin
    print(a,b,ns,15,file=stream)
    np.savetxt(stream,t,fmt='%d')
    for k in range(15):
        file=p/f'angle_k_{k}.kmb'
        assert hashlib.sha256(file.read_bytes()).hexdigest()==proof['loaders'][k]['sha256']
        c=km.Circuit.from_file(file,format='kmb')
        ops=[]
        for line in str(c).splitlines():
            tok=line.split()
            if not tok or tok[0] in ('REGISTER','APPEND_TO_REGISTER'):continue
            kind,rest=tok[0],tok[1:]
            op={'X':'X','CX':'C','CCX':'T','HMR':'M','CZ':'Z'}[kind]
            m=-1
            if op in ('M','Z'):
                assert rest[-1].startswith('b')
                m=int(rest.pop()[1:])
            if op=='Z':assert rest.pop()=='if'
            assert all(q.startswith('q') for q in rest)
            qs=[int(q[1:]) for q in rest]
            assert len(qs)=={'X':1,'C':2,'T':3,'M':1,'Z':2}[op]
            ids=(qs+[0,0])[:2]+[qs[-1],m]
            ops.append(op+' '+' '.join(str(x) for x in ids))
        print(c.num_qubits,len(ops),file=stream)
        stream.write('\n'.join(ops)+'\n')
    stream.close()
    report=program.stdout.read()
    assert program.wait()==0
    data=json.loads(report)
    assert data['ccx_per_pass']==proof['ccx_per_pass'] and data['width']==proof['width']
    data['hashes']=[row['sha256'] for row in proof['loaders']]
    Path(folder+'.cpp_prove.json').write_text(json.dumps(data,indent=2)+'\n')
    print(report,flush=True)
if __name__=='__main__':run(sys.argv[1])
