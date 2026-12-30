# SPDX-License-Identifier: Apache-2.0
"""Call the official verifier in a bounded serial run on immutable reserved salts."""
import hashlib,json,sys,resource,zipfile,os,time
from pathlib import Path
import numpy as np
from dfthcsos import verify as V
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(f,d):Path(f).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def admit(folder):
    assert __debug__
    src=Path(folder)
    fs=sorted(src.glob('*.kmb'))+[src/'submission.npz']
    hashes={p.name:sha(p) for p in fs}
    proof=json.loads(Path(folder+'.proof.json').read_text())
    assert len(fs)==16 and len(proof['loaders'])==15
    for row in proof['loaders']:
        assert row['sha256']==hashes["angle_k_%d.kmb"%row['k']]
        assert row['qubits']<=128 and row['word_controls']==row['z_pow']==0
        assert row['clean_workspace'] and row['phase_coefficients_zero']
    n=76+int(np.prod(np.load(fs[-1])['U'].shape[:2]))
    salts=('Fe76_bliss_A_7381','Fe76_bliss_B_1697','Fe76_bliss_C_4969')
    out=[]
    for salt in salts:
        start=time.monotonic()
        print('verifying',folder,salt,flush=True)
        a=V.verify(src,salt=salt)
        assert a['verified_shots']==64*n and a['status']=='PASS'
        assert a['resources']['angles_toffoli_per_pass']==proof['ccx_per_pass']
        assert a['resources']['angles_qubits']==proof['max_qubits']
        assert V.passes_accuracy(a['metrics'])
        assert a['score']==a['lambda_eff']*a['toffoli_count']*a['num_qubits']
        write(folder+'.'+salt+'.json',a)
        print(salt,a['score'],a['metrics'],round(time.monotonic()-start,1),'sec',flush=True)
        out.append(a)
    assert len(set(z['submission_sha256'] for z in out))==1 and len(set(z['score'] for z in out))==1
    assert {p.name:sha(p) for p in fs}==hashes
    dest=Path(folder+'.zip')
    with zipfile.ZipFile(dest,'w') as archive:
        for p in fs:
            ent=zipfile.ZipInfo('dfthcsos/'+p.name,(2026,12,26,0,0,0))
            ent.compress_type=zipfile.ZIP_DEFLATED
            ent.external_attr=0o100644<<16
            archive.writestr(ent,p.read_bytes())
    with zipfile.ZipFile(dest) as z:
        assert len(z.namelist())==16 and z.testzip() is None
        assert all(hashlib.sha256(z.read('dfthcsos/'+p)).hexdigest()==v for p,v in hashes.items())
    cpus=sorted(os.sched_getaffinity(0))
    record=dict(folder=folder,hashes=hashes,sha256=sha(dest),official_sha256=sha(V.__file__),cpus=cpus,
                salts=salts,score=out[0]['score'],submission_sha256=out[0]['submission_sha256'],peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                total_shots=sum(a['verified_shots'] for a in out),address_space_limit=resource.getrlimit(resource.RLIMIT_AS)[0])
    write(folder+'.receipt.json',record)
    print(record,flush=True)
if __name__=='__main__':admit(sys.argv[1])
