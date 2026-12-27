# SPDX-License-Identifier: Apache-2.0
"""Call the official verifier in a bounded serial run on immutable reserved salts."""
import hashlib,json,sys,resource,zipfile,os,time
from pathlib import Path
import numpy as np
from dfthcsos import verify as V
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(f,d):Path(f).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def admit(folder):
    assert __debug__ and sha(V.__file__)=='0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'
    src=Path(folder)
    fs=sorted(src.glob('*.kmb'))+[src/'submission.npz']
    hashes={p.name:sha(p) for p in fs}
    proof=json.loads(Path(folder+'.proof.json').read_text())
    count=(74+proof['words'])//proof['words']
    assert not proof['synthetic'] and len(fs)==count+1 and len(proof['loaders'])==count
    assert proof['mutations_rejected']>=240 and len(os.sched_getaffinity(0))<=2 and resource.getrlimit(resource.RLIMIT_AS)[0] <= 3*2**30
    for row in proof['loaders']:
        assert row['sha256']==hashes["angle_k_%d.kmb"%row['k']]
        assert row['qubits']<=128 and row['word_controls']==row['z_pow']==0
        assert row['clean_workspace'] and row['phase_coefficients_zero']
    n=76+int(np.prod(np.load(fs[-1])['U'].shape[:2]))
    salts=('sa10_winter_A_389197','sa10_winter_B_517883','sa10_winter_C_792677')
    out=[]
    per_salt=(76,76,77) if proof['brot']<=11 else (64,64,64)
    for salt,shots in zip(salts,per_salt):
        start=time.monotonic()
        print('verifying',folder,salt,flush=True)
        a=V.verify(src,salt=salt,shots_per_address=shots)
        assert a['verified_shots']==shots*n and a['status']=='PASS'
        assert a['resources']['angles_toffoli_per_pass']==proof['ccx_per_pass']
        assert a['resources']['angles_qubits']==proof['max_qubits']
        assert V.passes_accuracy(a['metrics']) and a['lambda_eff'] < 47.5
        assert max(a['metrics']['error_1'],a['metrics']['error_2']) < 0.020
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
        assert len(z.namelist())==count+1 and z.testzip() is None
        assert all(hashlib.sha256(z.read('dfthcsos/'+p)).hexdigest()==v for p,v in hashes.items())
    cpus=sorted(os.sched_getaffinity(0))
    record=dict(folder=folder,hashes=hashes,sha256=sha(dest),official_sha256=sha(V.__file__),cpus=cpus,
                salts=salts,shots_per_salt=per_salt,score=out[0]['score'],submission_sha256=out[0]['submission_sha256'],peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                total_shots=sum(a['verified_shots'] for a in out),address_space_limit=resource.getrlimit(resource.RLIMIT_AS)[0])
    write(folder+'.receipt.json',record)
    print(record,flush=True)
    # At A=1024 the historical 234048 count is not an integer multiple of A.
    # A separate fourth salt rounds upward to a whole additional per-address sample.
    if record['total_shots']<234048:
        shots=(234048-record['total_shots']+n-1)//n
        a=V.verify(src,salt='sa10_extra_D_178259',shots_per_address=shots)
        assert a['verified_shots']==shots*n and a['status']=='PASS'
        assert a['submission_sha256']==record['submission_sha256'] and a['score']==record['score']
        write(folder+'.supplement.json',dict(salt='sa10_extra_D_178259',shots_per_address=shots,
            verified_shots=a['verified_shots'],combined_shots=record['total_shots']+a['verified_shots'],
            peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,report=a))
        print('additional shots',a['verified_shots'],flush=True)
if __name__=='__main__':admit(sys.argv[1])



