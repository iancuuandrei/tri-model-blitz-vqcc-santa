# SPDX-License-Identifier: Apache-2.0
"""Verify the immutable family on independent salts. Read the packaged reference for each call."""
from pathlib import Path
import hashlib,json,sys,time,zipfile
import numpy as np
from dfthcsos import verify as official
from emit import prove
import kickmix as km
from chem import N,step,decode,pack

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def qualify(folder):
    folder=Path(folder)
    d=dict(np.load(folder/'submission.npz'))
    words=d['angle_words'].astype(np.int64)
    assert np.all((0<=words)&(words<128))
    assert np.max(np.abs(decode(step*words[N:],d['tree_edges']).reshape(d['U'].shape)-d['U']))<1e-13
    delta=words.reshape(len(words),15,5).transpose(1,0,2).copy()
    delta[1:]^=delta[:-1]
    family=[folder/f'angle_k_{k}.kmb' for k in range(15)]
    proofs=json.loads(Path(str(folder)+'.proof.json').read_text())
    for k,f in enumerate(family):
        assert sha(f)==proofs['loaders'][k]['sha256']
        actual=prove(km.Circuit.from_file(f,format='kmb'),delta[k])
        assert all(proofs['loaders'][k][key]==v for key,v in actual.items())
    print('Independent deserialization proof complete',flush=True)
    family.append(folder/'submission.npz')
    manifest={f.name:sha(f) for f in family}
    results=[]
    for salt in ('','fe76-source-xor-a','fe76-source-xor-b'):
        start=time.time()
        print('Verifying',repr(salt),flush=True)
        result=official.verify(folder,salt=salt)
        assert result['status']=='PASS'
        assert result['verified_shots']==len(words)*64
        assert result['resources']['angles_toffoli_per_pass']==proofs['ccx_per_pass']
        assert result['num_circuits']==15 and result['brot']==7 and result['batch_size']==5
        assert result['resources']['angles_qubits']<=128
        assert result['score']==result['lambda_eff']*result['toffoli_count']*result['num_qubits']
        assert official.passes_accuracy(result['metrics'])
        results.append(result)
        Path(str(folder)+'.'+(salt or 'default')+'.json').write_text(json.dumps(result,indent=2)+'\n')
        print(salt,'PASS',result['score'],result['metrics'],'time',time.time()-start,flush=True)
    assert all(r['submission_sha256']==results[0]['submission_sha256'] and r['score']==results[0]['score'] for r in results)
    assert manifest=={f.name:sha(f) for f in family}
    target=Path(str(folder)+'.zip')
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in family:
            info=zipfile.ZipInfo('dfthcsos/'+f.name,(2026,12,25,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=0o100644<<16
            z.writestr(info,f.read_bytes())
    with zipfile.ZipFile(target) as z:
        assert len(z.namelist())==16 and z.testzip() is None
        assert all(hashlib.sha256(z.read('dfthcsos/'+f)).hexdigest()==v for f,v in manifest.items())
    receipts=dict(canonical_sha256=results[0]['submission_sha256'],sha256=manifest,
        zip_sha256=sha(target),salts=['','fe76-source-xor-a','fe76-source-xor-b'],
        total_shots=sum(r['verified_shots'] for r in results),official_verifier_sha256=sha(official.__file__))
    Path(str(folder)+'.receipt.json').write_text(json.dumps(receipts,indent=2)+'\n')
    import resource
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert rss < 3*1024*1024
    print('MaxRSS KiB',rss)
    print('Verified archive',sha(target),flush=True)
if __name__=='__main__':qualify(sys.argv[1])
