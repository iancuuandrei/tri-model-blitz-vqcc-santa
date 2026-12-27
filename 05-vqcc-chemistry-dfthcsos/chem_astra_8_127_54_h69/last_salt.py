# SPDX-License-Identifier: Apache-2.0
"""Independent final salt worker and receipt assembly when the first two runs have finished."""
import time,sys,hashlib,json
from pathlib import Path
from dfthcsos import verify as official
from dfthcsos.scoreinfra.circuits import initial_seed,submission_sha256
from qualify import sha
import kickmix as km
import numpy as np
from emit import prove

def run(name):
    folder=Path(name)
    salts=['fe76-h69-53089','fe76-h69-81757','fe76-h69-98561']
    proof=json.loads(Path(name+'.proof.json').read_text())
    family=[folder/f'angle_k_{k}.kmb' for k in range(15)]+[folder/'submission.npz']
    hashes={p.name:sha(p) for p in family}
    d=np.load(family[-1])
    delta=d['angle_words'].reshape(-1,15,5).transpose(1,0,2).copy()
    delta[1:]^=delta[:-1]
    circuits=[]
    for k,f in enumerate(family[:-1]):
        p=proof['loaders'][k]
        assert p['sha256']==hashes[f.name]
        c=km.Circuit.from_file(f,format='kmb')
        assert all(p[key]==val for key,val in prove(c,delta[k]).items())
        circuits.append(c)
    digest=submission_sha256(circuits,family[-1],d['tree_edges'])
    salt=salts[-1]; seed=int(initial_seed(digest,salt)); st=time.time()
    print('start',digest,salt,flush=True)
    try:row=official.verify(folder,salt=salt)
    except AssertionError as ex:row={'status':'FAIL','error':str(ex),'score':None}
    row.update(salt=salt,seed=seed,seconds=time.time()-st)
    print(row,flush=True)
    Path(name+'.independent-last.json').write_text(json.dumps(row,indent=2))
    assert hashes=={p.name:sha(p) for p in family}
    records=[]
    for s in salts[:2]:
        path=Path(name+'.'+s+'.json')
        if not path.exists():
            print('waiting for prior salt',s,flush=True)
            while not path.exists():time.sleep(5)
            time.sleep(.5)
        other=json.loads(path.read_text())
        assert other['salt']==s and other['seed']==initial_seed(digest,s)
        assert other['status']==row['status'] and other.get('error')==row.get('error')
        records.append(other)
    records.append(row)
    assert len({a['seed'] for a in records})==3
    assert hashes=={p.name:sha(p) for p in family}
    Path(name+'.'+salt+'.json').write_text(json.dumps(row,indent=2))
    report=dict(results=records,canonical_sha256=digest,sha256=hashes,official_verifier_sha256=sha(official.__file__),admitted=row['status']=='PASS')
    Path(name+'.receipt.json').write_text(json.dumps(report,indent=2))
    print('done',digest)
if __name__=='__main__':run(sys.argv[1])
