# SPDX-License-Identifier: Apache-2.0
"""Run the unmodified official API with explicit independent salts, including rejected candidates."""
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
from dfthcsos import verify as official
from dfthcsos.scoreinfra.circuits import initial_seed,submission_sha256
from qualify import sha
from emit import prove
from chem import N,step,decode
import kickmix as km
def run(folder):
    folder=Path(folder); proof=json.loads(Path(str(folder)+'.proof.json').read_text())
    family=[folder/f'angle_k_{k}.kmb' for k in range(15)]+[folder/'submission.npz']
    hashes={p.name:sha(p) for p in family}
    z=np.load(family[-1]);table=z['angle_words']
    assert np.all((table>>6)==((table>>5)&1))
    u=decode(table[N:]*step,z['tree_edges']).reshape(z['U'].shape)
    assert np.max(abs(u-z['U']))<1e-13
    delta=table.reshape(-1,15,5).transpose(1,0,2).copy()
    delta[1:]^=delta[:-1]
    decoded=[]
    for k,path in enumerate(family[:-1]):
        p=proof['loaders'][k]
        assert p['sha256']==hashes[path.name]
        decoded.append(km.Circuit.from_file(path,format='kmb'))
        q=prove(decoded[-1],delta[k])
        assert all(p[a]==b for a,b in q.items())
    print('proof passed',folder,proof['ccx_per_pass'],proof['max_qubits'],flush=True)
    digest=submission_sha256(decoded,family[-1],z['tree_edges'])
    records=[]
    for salt in ['fe76-h69-53089','fe76-h69-81757','fe76-h69-98561']:
        st=time.time()
        try:
            row=official.verify(folder,salt=salt)
        except AssertionError as ex:
            row={'status':'FAIL','error':str(ex),'score':None}
        row.update(salt=salt,seed=int(initial_seed(digest,salt)),seconds=time.time()-st)
        print('official',row,flush=True)
        records.append(row)
        Path(str(folder)+'.'+salt+'.json').write_text(json.dumps(row,indent=2))
    assert hashes=={p.name:sha(p) for p in family}
    assert len({r['status'] for r in records})==1
    assert len({r['score'] for r in records})==1
    if records[0]['status']=='PASS':
        assert all(r['verified_shots']==len(table)*64 for r in records)
        assert len({initial_seed(r['submission_sha256'],r['salt']) for r in records})==3
    assert len({r['seed'] for r in records})==3
    report=dict(results=records,canonical_sha256=digest,sha256=hashes,official_verifier_sha256=sha(official.__file__),admitted=records[0]['status']=='PASS')
    Path(str(folder)+'.receipt.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':run(sys.argv[1])
