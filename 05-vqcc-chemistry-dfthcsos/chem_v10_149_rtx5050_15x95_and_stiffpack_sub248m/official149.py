# SPDX-License-Identifier: Apache-2.0
"""Fresh unmodified Windows verify(), using the official default salt and 64 shots."""
import guard143 as guard
guard.setup_apache_paths()
import os,sys,json,zipfile,io,math
from pathlib import Path
import numpy as np
from dfthcsos import verify as official
from guard140 import WORK_DIR as ROOT,sha256_file as sha,peak_rss_bytes,safe_dump_json as save
from legacy134.pack import bundle
def run(name):
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and "torch" not in sys.modules
    folder=ROOT/'compiled'/name
    receipts=ROOT/'receipts'
    raw=json.loads((receipts/(name+'.raw.json')).read_text())
    cm=json.loads((receipts/(name+'.compiled.json')).read_text())
    native=json.loads((receipts/(name+'.native.json')).read_text())
    assert native['native_faults_rejected']==30
    assert raw['sha256']==cm['raw_sha']==sha(folder/'submission.npz')
    prove=cm['family']
    import rss144
    rss144.refresh()
    result=official.verify(folder,tree_edges=folder/'tree_edges.npy',format='kmb',shots_per_address=64,salt="")
    assert result['status']=='PASS' and result['num_circuits']==15 and result['num_qubits']==405
    assert result['verified_shots']==64*prove['A']
    assert result['submission_sha256']==prove['submission_or_family_sha256']==native['submission_sha256']
    assert result['resources']['angles_qubits']<=128 and result['resources']['heuristic_toffoli']==raw['resources']['T_nl']
    assert all(abs(result['metrics'][k]-v)<1e-8 for k,v in raw['metrics'].items())
    assert raw['chemistry_pass'] and result['metrics']['gap_in_domain']
    assert abs(result['score']-result['num_qubits']*result['toffoli_count']*result['lambda_eff'])<1e-6
    assert result['score']==official.score_from_metrics(result['metrics'],result['resources'])
    result.update(name=name,verifier_file=sha(official.__file__),salt="",peak_rss=peak_rss_bytes(),claim="VERIFIED")
    print(json.dumps(result),flush=True)
    save(receipts/(name+'.official.json'),result)
    if result['score']<255449772.34824422:
        parts={'submission.npz':(folder/'submission.npz').read_bytes()}
        for k,r in enumerate(prove['records']):
            key=f'angle_k_{k}.kmb'
            assert sha(folder/key)==r['sha256']==native['loader_sha256'][key]
            parts[key]=(folder/key).read_bytes()
        parts['tree_edges.npy']=(folder/'tree_edges.npy').read_bytes()
        parts['LICENSE']=(ROOT/'LICENSE').read_bytes()
        parts['NOTICE']=b'FeMoCo76o113e. Modified for #149, numerical fit based on #147, optimized schedules from #148 and #143 under Apache-2.0.\n'+b'\n'.join((ROOT/x).read_bytes() for x in ('NOTICE148','NOTICE','NOTICE101','NOTICE106','legacy134/NOTICE'))
        payload=bundle(parts.items())
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            assert len(z.namelist())==19 and z.testzip() is None and all(z.read(k)==b for k,b in parts.items())
        (folder/'verified.zip').write_bytes(payload)
        dest=ROOT/'best.zip'
        if not dest.exists() or result['score']<json.loads((receipts/'best.json').read_text())['score']:
            dest.write_bytes(payload)
            save(receipts/'best.json',dict(name=name,score=result['score'],sha256=sha(dest),members={k:guard.sha256_bytes(b) for k,b in parts.items()}))
if __name__=='__main__':run(sys.argv[1])





