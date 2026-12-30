# SPDX-License-Identifier: Apache-2.0
"""Fresh official replay of the exact 19 members in best.zip, in memory against compiled_best."""
from guard126 import ROOT,ref,sha256_file,peak_rss_bytes
from dfthcsos import verify as v
import json,zipfile,numpy as np
def check():
    path=ROOT/'compiled_best'
    r=json.loads((ROOT/'results.json').read_text(encoding='utf8'))
    assert sha256_file(ROOT/'best.zip')==r['zip_sha256']
    with zipfile.ZipFile(ROOT/'best.zip') as f:
        assert len(f.namelist())==19 and f.testzip() is None
        for n in f.namelist():
            assert '/' not in n and chr(92) not in n
            assert f.read(n)==(path/n).read_bytes()
    npz=path/'submission.npz'
    edges=np.load(path/'tree_edges.npy',allow_pickle=False)
    params=ref.load_factorization(npz)
    params.update(ref.load_fixed_shifts())
    w,W,S,beta=v.native_inputs(params)
    fci=ref.check_fcidump()
    assert sha256_file(fci)==r['pins']['FCIDUMP']
    raw=ref.load_reference(fci)
    for z in raw.values():
        if isinstance(z,np.ndarray):z.flags.writeable=False
    inp=v.SubmissionInputs(factorization_file=npz,params=params,ref=raw,w=w,W=W,S=S,beta_1=beta,energy_upper=ref.UPPER_ENERGY)
    z=v.evaluate_circuits(inp,path,edges,shots_per_address=64,salt='129-package')
    assert v.rejection_reason(z['metrics'],z['resources']) is None
    assert z['submission_sha256']==r['records'][r['champion']]['canonical']
    assert z['metrics']['E_gap']>=3.914912 and abs(z['score']-r['score'])<1.e-5
    print(json.dumps(dict(status='PASS',salt='129-package',score=z['score'],canonical=z['submission_sha256'],zip_sha256=r['zip_sha256'],shots=int(z['verified_shots']),peak_rss=peak_rss_bytes()),indent=2))
if __name__=='__main__':check()
