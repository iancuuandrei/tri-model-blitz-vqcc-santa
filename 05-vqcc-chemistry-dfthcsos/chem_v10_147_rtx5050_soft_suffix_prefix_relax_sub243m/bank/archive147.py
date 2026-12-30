# SPDX-License-Identifier: Apache-2.0
"""Verify the ZIP contents in a new directory without the compiler's side files."""
import guard143 as g
g.setup_apache_paths()
import rss144,sys,os,json,zipfile,tempfile,hashlib
from pathlib import Path
from dfthcsos import verify as official
rss144.refresh()
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and 'torch' not in sys.modules
P=g.WORK_DIR.parent
package=P/'best.zip'; recorded=json.loads((P/'official.json').read_text())
assert g.sha256_file(official.__file__)==recorded['verifier_file']
items=['tree_edges.npy','submission.npz','NOTICE','LICENSE']+['angle_k_'+str(j)+'.kmb' for j in range(15)]
with tempfile.TemporaryDirectory(dir=g.WORK_DIR/'_tmp') as tmp:
    f=Path(tmp)
    with zipfile.ZipFile(package) as ar:
        assert sorted(ar.namelist())==sorted(items) and ar.testzip() is None
        for item in items:(f/item).write_bytes(ar.read(item))
    result=official.verify(f,tree_edges=f/'tree_edges.npy',format='kmb',shots_per_address=64,salt='')
    assert result['status']=='PASS'
    assert all(result[k]==recorded[k] for k in ('submission_sha256','verified_shots','num_qubits','num_circuits','toffoli_count','score','metrics','resources'))
    receipt=dict(source='best.zip',zip_sha256=g.sha256_file(package),peak_rss=g.peak_rss_bytes(),official_verifier_sha256=recorded['verifier_file'],matched_compiled_result=True,files=items,verified=result)
    g.safe_dump_json(g.WORK_DIR/'receipts'/'archive147.json',receipt)
    print(result['status'],result['score'],result['submission_sha256'],g.peak_rss_bytes(),flush=True)
