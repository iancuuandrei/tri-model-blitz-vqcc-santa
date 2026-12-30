# SPDX-License-Identifier: Apache-2.0
"""Fresh unmodified FCIDUMP parse per verification batch, with exact quantitative gates."""
from receipt92 import *
import shutil,zipfile
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and 'torch' not in sys.modules
checkenv()
assert PINS==dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),shifts=digest(ref.PACKAGED_FIXED_SHIFTS),checker=digest(dm.__file__),reference=digest(ref.__file__))
inputs=ref.load_reference(ref.check_fcidump()),ref.load_fixed_shifts()
for target in sys.argv[1:]:
 shape,name=target.split('/')
 run=HERE/'work'/target
 best=json.loads((run/'done.json').read_text())
 assert best['passes'] and digest(HERE/best['path'])==best['sha256']
 label=shape+'_'+name
 folder=HERE/'compiled'/label
 folder.mkdir(exist_ok=True,parents=True)
 dest=folder/'submission.npz'
 shutil.copyfile(HERE/best['path'],dest)
 with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None and len(z.namelist())==8
    (folder/'tree_edges.npy').write_bytes(z.read('tree_edges.npy'))
 rec=table(dest,inputs)
 assert rec['sha256']==best['sha256'] and rec['passes']
 diff={k:float(rec['official'][k]-v) for k,v in best['official'].items() if k!='gap_in_domain'}
 assert max(map(abs,diff.values()))<1e-8,diff
 rec.update(name=label,metrics=rec['official'],chemistry_pass=True,raw_FCIDUMP=str(ref.PACKAGED_FCIDUMP),reference_reparsed=True,search_difference=diff,peak_rss=peak_rss())
 (HERE/'receipts').mkdir(exist_ok=True)
 savejson(HERE/'receipts'/(label+'.raw.json'),rec)
 print(label,rec['metrics'],rec['peak_rss'],flush=True)
