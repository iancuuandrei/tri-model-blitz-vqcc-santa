# SPDX-License-Identifier: Apache-2.0
"""Verify each other passing H1 fit. All use identical CLI words."""
from pathlib import Path
import numpy as np, shutil,sys,json,hashlib,subprocess
name=sys.argv[1]
assert name in ('floor1','floor4')
r=json.loads(Path('receipts',name+'.raw.json').read_text())
src=Path(r['path'])
assert r['chemistry_pass'] and r['metrics']['lambda_eff']*405*13437<255449772.34824422
assert hashlib.sha256(src.read_bytes()).hexdigest()==r['sha256']
folder=Path('compiled')/name
folder.mkdir(exist_ok=True,parents=True)
shutil.copyfile(src,folder/'submission.npz')
z=np.load(src)
for k in ('angle_words','tree_edges'):assert np.array_equal(z[k],np.load('compiled/H1fit/submission.npz')[k])
np.save(folder/'tree_edges.npy',z['tree_edges'])
orig=Path('compiled/H1fit/cli')
manifest=json.loads((orig/'compile_manifest.json').read_text())
assert manifest['words_sha256']==hashlib.sha256(z['angle_words'].tobytes()).hexdigest()
shutil.copytree(orig,folder/'cli',dirs_exist_ok=True)
(folder/'cli/reuse.json').write_text(json.dumps(dict(source=str(orig),manifest_sha256=hashlib.sha256((orig/'compile_manifest.json').read_bytes()).hexdigest(),words=manifest['words_sha256'],table=r['sha256'])))
for module in ['family149.py','faults144.py','official149.py']:
    subprocess.run([sys.executable,'-B','-u',module,name],check=True)

