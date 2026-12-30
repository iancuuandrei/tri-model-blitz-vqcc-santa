# SPDX-License-Identifier: Apache-2.0
"""Gate the one selected scale endpoint, then race schedules for its words."""
from pathlib import Path
import numpy as np, json,shutil,hashlib,subprocess,sys,os
root=Path.cwd()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(*a):
    print(a,flush=True)
    subprocess.run([sys.executable,'-u','-B',*a],check=True)
name='scale149'
folder=Path('compiled')/name
folder.mkdir(parents=True,exist_ok=True)
src=Path('exports/rescaled.npz')
assert not (folder/'submission.npz').exists() or sha(src)==sha(folder/'submission.npz')
shutil.copyfile(src,folder/'submission.npz')
z=np.load(src)
for k in ('angle_words','tree_edges'):
    assert np.array_equal(z[k],np.load('compiled/H1fit/submission.npz')[k])
np.save(folder/'tree_edges.npy',z['tree_edges'])
run('raw149.py',name+'='+str(folder/'submission.npz'))
rec=json.loads(Path('receipts/scale149.raw.json').read_text())
assert rec['chemistry_pass'] and rec['sha256']==sha(src)
assert abs(rec['metrics']['lambda_eff']-json.loads(Path('receipts/rescale.json').read_text())['best'][0])<1.e-9
# Reuse the CLI's word-level result only upon a byte-exact hit. Rebind the family
# receipt to the new table through a fresh native, fault and official replay.
cli=folder/'cli'
cli.mkdir(exist_ok=True)
orig=Path('compiled/H1fit/cli')
manifest=json.loads((orig/'compile_manifest.json').read_text())
assert manifest['words_sha256']==hashlib.sha256(z['angle_words'].tobytes()).hexdigest()
assert manifest['selected_batches']==list(range(15))
for k,r in enumerate(manifest['records']):
    f=orig/r['kmb']
    assert sha(f)==r['verify']['sha256']
    shutil.copyfile(f,cli/f.name)
shutil.copyfile(orig/'compile_manifest.json',cli/'compile_manifest.json')
(cli/'reuse.json').write_text(json.dumps(dict(source=str(orig),manifest_sha256=sha(orig/'compile_manifest.json'),words=manifest['words_sha256'],table=sha(src),reason='Identical CLI input words. New native validation and official scoring below.'),indent=2))
for module in ['family149.py','faults144.py','official149.py']:run(module,name)

