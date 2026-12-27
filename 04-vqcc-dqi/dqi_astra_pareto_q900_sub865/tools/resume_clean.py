# SPDX-License-Identifier: Apache-2.0
"""Continue a clean build after an interrupted emission. Verify existing input products first."""
from pathlib import Path
import hashlib, json, os, sys, time, subprocess, zipfile, ctypes
w=Path(__file__).resolve().parents[1]
d=w/'clean'
e=w/'evidence'
stage=d/'stack'
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
archive=w/'source.zip'
expected=read(e/'archive.json')['sha256']
assert sha(archive)==expected
with zipfile.ZipFile(archive) as z:
    assert z.read('SHA256SUMS')==(d/'SHA256SUMS').read_bytes()
    for line in z.read('SHA256SUMS').decode().splitlines():
        h,n=line.split('  ',1)
        assert sha(d/n)==h==hashlib.sha256(z.read(n)).hexdigest(),n
with zipfile.ZipFile(d/'vendor/dqi_source.zip') as z:
    for m in z.infolist():
        if m.is_dir():continue
        assert (stage/'conf_build'/m.filename).read_bytes()==z.read(m),m.filename
km=w/'tmp/local_builder'
ext=km/'kickmix.cp313-win_amd64.pyd'
assert sha(ext)=='a7529c134c6b20202f37384421c928c328144cbfdccd047ca580eb1013235e1e'
off=w.parents[1]/'data/official'
bundle=stage/'conf_build/dqi_source/src/pro1_controller_bundle/1_task'
assert sha(bundle/'official/kickmix.so')==sha(off/'kickmix/kickmix.so')=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
assert sha(bundle/'verifiers/dqi/verify_submission_dqi.py')==sha(off/'verifiers/dqi/verify_submission_dqi.py')=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
for stem in ['before','after']:
    for i in range(-1,8):
        name=f'{stem}{i}.kmb'
        assert sha(d/'jet'/name)==sha(w/'src/jet'/name)
assert read(d/'jet/interfaces.json')==read(w/'src/jet/interfaces.json')
assert not (e/'rebuild.json').exists()
print('Checked the archive, clean source tree, external dependencies and 18 existing macros.',flush=True)
env=dict(os.environ,TMP=str(d/'tmp'),TEMP=str(d/'tmp'),PYTHONDONTWRITEBYTECODE='1',
         PYTHONHASHSEED='0',PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
         OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',DQI_TRACE='0',WIDTH='889',
         PYTHONPATH=os.pathsep.join(map(str,[km,d/'vendor/scripts',d])))
def execute(name,cmd):
    path=e/(name+'.log')
    with path.open('xb') as f:
        p=subprocess.Popen([sys.executable,'-Bu',*cmd],cwd=d,env=env,stdout=f,stderr=subprocess.STDOUT)
        print(time.asctime(),name,p.pid,flush=True)
        status=p.wait()
    if status:
        print(path.read_text(encoding='utf-8',errors='replace')[-2400:])
        raise SystemExit(status)
if not (stage/'full.kmb').exists():
    assert not (stage/'lowering.json').exists() and not list((stage/'local').iterdir())
    execute('clean-emit',['stack/code/component.py','--src',str(stage/'conf_build'),'--official',str(off),'--out',str(stage),'fullnp'])
assert sha(stage/'full.kmb')==sha(w/'src/stack/full.kmb')
if not (stage/'lowering.json').exists():
    assert not list((stage/'local').iterdir())
    execute('clean-lower',['local_lower.py','stack'])
a=read(w/'src/stack/lowering.json')
b=read(stage/'lowering.json')
orig=w/'src'/a['selected']; rebuilt=d/b['selected']
assert a['sha256']==b['sha256']==sha(orig)==sha(rebuilt)
assert orig.stat().st_size==rebuilt.stat().st_size
with orig.open('rb') as i,rebuilt.open('rb') as j:
    while True:
        t=i.read(1<<20)
        assert t==j.read(1<<20)
        if not t:break
receipt=dict(sha256=a['sha256'],archive=expected,bytes=orig.stat().st_size,byte_equal=True,
        first=orig.relative_to(w).as_posix(),second=rebuilt.relative_to(w).as_posix(),raw_sha256=sha(stage/'full.kmb'),
        native_builder_sha256=sha(ext),archive_members_rehashed=True,macro_count=18,
        method='The existing fresh extraction and completed macros were checked. Interrupted full emission restarted from source, followed by new lowering and a byte-for-byte comparison.')
with (e/'rebuild.json').open('x') as out:json.dump(receipt,out,indent=2)
print(receipt)

