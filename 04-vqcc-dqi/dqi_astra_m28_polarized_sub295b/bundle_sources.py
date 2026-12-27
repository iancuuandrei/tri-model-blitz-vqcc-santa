# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import json,shutil,hashlib,os
root=Path(__file__).resolve().parent
dest=root/'focus'
src=root/'tmp/native_src'
d={}
def put(p,rel):
    path=dest/'native_sources'/rel
    data=p.read_bytes()
    text=data.decode('utf-8')
    assert '\x00' not in text
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(data)
    d[rel.as_posix()]=hashlib.sha256(data).hexdigest()
for p in (src/'src').rglob('*'):
    if p.is_file():put(p,p.relative_to(src))
put(src/'setup.py',Path('setup.py'))
put(Path(os.environ['QR'])/'LICENSE',Path('LICENSE'))
(dest/'native_hashes.json').write_text(json.dumps(d,sort_keys=True,indent=2))
from prepare import write,replace
p=dest/'pack.py'
s=p.read_text()
s=replace(s,'apply_jet bind_witness','build_native apply_jet bind_witness')
s=replace(s,'seams site_audit','seams test_seams site_audit')
s=replace(s,'guard_replay.rs rng.rs','guard_replay.rs rng.rs native_hashes.json')
s=replace(s,'    names+=list(files)','''    names+=list(files)
    native=json.loads((here/'native_hashes.json').read_text())
    names+=['native_sources/'+k for k in native]
    assert all(hashlib.sha256((here/'native_sources'/k).read_bytes()).hexdigest()==v for k,v in native.items())''')
write(p,s)
p=dest/'native_emit.py'
s=p.read_text()
s=s[:s.index('        f.write_text(source.replace(')]+'''        f.write_text(source.replace("\\\\nimport resource\\\\n","\\\\nif __import__('sys').platform!='win32':import resource\\\\n"),newline="\\\\n")
'''+s[s.index('component=Path(args[0])'):]
write(p,s)
p=dest/'rebuild.ps1'
s=p.read_text().replace('[switch]$Verify,[switch]$ReplaySearch,[switch]$Prepared','[switch]$Verify,[switch]$ReplaySearch,[switch]$Native,[switch]$Prepared,[string]$NativeDir')
s=replace(s,"& $Python -Bu test_changes.py","& $Python -Bu test_seams.py > receipts/seams.json\nTest-CompilerProcess 'polynomial handoffs'\n& $Python -Bu test_changes.py")
i=s.index('wsl.exe -e bash limit.sh bash emit.sh');j=s.index('$member=',i)
s=s[:i]+'''if ($Native) {
    if (!$NativeDir) {
        & $Python -Bu build_native.py > receipts/native-compiler.log 2>&1
        Test-CompilerProcess 'native Kickmix'
        $NativeDir=Join-Path $PSScriptRoot 'tmp/native_src'
    }
    $env:PYTHONPATH=$NativeDir
    & $Python -Bu native_stage.py > receipts/native-stage.log 2>&1
    Test-CompilerProcess 'native source staging'
    & $Python -Bu native_emit.py > receipts/emission.log 2>&1
    Test-CompilerProcess 'native emission'
    & $Python -Bu test_polar24.py > receipts/native-polar24.json
    Test-CompilerProcess 'dirty-target GF4'
    & $Python -Bu test_jet.py > receipts/native-jet.log
    Test-CompilerProcess 'Hermite macro equivalence'
} else {
    wsl.exe -e bash limit.sh bash emit.sh > receipts/emission.log 2>&1
    Test-CompilerProcess 'fresh IR and decoder'
    & $Python -uB local_lower.py stack > receipts/lower.log
    Test-CompilerProcess 'Windows lowering'
}
'''+s[j:]
write(p,s)
print('Bundled native',len(d),'source files')

