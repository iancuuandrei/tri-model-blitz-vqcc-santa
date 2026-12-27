# SPDX-License-Identifier: Apache-2.0
"""Build a self-contained, native-only generator distribution in a new directory."""
from pathlib import Path
import hashlib,zipfile,json,os,sys
from package import add,check,sha
w=Path(__file__).resolve().parents[1]
base=w/'source.zip'
assert sha(base.read_bytes())==json.loads((w/'evidence/archive.json').read_text())['sha256']
dest=w/'release'
assert not (dest/'source.zip').exists()
dest.mkdir(exist_ok=True)
with zipfile.ZipFile(base) as z:
    f={n:z.read(n) for n in z.namelist() if n!='SHA256SUMS'}
    for line in z.read('SHA256SUMS').decode().splitlines():
        h,n=line.split('  ',1)
        assert sha(f[n])==h
def replace(file,before,after):
    inp=f[file].decode('utf-8').replace('\r\n','\n')
    assert inp.count(before)==1,(file,before,inp.count(before))
    f[file]=inp.replace(before,after).encode('utf-8')
f['offline_bootstrap.py']=Path(__file__).with_name('offline_bootstrap.py').read_bytes().replace(b'\r\n',b'\n')
replace('stack/code/component.py','V7.configure()','''if a.official is None:
    import offline_bootstrap
    offline_bootstrap.configure(V7)
else:
    V7.configure()''')
replace('stack/code/component.py','  args: --src --official --out MODE','  args: --src [--official DIR] --out MODE')
replace('build.ps1','[Parameter(Mandatory)][string]$Official','[string]$Official')
replace('build.ps1','$Official=(Resolve-Path -LiteralPath $Official).Path','if ($Official) { $Official=(Resolve-Path -LiteralPath $Official).Path }')
replace('build.ps1',"Invoke-SourcePython -Arguments @('provision.py',$Official)",'''if ($Official) {
    Invoke-SourcePython -Arguments @('provision.py',$Official)
} else {
    Invoke-SourcePython -Arguments @('offline_bootstrap.py')
}''')
replace('build.ps1',r'''Invoke-SourcePython -Arguments @('stack\code\component.py','--src',"$PSScriptRoot\stack\conf_build",'--official',$Official,'--out',"$PSScriptRoot\stack",'fullnp')''',r'''$invokeEmitter=@('stack\code\component.py','--src',"$PSScriptRoot\stack\conf_build",'--out',"$PSScriptRoot\stack")
if ($Official) { $invokeEmitter += @('--official',$Official) }
$invokeEmitter += 'fullnp'
Invoke-SourcePython -Arguments $invokeEmitter''')
expect=json.loads((w/'src/stack/lowering.json').read_text())['sha256']
replace('build.ps1','[string]$Expect\n',"[string]$Expect='"+expect+"'\n")
f['NOTICE']+=b"""
Portable generation entry point, December 26 2026. Apache-2.0.
offline_bootstrap.py binds the native arithmetic modules directly. It
derives from the included v12 sources by Syed Asad Ali. It verifies
the complete source archive and uses the normalized v3 modules, then
checks the configured v7 module bindings. The optional -Official mode
also checks the legacy upstream inventories. Official verification is
separate and uses the original Google verifier and extension.
"""
s=f['REBUILD.md'].decode()
start=s.index('Pass the official distribution')
end=s.index('## What changed')
s=s[:start]+r"""Run the following command inside a fresh extraction. All compiler sources, mathematical witnesses and the Windows Kickmix source tree are included. No neighboring project, previous circuit, Google competition files or WSL are needed for generation. The toolchain and Python dependencies listed above are external.

~~~powershell
.\build.ps1 -Python D:\env\Scripts\python.exe
~~~

If you already compiled the included native extension for CPython 3.13, pass -Kickmix with the directory containing kickmix.cp313-win_amd64.pyd. Use -WithWidths to test the checkpoint kernels and generate the additional width policies. The optional SAT search uses python-sat. No solver is required to generate the circuit.

The default entry point validates the archive inventory, all extracted v12 files, the normalization proofs and runtime bindings. It imports the arithmetic components directly. The optional -Official argument takes a competition distribution directory for the original v12 historical inventory checks, which also cover the original Linux Kickmix extension and Google verifier. Official scoring always requires the separate unmodified competition distribution.

The selected output is stack/local/merged.kmb. The build compares its SHA-256 with the expected value in build.ps1. The source archive includes no reference gate stream. The optional -Expect argument supplies an explicit digest for a different build configuration.

"""+s[end:]
s=s.replace('All build-time paths are internal to this archive except the software toolchain and the two official competition dependencies.','The default source build requires only the software toolchain and Python dependencies listed below.')
f['REBUILD.md']=s.encode('utf-8')
out=dest/'source.zip'
with zipfile.ZipFile(out,'x') as z:
    for name in sorted(f):
        if name.endswith('.py') and '/' not in name:compile(f[name],name,'exec')
        add(z,name,f[name])
    add(z,'SHA256SUMS',''.join(f'{sha(f[n])}  {n}\n' for n in sorted(f)).encode())
with zipfile.ZipFile(out) as z:
    assert not z.testzip()
    total=check(z)
    for k,data in f.items():assert z.read(k)==data
    for name,h in json.loads(z.read('native_hashes.json')).items():
        assert sha(z.read('native_sources/'+name))==h
    info=dict(sha256=sha(out.read_bytes()),members=len(z.namelist()),files_including_nested=total,
              bytes=out.stat().st_size,expected_kmb=expect,base_source=sha(base.read_bytes()))
    result=dest/'offline'
    result.mkdir(exist_ok=False)
    z.extractall(result)
    (w/'evidence/portable-archive.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)

