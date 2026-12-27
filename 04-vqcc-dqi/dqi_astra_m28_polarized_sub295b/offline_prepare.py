# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import zipfile,shutil
root=Path(__file__).resolve().parent
src=root/'standalone'
src.mkdir()
with zipfile.ZipFile(root/'source.zip') as z:
    assert z.testzip() is None
    z.extractall(src)
for n in ('limit.sh','verify_windows.py'):
    shutil.copyfile(root/'focus'/n,src/n)
def update(name,*pairs):
    p=src/name
    s=p.read_text()
    for before,after in pairs:
        assert s.count(before)==1,(name,before,s.count(before))
        s=s.replace(before,after)
    p.write_text(s,newline='\n')
update('pack.py',('build_native apply_jet','build_native configure_native verify_windows apply_jet'))
update('prepare.py',("    for k,h in cfg['host_inputs'].items():assert sha(host/k)==h,k",'''    standalone=os.environ.get('VQCC_NATIVE_BUILD')=='1'
    if standalone:
        assert sys.platform=='win32'
    else:
        for k,h in cfg['host_inputs'].items():assert sha(host/k)==h,k'''),
     ("    bind(native,host)","    if not standalone:bind(native,host)"),
     ("host_inputs=cfg['host_inputs'],flags=opts","native_source_build=standalone,host_inputs={} if standalone else cfg['host_inputs'],flags=opts"))
update('rebuild.ps1',("$env:VQCC_OFFICIAL=Join-Path $Project 'data\\official'","$env:VQCC_NATIVE_BUILD=if ($Native) {'1'} else {'0'}\n$env:VQCC_OFFICIAL=Join-Path $Project 'data\\official'"))
update('native_emit.py',('component.write_text(body.replace(marker,marker+"""', '''if json.loads((root/'stack/input.json').read_text()).get('native_source_build',False):
    # Use the packaged native source manifest. No installed Linux files are inputs here.
    assert body.count('V7.configure()')==1
    body=body.replace('V7.configure()', 'import configure_native\\nconfigure_native.configure(V7, a.out)')
component.write_text(body.replace(marker,marker+"""'''))
update('README.md',('The statutory license and upstream notices are included.','The Apache 2.0 license and upstream notices are included.'),('leader-board','leaderboard'))
shutil.copyfile(root/'offline_adapter.py',src/'configure_native.py')
print('Prepared',src,flush=True)
