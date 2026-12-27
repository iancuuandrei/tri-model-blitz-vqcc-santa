# SPDX-License-Identifier: Apache-2.0
"""Optional local native builder, independent of the Linux verification environment."""
from pathlib import Path
import json,os,subprocess,sys,shutil
root=Path(__file__).resolve().parent
os.chdir(root)
args=json.loads(Path('tmp/emit_args.json').read_text())
assert Path(args[0])==root/'stack/code/component.py' and args[-1]=='fullnp'
saved=root/'tmp/narrow_input'
if not saved.exists():shutil.copytree(root/'stack/code',saved)
else:shutil.copytree(saved,root/'stack/code',dirs_exist_ok=True)
os.environ.update(PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',PYTHONUTF8='1',WIDTH='889',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
# resource is a Unix module used only by the optional RSS diagnostic in the CLI.
for f in (root/'stack/fixed_input').rglob('*.py'):
    source=f.read_text()
    if '\nimport resource\n' in source:
        f.write_text(source.replace("\nimport resource\n","\nif __import__('sys').platform!='win32':import resource\n"),newline="\n")
component=Path(args[0])
body=component.read_text()
marker="import v7_pipeline as V7"
assert body.count(marker)==1
if json.loads((root/'stack/input.json').read_text()).get('native_source_build',False):
    # Use the packaged native source manifest. No installed Linux files are inputs here.
    assert body.count('V7.configure()')==1
    body=body.replace('V7.configure()', 'import configure_native\nconfigure_native.configure(V7, a.out)')
component.write_text(body.replace(marker,marker+"""
# Reproduce the upstream Linux inventory names while keeping native absolute paths.
from pathlib import WindowsPath
_windows_str=WindowsPath.__str__
WindowsPath.__str__=lambda p: _windows_str(p) if p.drive else _windows_str(p).replace(chr(92),'/')
"""),newline="\n")
steps=[] if Path('jet/interfaces.json').exists() else [['jet_macros.py']]
for step in [*steps,args,['local_lower.py','stack']]:
    subprocess.run([sys.executable,'-uB',*step],cwd=root,check=True)

