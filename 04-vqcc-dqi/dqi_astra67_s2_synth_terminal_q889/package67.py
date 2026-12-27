# SPDX-License-Identifier: Apache-2.0
"""Package arithmetic separately from single-candidate metadata."""
from pathlib import Path
import difflib,hashlib,zipfile,sys
W=Path(__file__).resolve().parent
src=W/'src'
core=W/'overlay'
staging=W/'accounting'
staging.mkdir(exist_ok=True)
def digest(b):return hashlib.sha256(b).hexdigest()
def update(name,replacements):
    text=(src/name).read_text()
    for before,after in replacements:
        assert before in text,before
        text=text.replace(before,after)
    (staging/name).write_text('# Modified for #67. SPDX-License-Identifier: Apache-2.0\n'+text,newline='\n')
update('sites.py',[("==7*17","==4*17"),("==7*59","==4*59"),("==3*27","==1*27"),("+3*27","+1*27"),
   ("==9*24","==1*24\nassert counted('/zero20 >')==7*25\nassert counted('/pay_group >')==3*24"),
   ("stats['phase17']==7 and stats['hybrid21']==9","stats['phase17']==4 and stats['hybrid21']==1"),
   ("'11':2,'12':2","'11':1,'12':1")])
update('resources55.py',[("terminal=6389","terminal=6377"),("terminal_return=7453","terminal_return=7268"),("326536+255","326339+255")])
update('tests55.py',[('test_scan55.py"""','test_scan55.py test_terminal67.py"""')])
def listing(root):
    return {f.relative_to(root).as_posix():f.read_bytes() for f in root.rglob('*') if f.is_file()}
files=listing(core)
assert sorted(files)==['stack/code/component.py','stack/code/confluent_ext.py','stack/code/endnode.py',
                       'terminal67.py','test_terminal67.py']
manifest={line.split('  ',1)[1]:line.split('  ',1)[0]for line in (src/'SOURCES.sha256').read_text().splitlines()}
assert len(manifest)==538 and all(digest((src/k).read_bytes())==v for k,v in manifest.items())
for k,v in {**files,**listing(staging)}.items():
    if k!='SOURCES.sha256':manifest[k]=digest(v)
(staging/'SOURCES.sha256').write_text(''.join(f'{v}  {k}\n' for k,v in sorted(manifest.items())),newline='\n')
def make(root,name):
    out=[]
    for fname,data in sorted(listing(root).items()):
        path=src/fname
        if fname.endswith('.py'):compile(data,fname,'exec')
        old=path.read_bytes() if path.is_file() else b''
        if old==data:continue
        out.append(f'diff --git a/{fname} b/{fname}\n')
        if not path.exists():out.append('new file mode 100644\n')
        diff=difflib.unified_diff(old.decode().splitlines(True),data.decode().splitlines(True),
                                   fromfile='a/'+fname if old else '/dev/null',tofile='b/'+fname)
        for line in diff:
            out.append(line)
            if not line.endswith('\n'):out.append('\n\\ No newline at end of file\n')
    (W/name).write_bytes(''.join(out).encode())
    print(name,len(''.join(out)),digest((W/name).read_bytes()))
make(core,'s2_terminal_patch.diff')
make(staging,'standalone_accounting.diff')
if len(sys.argv)>1:
    d=W/'apply-check'
    d.mkdir(exist_ok=False)
    with zipfile.ZipFile(sys.argv[1])as z:z.extractall(d)
