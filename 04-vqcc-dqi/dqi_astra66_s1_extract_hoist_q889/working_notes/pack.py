# SPDX-License-Identifier: Apache-2.0
"""Create a reproducible source-only archive and test both directions of the exact unified patch."""
from pathlib import Path
import hashlib,sys,zipfile,subprocess,difflib,os,io,ast
W=Path(__file__).resolve().parent
G=W/'generator'
O=W/'original'
manifest='SOURCES.sha256'
sha=lambda b:hashlib.sha256(b).hexdigest()
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def deterministic(z,name,body):
    i=zipfile.ZipInfo(name,date_time=(2026,12,27,0,0,0))
    i.compress_type=zipfile.ZIP_DEFLATED
    i.create_system=3
    i.external_attr=((0o100755 if name.endswith('.sh') else 0o100644)<<16)
    z.writestr(i,body)
def diff(a,b,path):
    aa=a.decode('utf8').splitlines(keepends=True)
    bb=b.decode('utf8').splitlines(keepends=True)
    out=[f'diff --git a/{path} b/{path}\n']
    if not a:out.append('new file mode 100644\n')
    for line in difflib.unified_diff(aa,bb,'a/'+path if a else '/dev/null','b/'+path,n=3):
        out.append(line)
        if not line.endswith('\n'):out.append('\n\\ No newline at end of file\n')
    return ''.join(out)
def build(base):
    assert digest(base)=='78150f52e86e1bb5cb3a18d8fab667d700d7fc1b48694cce0aff39761c69f387'
    original={path:h for h,path in [s.split('  ',1) for s in (O/manifest).read_text().splitlines()]}
    assert len(original)==538 and all(digest(O/p)==h for p,h in original.items())
    paths=sorted([*original,'s1_dual.py'])
    assert len(paths)==len(set(paths))
    (G/manifest).write_text(''.join(f'{digest(G/p)}  {p}\n' for p in paths),encoding='utf8',newline='\n')
    patch=[]
    with zipfile.ZipFile(W/'s1_generator.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted([*paths,manifest]):
            p=G/path
            assert p.suffix.lower() not in ('.kmx','.kmb','.exe','.pyc','.so')
            buf=p.read_bytes()
            deterministic(z,path,buf)
            prior=(O/path).read_bytes() if (O/path).is_file() else b''
            if buf!=prior:
                if p.suffix=='.py':ast.parse(buf,filename=str(p))
                print('change',path)
                patch.append(diff(prior,buf,path))
    patchname=W/'s1_patch.diff'
    patchname.write_text(''.join(patch),encoding='utf8',newline='\n')
    trial=W/'apply_check'
    if trial.exists():
        assert all(digest(trial/p)==v for p,v in original.items())
        assert not (trial/'s1_dual.py').exists()
    else:
        trial.mkdir()
        with zipfile.ZipFile(base) as z:z.extractall(trial)
    def apply(*opts):
        subprocess.run(['git','-c','core.autocrlf=false','apply','--no-index','--whitespace=nowarn' if '--reverse' in opts else '--whitespace=error-all',*opts,str(patchname)],cwd=trial,check=True)
    apply('--check')
    apply()
    apply('--reverse','--check')
    with zipfile.ZipFile(W/'s1_generator.zip') as z:
        assert set(z.namelist())=={p.relative_to(trial).as_posix() for p in trial.rglob('*') if p.is_file()}
        for p in z.namelist():assert z.read(p)==(trial/p).read_bytes(),p
    subprocess.run([sys.executable,'-B','inputs.py'],cwd=trial,check=True)
    print('Applied, reverse-checked and byte-compared',len(paths)+1,'files.')
    print('patch',digest(patchname),'generator',digest(W/'s1_generator.zip'))
if __name__=='__main__':build(Path(sys.argv[1]))
