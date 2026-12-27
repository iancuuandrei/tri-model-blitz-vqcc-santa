"""Build the opt-in module patch and apply it against #55-Clean, including the manifest."""
import safety,sys,difflib,hashlib,zipfile,subprocess
from pathlib import Path
here=Path(__file__).resolve().parent
archive=here.parent/'dqi_astra_council5_build55_q889/source.zip'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(archive)=='78150f52e86e1bb5cb3a18d8fab667d700d7fc1b48694cce0aff39761c69f387'
dest=here/'patched'
dest.mkdir(exist_ok=True)
with zipfile.ZipFile(archive)as z:
    assert not any(n.lower().endswith(('.kmb','.kmx')) for n in z.namelist())
    z.extractall(dest)
name='kernel68.py'
if (dest/name).exists():
    assert (dest/name).resolve().parent==dest.resolve()
    # Do not silently remove any locally modified patch target.
    assert (dest/name).read_bytes()==(here/name).read_bytes()
    (dest/name).unlink()
src=(here/name).read_text(encoding='utf8')
src=''.join(line.rstrip()+'\n' for line in src.splitlines()).rstrip()+'\n'
(here/name).write_bytes(src.encode())
old=(dest/'SOURCES.sha256').read_text(encoding='utf8').splitlines(keepends=True)
new=old.copy();index=next(i for i,l in enumerate(old) if l.endswith('  kernel19.py\n'))
new.insert(index+1,sha(here/name)+'  '+name+'\n')
patch='diff --git a/SOURCES.sha256 b/SOURCES.sha256\n'+''.join(difflib.unified_diff(old,new,fromfile='a/SOURCES.sha256',tofile='b/SOURCES.sha256'))
patch+='diff --git a/kernel68.py b/kernel68.py\nnew file mode 100644\n'+''.join(difflib.unified_diff([],src.splitlines(keepends=True),fromfile='/dev/null',tofile='b/kernel68.py'))
out=here/'kernel_patch.diff';out.write_bytes(patch.encode())
for args in (['--check'],[]):
    subprocess.run(['git','-c','core.autocrlf=false','apply','--no-index','--whitespace=error',*args,str(out)],cwd=dest,check=True)
assert sha(dest/name)==sha(here/name)
subprocess.run([sys.executable,'-B','inputs.py'],cwd=dest,check=True)
print('patch',sha(out),'module',sha(here/name))
