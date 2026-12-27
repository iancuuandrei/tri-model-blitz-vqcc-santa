"""Create and read back the reproducible source-and-evidence bundle, no executables."""
import safety,sys,ast,zipfile,hashlib
from pathlib import Path
w=Path(__file__).resolve().parent
def sha(f):
    with f.open('rb') as g:return hashlib.file_digest(g,'sha256').hexdigest()
files=[p for p in w.iterdir() if p.is_file() and p.suffix.lower() in ('.md','.py','.ps1','.cpp','.csv','.json','.jsonl','.tsv','.log','.sol','.dat','.txt','.diff','.rss')]
files.extend((w/'aligned_terms').glob('*.txt'))
files.extend([w/'clean/LICENSE',w/'clean/NOTICE'])
files.extend((w/'clean/notices').glob('*'))
files=[p for p in files if p.is_file()]
for f in files:
    assert f.suffix.lower() not in ('.kmx','.kmb','.exe','.dll','.so')
    if f.suffix.lower()=='.py':ast.parse(f.read_text(encoding='utf-8-sig'))
checks={p.relative_to(w).as_posix():sha(p)for p in sorted(files)}
assert len([n for n in checks if n.startswith('aligned_terms/')])==180
idx=w/'evidence.sha256'
idx.write_bytes(''.join(f'{v}  {n}\n'for n,v in checks.items()).encode())
out=w/'evidence68.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=3)as z:
    for n in list(checks)+[idx.name]:z.write(w/n,n)
with zipfile.ZipFile(out,'r')as z:
    for n,d in checks.items():
        with z.open(n)as f:assert hashlib.file_digest(f,'sha256').hexdigest()==d
    assert z.read(idx.name)==idx.read_bytes()
print(len(checks),'receipts',out.stat().st_size,'bytes',sha(out))

