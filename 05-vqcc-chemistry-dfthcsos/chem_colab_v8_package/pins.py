from pathlib import Path
import hashlib,json
for p in [*Path('.').glob('*.py'),*Path('.').glob('*.sh')]:
    p.write_text(p.read_text(encoding="utf-8-sig"),encoding='utf-8',newline='\n')
files=sorted([p for d in ('cold','dfthcsos') for p in Path(d).rglob('*') if p.is_file()])
assert len(files)==23
Path('inputs.json').write_text(json.dumps({f.as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2),newline='\n')
print(sum(f.stat().st_size for f in files if f.parts[0]=='cold'))

