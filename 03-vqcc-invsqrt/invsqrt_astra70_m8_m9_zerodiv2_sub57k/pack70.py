from pathlib import Path
import zipfile,hashlib,sys,json
root=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pack(filename,paths):
    with zipfile.ZipFile(filename,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for p in sorted(set(paths)):
            if not p.is_file():continue
            assert p.suffix.lower() not in ('.kmx','.kmb','.dll','.so','.pyc','.exe','.npz','.bin','.zip')
            z.write(p,p.relative_to(root).as_posix())
    with zipfile.ZipFile(filename) as z:
        assert z.testzip() is None
        print(filename,len(z.namelist()),sha(Path(filename)))
def source():
    files=[root/p for p in 'NOTICE recipes.json sweep.cpp verify70.sh proof70.sh rebuild70.sh rebuild70.ps1'.split()]
    files+=list(root.glob('*.jsonl'))
    files+=[p for p in root.glob('*.py') if p.name not in ('augment70.py','testblock.py','probe.py','pack70.py')]
    files+=list((root/'kit').rglob('*'))
    pack('source.zip',files)
def evidence():
    files=[root/p for p in 'results.csv stages.csv adder_rows.csv feasibility.csv certificate_audit.json breakpoints.json METHOD.md'.split()]
    files+=list(root.glob('*.log'))+list(root.glob('*.jsonl'))
    for k in json.loads((root/'recipes.json').read_text()):
        files+=[p for p in (root/k).iterdir() if p.suffix in ('.txt','.log','.stderr','.json')]
    pack('evidence.zip',files)
    paths='METHOD.md source.zip evidence.zip results.csv stages.csv feasibility.csv certificate_audit.json breakpoints.json adder_rows.csv'.split()
    Path('SHA256SUMS.txt').write_text(''.join(f'{sha(root/p)}  {p}\n' for p in paths))
if __name__=='__main__':
    if 'source' in sys.argv:source()
    if 'evidence' in sys.argv:evidence()
