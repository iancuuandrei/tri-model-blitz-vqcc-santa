"""Make a compact research snapshot, excluding exploratory caches and stale lanes."""
from pathlib import Path
import tempfile,hashlib,zipfile,sys,subprocess,re,os,json
top=Path(__file__).resolve().parent
def run():
    data={}
    def include(p):
        key=p.relative_to(top).as_posix()
        b=p.read_bytes()
        if p.suffix.lower()=='.md':
            rel=os.path.relpath(top,p.parent).replace('\\','/')
            prefix='/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/'
            b=b.replace(prefix.encode(),(rel+'/').encode())
        data[key]=b
    for name in ['REPORT.md','models.json','BRIEF.md','BELOW58.md']:
        include(top/name)
    for p in (top/'reciprocal').iterdir():
        if p.is_file()and p.suffix in ('.md','.py','.cpp','.html','.json')and p.name not in ('calibration.json','screen.json'):
            include(p)
    for lane in ['new_m6','new_linear','new_coupled','new_phase','neon_approx']:
        for p in (top/lane).iterdir():
            if p.is_file()and p.suffix in ('.py','.md','.cpp','.json','.ps1') and p.stat().st_size<1200000:
                include(p)
    root=top/'chair'
    for name in ['fusion36_source.zip','fusion_results.json','fusion_replay_dual.json','dual.py','fusion36/output/invsqrt.kmb','fusion36/output/invsqrt.kmx','fusion36/output/stages.json']:
        include(root/name)
    for p in (root/'fusion36').glob('official_*'):include(p)
    for p in (root/'fusion_replay/output').glob('*.json'):include(p)
    with zipfile.ZipFile(root/'fusion36_source.zip')as src:
        for path in src.namelist():
            assert not path.startswith('/')and '..'not in Path(path).parts
            data['chair/fusion36/'+path]=src.read(path)
    data['MANIFEST.sha256']=''.join(hashlib.sha256(d).hexdigest()+'  '+n+'\n'for n,d in sorted(data.items())).encode()
    archive=top/'invsqrt-35-research.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for n,b in sorted(data.items()):
            info=zipfile.ZipInfo(n,(2026,12,29,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,b)
    with zipfile.ZipFile(archive)as z,tempfile.TemporaryDirectory(dir=top)as tmp:
        assert not z.testzip()
        for row in z.read('MANIFEST.sha256').decode().splitlines():
            h,n=row.split('  ',1)
            assert hashlib.sha256(z.read(n)).hexdigest()==h
        z.extractall(tmp)
        for file in ['REPORT.md','reciprocal/README.md','reciprocal/BOUNDS.md']:
            for link in re.findall(r'\]\(([^)]+)\)',(Path(tmp)/file).read_text('utf8')):
                if not link.startswith(('http','t3-')):assert (Path(tmp)/file).parent.joinpath(link).is_file(),link
        subprocess.run([sys.executable,'-B',str(Path(tmp)/'reciprocal/verify_results.py')],cwd=tmp,check=True)
    print(archive,len(data),archive.stat().st_size,hashlib.sha256(archive.read_bytes()).hexdigest())
if __name__=='__main__':run()

