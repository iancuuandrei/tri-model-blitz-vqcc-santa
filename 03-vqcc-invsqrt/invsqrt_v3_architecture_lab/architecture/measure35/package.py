"""Pack reproducible sources, the smaller binaries, and the original verification receipts."""
from pathlib import Path
import tempfile,sys,hashlib,zipfile,subprocess,re,os
root=Path(__file__).resolve().parent
arch=root.parent
def build(replay=False):
    data={}
    def inc(p):
        key=p.relative_to(arch).as_posix()
        data[key]=p.read_bytes()
    for p in root.iterdir():
        if p.is_file()and p.suffix in ('.md','.py','.cpp','.html','.json')and p.name!='package.py':inc(p)
    for folder in ('out','fast','arithmetic','compact','rolling','fused','reuse'):
        for p in (root/folder).iterdir():
            if p.is_file()and p.suffix in ('.json','.kmx','.kmb','.map','.log','.sha')and p.stat().st_size<12000000 and p.stat().st_size:inc(p)
    for name in ['reciprocal/check5.cpp','reciprocal/check5.py','reciprocal/check5.json','reciprocal/int5.json',
                 'reciprocal/implicit.py','reciprocal/README.md','reciprocal/divider5.py','reciprocal/audit.py',
                 'new_m6/verify_norm_q34_35.py','chair/fusion_results.json']:
        if not name.endswith('README.md'):inc(arch/name)
    with zipfile.ZipFile(arch/'chair/fusion36_source.zip')as src:
        for path in src.namelist():
            assert not path.startswith('/')and '..'not in Path(path).parts
            data['chair/fusion36/'+path]=src.read(path)
    data['README.md']=b'InvSqrt\n\n[Results](measure35/REPORT.md) and [rebuild instructions](measure35/README.md).\n'
    data['MANIFEST.sha256']=''.join(hashlib.sha256(d).hexdigest()+'  '+n+'\n'for n,d in sorted(data.items())).encode()
    archive=root/'invsqrt-implementation.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9)as z:
        for n,b in sorted(data.items()):
            info=zipfile.ZipInfo(n,(2026,12,29,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,b)
    with zipfile.ZipFile(archive)as z,tempfile.TemporaryDirectory(dir=root)as tmp:
        assert not z.testzip()
        for row in z.read('MANIFEST.sha256').decode().splitlines():
            h,n=row.split('  ',1)
            assert hashlib.sha256(z.read(n)).hexdigest()==h
        z.extractall(tmp)
        f=Path(tmp)/'measure35'
        for file in [f/'REPORT.md',f/'README.md']:
            for link in re.findall(r'\]\(([^)]+)\)',file.read_text('utf8')):
                if not link.startswith('http'):assert (file.parent/link).is_file(),link
        def run(*args):
            subprocess.run([sys.executable,'-B',*args],cwd=f,check=True)
        run('receipts.py','--portable')
        if replay:
            run('../reciprocal/check5.py')
            run('exact.py','fused','reuse')
            run('wings.py','--fast','4096')
            for n in ('reuse/invsqrt.kmb','fused/invsqrt.kmb','fast/wings.kmx'):
                assert (f/n).read_bytes()==data['measure35/'+n],n
            print('fresh build matches both arithmetic binaries and the optimized wings')
    print(archive,len(data),archive.stat().st_size,hashlib.sha256(archive.read_bytes()).hexdigest())
if __name__=='__main__':build('--replay' in sys.argv)

