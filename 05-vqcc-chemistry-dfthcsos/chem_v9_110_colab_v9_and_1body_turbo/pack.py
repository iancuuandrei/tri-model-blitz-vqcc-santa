# SPDX-License-Identifier: Apache-2.0
"""Create deterministic Linux archive, detached notebook and checksums locally."""
from pathlib import Path
import ast,hashlib,tarfile,gzip,io,sys,json,shutil,os,subprocess
root=Path(__file__).resolve().parent
src=root/'colab_v9_turbo'
target=root/'colab_v9_turbo.tar.gz'
nb=root/'FeMoCo_V9_TITAN_Colab.ipynb'
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def members():
    return sorted(f for f in src.rglob('*') if f.is_file() and f.name!='SHA256SUMS.txt' and
        f.suffix not in ('.dll','.so','.pyc','.tmp') and not {'__pycache__','runs','polished'}.intersection(f.relative_to(src).parts))
def build():
    for item in sys.argv[1:]:
        leaf,source=item.split('=',1)
        if Path(leaf).name!=leaf or not leaf.endswith('.npz'):raise ValueError(leaf)
        dest=src/'checkpoints'/leaf
        if dest.exists() and digest(source)!=digest(dest):raise FileExistsError(dest)
        if not dest.exists():shutil.copyfile(source,dest)
    files=members()
    hashes={p.relative_to(src).as_posix():digest(p) for p in files}
    for path in files:
        if path.suffix=='.py':ast.parse(path.read_text(encoding='utf8'))
    sums=src/'SHA256SUMS.txt'
    sums.write_bytes(''.join(f'{v}  {k}\n' for k,v in hashes.items()).encode())
    with target.open('wb') as out,gzip.GzipFile(filename='',fileobj=out,mode='wb',mtime=0,compresslevel=3) as gz,tarfile.open(fileobj=gz,mode='w|') as tar:
        for path in files+[sums]:
            name='colab_v9_turbo/'+path.relative_to(src).as_posix()
            stat=tarfile.TarInfo(name)
            stat.size=path.stat().st_size
            stat.mode=0o755 if name.endswith('.sh') else 0o644
            with path.open('rb') as f:tar.addfile(stat,f)
    with tarfile.open(target,'r|gz') as tar:
        seen=set()
        for m in tar:
            assert m.isfile() and m.name.startswith('colab_v9_turbo/')
            name=m.name.split('/',1)[1]
            assert name not in seen
            seen.add(name)
            with tar.extractfile(m) as f:
                h=hashlib.sha256()
                for b in iter(lambda:f.read(1<<18),b''):h.update(b)
                assert h.hexdigest()==(hashes[name] if name in hashes else digest(sums))
        assert seen==set(hashes)|{'SHA256SUMS.txt'}
    cells=[]
    def add(s,kind='code'):
        s=s.strip()+'\n'
        cell=dict(cell_type=kind,metadata={},source=s.splitlines(keepends=True),id=f'v9-{len(cells):02}')
        if kind=='code':
            ast.parse(s)
            cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add("""# FeMoCo · V9-TITAN Turbo
**Apache-2.0 | Benchmark III | private research**

Select an A100 or H100, then use **Run all**. If the archive is absent from the runtime, select the matching local tar.gz when prompted. The notebook checks its SHA-256, compiles the word search, tests CPU arithmetic and checks the first CUDA LM derivative before launching. No Drive mount, network package installation, submission or automatic transfer is required.

The default job runs two seeds on 15/95/29. A complete run can exceed a Colab allocation. Every completed stage saves a resumable state on local runtime disk. Download runs before disconnecting. A new runtime needs the same archive, options and restored runs directory. A candidate still needs independent official replay and loader verification.""",'markdown')
    add("""# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import os, sys, hashlib, subprocess, tarfile, shutil
import torch
assert torch.cuda.is_available(), 'Choose a CUDA runtime'
print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
base = Path('/content')
archive = base / 'colab_v9_turbo.tar.gz'
expected = 'DIGEST'
if not archive.is_file():
    from google.colab import files
    os.chdir(base)
    uploaded = files.upload()
    assert len(uploaded) == 1
    selected = base / next(iter(uploaded))
    assert hashlib.sha256(selected.read_bytes()).hexdigest() == expected
    if selected != archive:
        selected.replace(archive)
    del uploaded
with archive.open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest() == expected, 'Wrong archive'
work = base / ('v9_' + expected[:12])
work.mkdir(exist_ok=True)
with tarfile.open(archive, 'r:gz') as t:
    for m in t:
        assert m.isfile() and m.name.startswith('colab_v9_turbo/') and '..' not in Path(m.name).parts
    t.extractall(work,filter='data')
os.chdir(work / 'colab_v9_turbo')
subprocess.run(['bash','build.sh'],check=True)
subprocess.run([sys.executable,'-B','test_cpu.py'],check=True)""".replace('DIGEST',digest(target)))
    add("""# Choose the job. Keep output on runtime disk.
shapes = ['15_95_29']  # Also 24_63_24, 9_127_44, 9_127_45
seeds = [110,111]
mode = 'lock'          # lock, continuous, both
stages, iterations, relations = 240, 3000, 20
extra = []             # e.g. ['--mixed'] or ['--input','/content/other.npz','--bits','6']
runs = base / 'titan_runs'
cmd = [sys.executable, '-u', '-B', 'turbo.py', '--shapes', *shapes, '--seeds', *map(str,seeds),
       '--mode',mode,'--stages',str(stages),'--iters',str(iterations),'--relations',str(relations),
       '--out',str(runs),'--self-test',*extra]
print(' '.join(cmd))
subprocess.run(cmd,check=True)""")
    add("""for path in sorted(runs.glob('*/metrics.json')):
    print(path, path.read_text())
print(shutil.make_archive(str(base/'titan_results'),'gztar',runs))""")
    nb.write_bytes((json.dumps(dict(cells=cells,metadata=dict(accelerator='GPU',colab=dict(name=nb.name),
        kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5),indent=1)+'\n').encode())
    detached=[target,nb,sums]
    (root/'SHA256SUMS.txt').write_bytes(''.join(f'{digest(f)}  {f.relative_to(root).as_posix()}\n' for f in detached).encode())
    print(len(files)+1,'verified members',target.stat().st_size,'bytes',digest(target))
if __name__=='__main__':build()
