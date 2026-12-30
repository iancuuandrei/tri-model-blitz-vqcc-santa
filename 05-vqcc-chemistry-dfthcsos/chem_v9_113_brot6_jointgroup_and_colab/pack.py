# SPDX-License-Identifier: Apache-2.0
import gzip,tarfile,hashlib,ast,json,io,os
from pathlib import Path
w=Path(__file__).parent.resolve()
src=w/'colab_v9_sub200m'
bundle=w/'colab_v9_sub200m.tar.gz'
nb=w/'FeMoCo_V9_SUB200M_Colab.ipynb'
def sha(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def save(f,s):f.write_bytes(s.encode('utf8'))
def build():
    files={}
    for p in sorted(src.rglob('*')):
        if p.is_symlink():raise RuntimeError(p)
        if not p.is_file() or p.suffix in ('.dll','.so','.pyc','.tmp') or p.name=='SHA256SUMS.txt':continue
        rel=p.relative_to(src)
        if set(rel.parts)&{'__pycache__','runs','polished'}:continue
        if p.suffix=='.py':ast.parse(p.read_text(encoding='utf8'))
        files[rel.as_posix()]=sha(p)
    for k,(_,h) in json.loads((src/'UPSTREAM.json').read_text()).items():
        if k.startswith(('trees/','dfthcsos/','checkpoints/','checks/')) or k in ['context.npz','M.npy']:assert files[k]==h,k
    assert b'\r' not in (src/'build.sh').read_bytes()
    sums=src/'SHA256SUMS.txt'
    save(sums,''.join(f'{v}  {k}\n' for k,v in files.items()))
    files['SHA256SUMS.txt']=sha(sums)
    with bundle.open('wb') as out,gzip.GzipFile(fileobj=out,filename='',mode='wb',mtime=0,compresslevel=5) as gz,tarfile.open(fileobj=gz,mode='w|',format=tarfile.GNU_FORMAT) as tar:
        for name in sorted(files):
            p=src/name
            info=tarfile.TarInfo(src.name+'/'+name)
            info.size=p.stat().st_size;info.mode=0o755 if name=='build.sh' else 0o644
            with open(p,'rb') as f:tar.addfile(info,f)
    seen=set()
    with tarfile.open(bundle,'r|gz') as tar:
        for item in tar:
            assert item.isfile() and item.name.startswith(src.name+'/')
            k=item.name.split('/',1)[1]
            assert k in files and k not in seen
            seen.add(k);h=hashlib.sha256()
            with tar.extractfile(item) as f:
                while data:=f.read(262144):h.update(data)
            assert h.hexdigest()==files[k],k
    assert seen==set(files)
    return dict(members=len(files),size=bundle.stat().st_size,sha256=sha(bundle),manifest=sha(sums))
def write_notebook(receipt):
    cells=[]
    def add(s,code=False):
        if code:ast.parse(s)
        entry=dict(cell_type='code' if code else 'markdown',metadata={},id=f'titan{len(cells):02}',source=s.splitlines(keepends=True))
        if code:entry.update(outputs=[],execution_count=None)
        cells.append(entry)
    add("""# FeMoCo · V9 TITAN SUB200M
Alege **A100** sau **H100** în **Runtime → Change runtime type**, selectează un preset și apasă **Run all**. Permite montarea Google Drive. Notebookul pornește numai presetul ales. Rezultatele se salvează în dosarul privat al kitului.

| Preset | Pornire | Ce urmărim |
|---|---|---|
| **A** | 24/63/24 · 13,472 mHa | LM până spre 12,4 mHa, 7 biți și patru tranziții M16. Țintă 218–232M. |
| **B** | 15/95/29 · 12,476 mHa și margin · 19,256 mHa | Co-optimizare și 8, 10 sau 12 tranziții M16. Țintă 230–238M. |
| **C** | 26/63/20 · 16/95/26 · 24/63/20 | Test continuu de fezabilitate sub 200M. |

Scorurile sunt obiective. Verificarea fizică a circuitelor rămâne separată. Pe CPU, cel mai bun test grupat la 6 biți a dat 124,738 mHa față de pragul de 25 mHa. Nu pornim un job GPU pe 6 biți.""")
    add("""#@title 1 · Alege campania
PRESET = "A" #@param ["A", "B", "C"]
TEST_RAPID = False #@param {type:"boolean"}
TF32 = True #@param {type:"boolean"}
CUDA_GRAPHS = True #@param {type:"boolean"}
from pathlib import Path
import hashlib, os, shutil, subprocess, sys, tarfile, json
from google.colab import drive
import torch
assert torch.cuda.is_available(), "Selectează un runtime GPU A100 sau H100."
print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
drive.mount('/content/drive')
home = Path('/content/drive/MyDrive/vqcc_chem_colab_v9_sub200m')
archive = home / 'colab_v9_sub200m.tar.gz'
expected = 'DIGEST'
cache = Path('/content') / ('titan_' + expected[:12])
cache.mkdir(exist_ok=True)
local = cache / archive.name
def sha(f):
    with open(f,'rb') as s:
        h=hashlib.sha256()
        for block in iter(lambda:s.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
if not local.is_file() or sha(local)!=expected:
    shutil.copyfile(archive,local)
assert sha(local)==expected, "Arhiva nu corespunde notebookului."
root = cache / 'colab_v9_sub200m'
with tarfile.open(local,'r:gz') as tar:
    entries=tar.getmembers()
    assert len(entries)==COUNT
    for m in entries:
        assert m.isfile() and (cache/m.name).resolve().is_relative_to(root.resolve())
    tar.extractall(cache,members=entries,filter='data')
assert sha(root/'SHA256SUMS.txt')=='MANIFEST'
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',TITAN_GRAPHS=str(int(CUDA_GRAPHS)))
def run(*args):
    subprocess.run(args,cwd=root,check=True)
py=sys.executable
backup=home/'checkpoints'/expected[:12]
print('Destinație',backup)
""".replace('DIGEST',receipt['sha256']).replace('COUNT',str(receipt['members'])).replace('MANIFEST',receipt['manifest']),True)
    add("""#@title 2 · Compilează, testează și verifică tabelele #106 pe FCIDUMP
run('bash','build.sh')
run(py,'-B','raw_check.py')
""",True)
    add("""## Campanii

A și B permit până la 4.000 de iterații L-BFGS și două actualizări StageLM în fiecare dintre cele 240 de etape. C folosește doar LM continuu. Pentru o verificare scurtă, activează **TEST_RAPID**. Testul are propriul director. Campaniile complete pot depăși o sesiune Colab.

La 10 minute se copiază stările în Drive. După o deconectare, rulează din nou aceleași celule cu aceleași setări. Se reia ultima stare copiată complet. Se pot pierde etapa în curs și modificările încă nesincronizate. Folosește o singură sesiune per preset.""")
    for letter,desc in [('A','24/63/24 · LM și blocare pe 7 biți'),('B','15/95/29 · co-optimizare și 8–12 tranziții'),('C','Porniri spectrale și control continuu')]:
        add(f"""#@title {letter} · {desc}
if PRESET == '{letter}':
    opts=(['--quick'] if TEST_RAPID else [])+([] if TF32 else ['--strict-fp32'])
    run(py,'-B','-u','campaign113.py',PRESET,'--backup',str(backup),*opts)
""",True)
    add("""#@title 3 · Rezultate și locația copiilor
out=root/'runs'/(PRESET+('_quick' if TEST_RAPID else ''))
for path in sorted(out.rglob('metrics.json')):
    m=json.loads(path.read_text())
    print(path.parent.name, 'e2 (mHa)', m.get('e2_mHa'), 'λ_eff',m.get('lambda_eff'))
for path in sorted(out.rglob('*.raw.json')):
    r=json.loads(path.read_text())
    m=r['metrics']
    print(path.relative_to(out), 'chimie',r['chemistry_pass'],'e1/e2 (mHa)',[1000*m[k] for k in ('error_1','error_2')])
print('Drive',backup/out.name)
""",True)
    payload=dict(nbformat=4,nbformat_minor=5,metadata=dict(accelerator='GPU',colab=dict(name=nb.name,gpuType='A100'),kernelspec=dict(name='python3',display_name='Python 3',language='python')),cells=cells)
    save(nb,json.dumps(payload,ensure_ascii=False,indent=1)+'\n')
    assert json.loads(nb.read_text(encoding='utf8'))==payload
    receipt.update(notebook=sha(nb),cells=len(cells))
if __name__=='__main__':
    receipt=build()
    write_notebook(receipt)
    save(w/'SHA256SUMS.txt',''.join(f'{sha(p)}  {p.name}\n' for p in [bundle,nb,w/'README_COLAB.md']))
    save(w/'package.json',json.dumps(receipt,indent=2)+'\n')
    print(receipt)

