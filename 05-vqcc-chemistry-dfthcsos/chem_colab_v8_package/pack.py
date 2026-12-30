from pathlib import Path
import os,json,hashlib,tarfile,gzip,ast,re,zipfile
P=Path(__file__).resolve().parent
D=P/'payload'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
pins=json.loads((D/'inputs.json').read_text())
items=sorted(p for p in D.rglob('*') if p.is_file())
files={}
for f in items:
    n=f.relative_to(D).as_posix()
    assert not f.is_symlink() and not re.search(r'guarded|wsp|secret|credential|token|key\.pem|\.env',n,re.I),n
    if n in pins:assert sha(f)==pins[n]
    else:
        assert '/' not in n and (n.endswith(('.py','.cpp','.sh')) or n.startswith(('NOTICE','source85_NOTICE')) or n in ('LICENSE','inputs.json')),n
        t=f.read_text(encoding='utf8')
        assert not re.search(r'(?i)guarded\.npz|\bwsp\b|[a-z]:\\(?:Users|tri-model)|BEGIN .*PRIVATE KEY|AIza[\w-]{30}|ghp_\w{20}|access_token|refresh_token|client_secret',t),n
        if n.endswith('.py'):compile(t,n,'exec')
        if n.endswith(('.py','.cpp','.sh')):assert b'\r' not in f.read_bytes(),n
    files[n]=sha(f)
assert set(pins)<=set(files)
assert sum(n.endswith('.npz') for n in files)==1
arc=P/'vqcc_chem_colab_v8.tar.gz'
with arc.open('wb') as out,gzip.GzipFile(fileobj=out,filename='',mode='wb',mtime=0,compresslevel=5) as gz,tarfile.open(fileobj=gz,mode='w|',format=tarfile.USTAR_FORMAT) as tar:
    for n in files:
        p=D/n
        item=tarfile.TarInfo(n)
        item.mode=0o755 if n.endswith('.sh') else 0o644
        item.size=p.stat().st_size
        with p.open('rb') as raw:tar.addfile(item,raw)
h=sha(arc)
with tarfile.open(arc,'r|gz') as tar:
    seen={}
    for item in tar:
        assert item.isfile() and item.name in files and item.name not in seen
        f=tar.extractfile(item)
        dig=hashlib.sha256()
        while b:=f.read(1024**2):dig.update(b)
        seen[item.name]=dig.hexdigest()
    assert files==seen
print(len(seen),arc.stat().st_size,h,flush=True)
setup='''#@title FeMoCo V8 · Select the experiment
mode = "11_127_37_500k" #@param ["11_127_37_500k", "multiseed_11_127_37", "r9_r10_revival"]
max_vram_mib = 40000 #@param {type:"integer"}
soft_rss_mib = 32000 #@param {type:"integer"}
from google.colab import drive
from pathlib import Path
import hashlib, os, sys, shutil, tempfile, subprocess, tarfile
drive.mount("/content/drive")
source = Path("/content/drive/MyDrive/vqcc_chem_colab_v8")
archive = source / "vqcc_chem_colab_v8.tar.gz"
work = Path("/content/work")
work.mkdir(parents=True, exist_ok=True)
job = Path(tempfile.mkdtemp(prefix="femoco_v8_", dir=work))
local = job / archive.name
shutil.copyfile(archive, local)
with local.open("rb") as f:
    if hashlib.file_digest(f,"sha256").hexdigest() != "PIN":
        raise RuntimeError("Archive checksum mismatch. Use the notebook and archive from the same release.")
with tarfile.open(local,"r:gz") as tar:
    for item in tar:
        if not item.isfile() or not (job/item.name).resolve().is_relative_to(job):
            raise ValueError(item.name)
        tar.extract(item,job,filter="data")
env = dict(os.environ, COLAB_MAX_VRAM_MIB=str(max_vram_mib), COLAB_MAX_RSS_MIB=str(soft_rss_mib),
           OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
           PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
def run(*args, cpu=False):
    subprocess.run(args,cwd=job,check=True,env={**env,"CUDA_VISIBLE_DEVICES":"-1"} if cpu else env)
print("Local working directory",job)
print("Drive results",source/"runs"/mode)
'''.replace('PIN',h)
build='''#@title Build native libraries and test the CPU paths
run(sys.executable,"-B","-c","import sys, numpy as np, scipy; assert sys.version_info >= (3,11) and hasattr(np,'bitwise_count'), 'Use a current Colab Python 3 runtime with NumPy 2+'",cpu=True)
run("bash","build_linux_so.sh",cpu=True)
run(sys.executable,"-B","smoke_v8.py",cpu=True)
'''
execute='''#@title Resume the selected experiment
run(sys.executable,"-B","-u","colab_run_v8.py","--mode",mode,"--drive",str(source))
print((source/"runs"/mode/"RESULTS.md").read_text())
'''
nb=P/'FeMoCo_V8_Colab_A100.ipynb'
cells=[]
for i,src in enumerate([setup,build,execute]):
    compile(src,'<notebook>','exec')
    cells.append(dict(cell_type='code',metadata={'id':f'v8stage{i}'},execution_count=None,outputs=[],source=src.splitlines(True)))
cells.append(dict(cell_type='markdown',metadata={'id':'v8notes'},source=['**Recovery** · After a disconnect, run all cells again with the same mode. Only one session should write to each mode. Results and restart data are stored on Drive. Local checks can yield VERIFIED chemistry and traces. Scores remain PROJECTED until independent certification.']))
data=dict(nbformat=4,nbformat_minor=0,metadata={'accelerator':'GPU','colab':{'name':nb.name,'gpuType':'A100'},'kernelspec':{'name':'python3','display_name':'Python 3'}},cells=cells)
nb.write_text(json.dumps(data,ensure_ascii=False,indent=1)+'\n',encoding='utf8',newline='\n')
assert not re.search('guarded|wsp|access_token|secret|credential',nb.read_text(encoding='utf8'),re.I)
try:
    import nbformat
    nbformat.validate(nbformat.read(nb,as_version=4));print('Notebook schema PASS')
except ImportError:print('Notebook code compiled, nbformat unavailable')
sums=P/'SHA256SUMS.txt'
sums.write_text(''.join(f'{sha(f)}  {f.name}\n' for f in (arc,nb,P/'README_COLAB.md')),newline='\n')
(P/'upload.txt').write_text('\n'.join(f.name for f in (arc,nb,P/'README_COLAB.md',sums))+'\n',newline='\n')


