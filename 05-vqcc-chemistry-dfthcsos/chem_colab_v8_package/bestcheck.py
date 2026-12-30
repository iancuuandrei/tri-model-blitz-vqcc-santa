from pathlib import Path
import shutil,json,sys,subprocess,os
D=Path.cwd()
tmp=D.parent/'native_test'
S=next(D.parent.parent.glob('chem_astra_gpu96_2x*'))
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
for f in [*D.glob('*.py'),*D.glob('*.cpp'),D/'inputs.json',*S.glob('*.dll'),next(D.parent.parent.glob('chem_astra_gpu93*/quad93.dll'))]:
    shutil.copyfile(f,tmp/f.name)
for folder in ['dfthcsos','cold']:shutil.copytree(D/folder,tmp/folder,dirs_exist_ok=True)
os.chdir(tmp)
def run(*a):subprocess.run([sys.executable,'-B','-u',*a],check=True)
run('smoke_v8.py')
dest=Path('arms/B2close')
dest.mkdir(exist_ok=True,parents=True)
shutil.copyfile(S/'best_submission.npz',dest/'result.npz')
for row in json.loads((S/dest/'proof.json').read_text())['rows']:
    p=Path(row['trace'])
    p.parent.mkdir(parents=True,exist_ok=True)
    for file in (p,p.with_suffix('')):shutil.copyfile(S/file,file)
run('receipt92.py',str(dest/'result.npz'))
run('batch96.py',str(dest),'gather')
run('-c','import colab_run_v8 as c; c.summary();print(open("RESULTS.md", encoding="utf8").read())')


