# SPDX-License-Identifier: Apache-2.0
"""Run from a fresh local extraction. Each mode has an independent Drive journal."""
import argparse,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
from v8_utils import ROOT,sha,check_inputs,atomic_json
from sync_v8 import Journal,publish
from arms96 import ARMS
MODES=('11_127_37_500k','multiseed_11_127_37','r9_r10_revival')
def plan(mode):
    if mode==MODES[0]:
        yield 'deep','k137',11,37,42,(250000,375000,500000),(1280,2560)
    elif mode==MODES[1]:
        for seed in (42,101,2026,777):
            yield f'cold{seed}','cold',11,37,seed,(250000,),(1280,)
    elif mode==MODES[2]:
        for r,c in ((10,43),(9,48),(9,45)):
            yield f'r{r}c{c}',f'r{r}',r,c,42,(250000,350000),(1280,)
    else:raise ValueError(mode)

def read(p):return json.loads(Path(p).read_text())
def summary():
    lines=['# FeMoCo V8','','Chemistry and two symbolic replays are local checks. Scores are PROJECTED. No CERTIFIED runs.','']
    for p in sorted(Path('runs').glob('*/s*/cpu.json')):
        v=read(p)
        lines.append(f"- {p.parent.as_posix()} continuous e₂ {v['e_c_mHa']:.6f} mHa")
    for p in sorted(Path('runs').glob('*/cpu.json')):
        rows=read(p)['rows']
        mid=next(z for z in rows if z['locked']==11182)
        lines.append(f"- {p.parent.name} at 11182 locks, fit {mid['fit_mHa']:.6f} mHa, unshifted {mid['e2_mHa']:.6f} mHa. Final {rows[-1]['e2_mHa']:.6f} mHa")
    for p in sorted(Path('runs').glob('*_fit/report.json')):
        v=read(p)
        if v['status']!='VERIFIED':lines.append(f'- {p.parent.name} failed chemistry')
        else:
            m=read(p.parent/'base.cpu.json')['official']
            lines.append(f"- {p.parent.name} VERIFIED chemistry, e₂ {1000*m['error_2']:.6f} mHa, headroom {400-(1000*m['error_2'])**2:.5f} mHa²")
    best=None
    for p in sorted(Path('arms').glob('*/result.cpu.json')):
        v=read(p);m=v['official'];q=p.parent/'proof.json'
        label='VERIFIED chemistry' if v['passes'] else 'failed chemistry'
        line=f"- {p.parent.name} {label}, e₁ {1000*m['error_1']:.6f}, e₂ {1000*m['error_2']:.6f} mHa, λ_eff {m['lambda_eff']:.9f}"
        if q.exists():
            z=read(q)
            assert v['passes'] and z['source_sha256']==v['sha256']==sha(p.parent/'result.npz')
            assert z['checked']==30*v['addresses'] and z['max_nq']<=128 and z['z_pow']==0 and z['killed']==z['mutations']==90
            line+=f", VERIFIED traces {z['checked']} checks, 90/90, width {z['max_nq']}, {z['ccx']} CCX/pass, PROJECTED {z['projected_score']/1e6:.6f}M"
            if best is None or z['projected_score']<best[0]:best=z['projected_score'],p.parent,z
        lines.append(line)
    if best:
        value,folder,proof=best
        if not Path('best_submission.npz').exists() or sha('best_submission.npz')!=proof['source_sha256']:
            publish(folder/'result.npz',Path('best_submission.npz'))
        if not Path('best_proof.json').exists() or sha('best_proof.json')!=sha(folder/'proof.json'):
            publish(folder/'proof.json',Path('best_proof.json'))
        lines.insert(4,f"Best PROJECTED {value/1e6:.6f}M from {folder.name}, SHA-256 {proof['source_sha256']}\n")
    Path('RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

class Runner:
    def __init__(self,j):
        self.j=j
        self.progress=Path('progress')
        self.progress.mkdir(exist_ok=True)
    def stage(self,*args,gpu=False,force=False):
        args=list(map(str,args))
        key=hashlib.sha256(json.dumps(args).encode()).hexdigest()
        mark=self.progress/(key+'.done')
        if mark.exists():return
        print('Running',*args,flush=True)
        env=dict(os.environ)
        if not gpu:env['CUDA_VISIBLE_DEVICES']='-1'
        with subprocess.Popen([sys.executable,'-B','-u',*args],env=env) as proc:
            try:
                while True:
                    try:
                        rc=proc.wait(timeout=15)
                        if rc:raise subprocess.CalledProcessError(rc,args)
                        break
                    except subprocess.TimeoutExpired:
                        if time.monotonic()-self.j.last>=600:self.j.sync(active=True)
            except BaseException:
                if proc.poll() is None:proc.terminate()
                raise
        atomic_json(mark,args)
        if force or time.monotonic()-self.j.last>=600:
            summary();self.j.sync()
    def proof(self,name,short=False):
        folder=Path('arms')/name
        if not read(folder/'result.cpu.json')['passes']:return
        self.stage('lambda96.py',folder/'result.npz',force=True)
        for k in range(15):
            self.stage('batch96.py',folder,'strong',k)
        self.stage('batch96.py',folder,'gather',force=True)
        if not short:
            for row in read(folder/'proof.json')['rows']:
                if row['k'] and row['m']==30 and row['ccx']>270:
                    self.stage('leader96.py',name,row['k'])
            self.stage('batch96.py',folder,'gather','terminal',force=True)
    def sweep(self,base,r):
        fit=Path('runs')/base
        if read(fit/'report.json')['status']!='VERIFIED':return
        if r<11:
            folder=Path('arms')/base
            if not (folder/'config.json').exists():
                folder.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(fit/'base.npz',folder/'result.npz')
                rec=read(fit/'base.cpu.json')
                rec['path']=(folder/'result.npz').as_posix()
                atomic_json(folder/'result.cpu.json',rec)
                atomic_json(folder/'config.json',dict(batches={}))
            self.proof(base,True);return
        for label in ARMS:
            if not label.endswith(('s966','s2026')):continue
            arm=base+'__'+label
            folder=Path('arms')/arm
            control=label.startswith('B2close22')
            self.stage('trial96.py','arms',base,arm,5 if control else 7,1 if control else 2,14 if control else 24,force=True)
            self.proof(arm)
            if not label.startswith('B2close'):continue
            tag=arm+'_joint'
            self.stage('jointfit96.py',folder/'coupled0.npz',tag,4,force=True)
            ext=Path('extensions')/tag
            if read(ext/'best.json')['passes']:
                self.proof(tag)
            else:
                point=ext/'step3.npz'
                if not point.exists():point=ROOT/read(ext/'best.json')['path']
                self.stage('fixed96.py',point.relative_to(ROOT) if point.is_absolute() else point)
                for p in sorted((ext/('fixed_'+point.stem)).glob('fixed*.cpu.json')):
                    v=read(p)
                    if v['passes']:
                        self.stage('scale96.py',v['path'],'arms/'+arm+'_close',force=True)
                        self.proof(arm+'_close')
                        break
    def run(self,mode):
        jobs=[]
        for name,origin,r,c,seed,targets,densities in plan(mode):
            for target in targets:
                self.stage('gpu_v8.py','continuous',name,origin,r,c,seed,target,gpu=True,force=True)
                source=f'{name}/s{target:06d}'
                self.stage('evaluate95.py','runs/'+source,force=True)
                for density in densities:
                    slug=f'{name}_{target}_shl{density}'
                    self.stage('gpu_v8.py','lock',slug,source,density,gpu=True,force=True)
                    self.stage('ledger96.py',slug,force=True)
                    jobs.append((slug,r))
        for slug,r in jobs:
            self.stage('endgame96.py',slug,slug+'_fit',force=True)
        for slug,r in jobs:self.sweep(slug+'_fit',r)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=MODES,default=MODES[0])
    parser.add_argument('--drive',type=Path,default=Path('/content/drive/MyDrive/vqcc_chem_colab_v8'))
    parser.add_argument('--plan',action='store_true')
    a=parser.parse_args()
    if a.plan:
        print(json.dumps(list(plan(a.mode)),indent=2));return
    if not __debug__ or os.getenv('CUDA_VISIBLE_DEVICES') in ('','-1'):raise RuntimeError('A GPU runtime with assertions enabled is required')
    os.chdir(ROOT)
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
    if not a.drive.is_dir():raise FileNotFoundError(a.drive)
    if any(Path(x).exists() for x in ('runs','progress','arms','extensions')):raise RuntimeError('Use a fresh extraction. The notebook does this automatically.')
    check_inputs()
    subprocess.run([sys.executable,'-B','gpu_v8.py','probe'],check=True)
    j=Journal(a.drive/'runs'/a.mode)
    j.restore()
    runner=Runner(j)
    try:runner.run(a.mode)
    except BaseException:
        j.sync(active=True)
        raise
    summary();j.sync()
    print(Path('RESULTS.md').read_text())
if __name__=='__main__':main()
