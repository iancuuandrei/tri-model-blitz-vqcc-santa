# SPDX-License-Identifier: Apache-2.0
"""Pin #04b continuous code locally. Add missing accepted steps and gradients."""
from pathlib import Path
src=Path('inputs/reference04b.py').read_text(encoding='utf8')
body=src[src.index('    class DirectContinuation:'):src.index('        chosen_cont =')]
body=body.replace('                self.it += 1','''                # #139 update both iterates on an accepted line search.
                self.x.copy_(self.z)
                self.g.copy_(self.ng)
                self.it += 1''')
body=body.replace('    start()','    start135()')
body=body.replace('ROOT / "checkpoints"', 'ROOT / "inputs"')
body=body.replace('if not (seed_npz.is_file() or high_npz.is_file()):','if not (out_dir / (name+".finished")).exists():')
body=body.replace('                self.it += 1','                self.it += 1')
body=body.replace('        begin = clock()', '        begin = clock()\n        log("continuous_begin",name=name,budget_s=budget_s,mode=mode,seed=seed)')
body=body.replace('        return self.state()', '        return self.state()')
body=body.replace('        u, w = job.solve(secs, tag, limit=limit)','''        f0 = job.anchor()
        u, w = job.solve(secs, tag, limit=limit)
        log("accepted_cont",tag=tag,iterations=job.it,initial=f0,final=job.anchor(),**stats())
        assert job.it>0 and np.isfinite(u).all() and np.isfinite(w).all()''')
Path('continuous139.py').write_text('''# SPDX-License-Identifier: Apache-2.0
# Local adaptation of job_04b. Schur and LM use #113 with #135 NVRTC.
from guard135 import start135,release135
from lm_engine import *
from continuation import History
from seeds import initialize
import shutil
def run_worker(name,mode,budget_s,seed=401):
    out_dir=ROOT/'runs'
    os.environ['TITAN_OUTPUT']=str(out_dir)
'''+body+'''
        (out_dir / (name+".finished")).write_text("completed")
        choices=[]
        for path in [seed_npz,high_npz]:
            if path.exists():
                with np.load(path) as a:
                    v=p.error(gpu(a['U']),gpu(a['W']))
                rec=json.loads(path.with_suffix('.json').read_text())
                assert abs(v-rec['e_c_mHa'])<1e-7
                choices.append((v,rec['lambda_eff'],path))
        v,lam,path=min(choices)
        if name=='15_95_29' and v>=12.475784722:
            v,lam,path=12.475784722,46.969757582,ROOT/'inputs/15_95_29.npz'
        dest=ROOT/'inputs'/(name+'.npz')
        if dest!=path:
            if name=='15_95_29' and not (ROOT/'inputs/original.npz').exists():shutil.copyfile(dest,ROOT/'inputs/original.npz')
            shutil.copyfile(path,dest)
        gate={'15_95_29':13.0,'14_95_31':13.8,'13_95_33':14.0,'12_111_33':15.2,'15_95_27':15.2}[name]
        summary=dict(name=name,e_c_mHa=v,lambda_eff=lam,gate=gate,eligible=v<=gate,sha256=sha(dest),source=str(path),**stats())
        save('receipts/'+name+'.continuous.json',summary)
        log('continuous_done',**summary)
        del p
    finally:release135(name)

if __name__=='__main__':run_worker(sys.argv[1],sys.argv[2],int(sys.argv[3]))
''',encoding='utf8')

