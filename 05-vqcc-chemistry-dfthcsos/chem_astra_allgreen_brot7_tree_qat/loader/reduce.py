# SPDX-License-Identifier: Apache-2.0
"""Sequential 3+8 search for the full-rank chart. Retain the cheaper proven plan per loader."""
import os,sys,shutil,json,time
from pathlib import Path
import native
def run():
    base=Path.cwd()
    table=(base/'diagnostic/submission.npz').resolve(strict=True)
    os.environ.update(LOAD_NPZ=str(table),TEMP=str(base),TMP=str(base),PYTHONDONTWRITEBYTECODE='1')
    for f in ('relation','subalgebra','finish','narrow','pad'):
        if '--built' not in sys.argv:native.compile_one(f)
    from solve143 import solve143
    from emit import compile_folder
    from verify_all import run as negative
    from archive import package
    root=base/'work_diagnostic'/'bank38'
    root.mkdir(exist_ok=True)
    started=time.monotonic()
    for k in range(15):
        d=root/f'w{k}';d.mkdir(exist_ok=True)
        for f in ('relation.exe','cuts.so','libfinish.so','libnarrow.so','libpad.so','subalgebra.so'):
            if not (d/f).exists():shutil.copyfile(f,d/f)
        dst=root/f'angle_k_{k}.plan'
        if dst.exists():continue
        os.chdir(d)
        try:
            for attempt in range(3):
                os.environ['ALTERNATIVE']=str(attempt)
                dest=d/f'try{attempt}';dest.mkdir(exist_ok=True)
                try:solve143(dest,[k])
                except (AssertionError,RuntimeError,FileNotFoundError,ValueError,StopIteration) as error:
                    print('retry',k,attempt,str(error),flush=True);continue
                report=dest/f'report{k}.json'
                if report.is_file():
                    rec=json.loads(report.read_text())
                    if not dst.exists() or rec['ccx']<json.loads((root/report.name).read_text())['ccx']:
                        shutil.copyfile(report,root/report.name)
                        shutil.copyfile(dest/dst.name,dst)
                    if rec['high']==143:break
        finally:os.chdir(base)
        print('loader',k,dst.exists(),'elapsed',round(time.monotonic()-started,1),flush=True)
    name='diagnostic_compact'
    compile_folder(table,[Path('work_diagnostic/bank47'),Path('work_diagnostic/bank38')],name)
    rec=package(name)
    proof=negative(name)
    assert proof['mutations_rejected']==240
    Path(name+'.negative.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(rec['per_k'],rec['ccx_pass'],rec['max_qubits'],flush=True)
if __name__=='__main__':run()
