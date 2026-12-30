# SPDX-License-Identifier: Apache-2.0
"""3+8 fallthrough with three measured high-wire releases at the end of the prefix."""
from pathlib import Path
import os,json,time,sys,shutil
import numpy as np
from emit import compile_folder
from archive import package
from verify_all import run as negative
def process(base,table,k,dest):
    from solve143 import run,parity,build,finish
    raw=np.load(table)['angle_words']
    work=dest/f'w{k}';work.mkdir(exist_ok=True)
    for f in ('relation.exe','cuts.so','libfinish.so','libpad.so','subalgebra.so'):
        if not (work/f).exists():shutil.copyfile(f,work/f)
    os.chdir(work)
    try:
        for alt in range(2):
            cover=run(k,raw,16,21,14,532+83*alt)
            if not cover:continue
            Path(f'paired{k}.json').write_text(json.dumps(cover)+'\n')
            os.environ['USE_PAD']='1' if k==0 else '0'
            if k==0:
                parity(k)
                info=json.loads(Path(f'pad{k}.json').read_text())[1]
            else:
                info={'phi':'0'}
            p=build(k,27,1000,1300,136+100*k+alt)
            if not p:continue
            r=json.loads(p.read_text());r[2]['phi']=info['phi'];p.write_text(json.dumps(r)+'\n')
            for z in range(4):
                try:finish(p,dest,1,testps=(5,4) if k==0 else (5,),startseed=711+z)
                except (AssertionError,ValueError,RuntimeError,StopIteration,TypeError) as err:
                    print('suffix rejected',k,str(err),flush=True)
                report=dest/f'report{k}.json'
                if report.is_file():
                    print('cost',k,json.loads(report.read_text())['ccx'],flush=True)
                    return
    finally:
        os.chdir(base)
def main():
    base=Path.cwd()
    table=(base/'diagnostic/submission.npz').resolve(strict=True)
    os.environ.update(LOAD_NPZ=str(table),TEMP=str(base),TMP=str(base),USE_PAD='1',USE_JOINT='1')
    if '--built' not in sys.argv:
        from native import compile_one
        for f in ('relation','subalgebra','finish','pad'):compile_one(f)
    dest=base/'work_diagnostic'/'bankwide'
    dest.mkdir(exist_ok=True)
    t0=time.monotonic()
    for k in range(15):
        if not (dest/f'angle_k_{k}.plan').exists():process(base,table,k,dest)
        print('loader',k,'elapsed',round(time.monotonic()-t0,1),flush=True)
        if '--pilot' in sys.argv:return
    name='diagnostic_wide'
    compile_folder(table,[Path('work_diagnostic/bank47'),Path('work_diagnostic/bankwide')],name)
    rec=package(name)
    proof=negative(name)
    assert proof['mutations_rejected']==240
    Path(name+'.negative.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(rec['per_k'],rec['ccx_pass'],rec['max_qubits'],flush=True)
if __name__=='__main__':main()
