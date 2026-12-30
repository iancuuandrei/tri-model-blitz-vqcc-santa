# SPDX-License-Identifier: Apache-2.0
"""Run native arithmetic screens. Refit into a fresh destination when requested."""
from pathlib import Path
import os,json,sys,subprocess
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[v]='1'
def main():
    specs=['9_6_26_1_25_18_-1_0_0_0','9_6_25_2_25_18_-1_0_0_0','9_6_26_1_25_25_-1_0_0_0','9_6_25_2_25_25_-1_0_0_0']
    if '--all' in sys.argv:
        specs=json.loads(Path('screens.json').read_text())
    refit='--refit' in sys.argv
    if refit:
        import numpy as np
        from exact import fit,reference,word36
        ref=reference()
        folder=Path('refitted')
        folder.mkdir(exist_ok=True)
    for key in specs:
        stem='n'+key
        args=key.split('_')
        f=Path(stem+'.raw')
        p=subprocess.run(['.\\sweep.exe',*args,str(f)],capture_output=True,check=True)
        s=p.stdout.decode().strip()
        print(s,flush=True)
        if not refit:continue
        w=np.fromfile(f,dtype='<u8')
        for r in (33,32):
            ww,a=word36(w)
            if r==32:ww,a=ww>>1,a[1:]
            e=(ww*(1<<(61-r))-ref[0]).view('i8')
            if abs(e/ref[1]).max()>6 or (abs(e)>ref[1]).sum()>200000:continue
            val=fit(ww,a,ref=ref)
            val.update(spec=list(map(int,args)),screen=s)
            print(stem,r,val['margin'],val['charge'],flush=True)
            (folder/f'{stem}_{r}.json').write_text(json.dumps(val,indent=2))
if __name__=='__main__':main()
