# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import subprocess,sys,json,math,os
import numpy as np
from exact import fit,reference,word36
ref=reference()
def run(name,spec):
    path=Path(name+'.raw')
    proc=subprocess.run(['.\\refine.exe',*map(str,spec),str(path)],capture_output=True,check=True)
    s=proc.stdout.decode().strip()
    print(name,s,flush=True)
    w=np.fromfile(path,dtype='<u8')
    for r in [33,32]:
        fn=Path(name+'_'+str(r)+'.json')
        if fn.exists():continue
        ww,a=word36(w)
        if r==32:ww,a=ww>>1,a[1:]
        e=(ww*(1<<(61-r))-ref[0]).view('i8')
        print('raw',r,abs(e/ref[1]).max(),(abs(e)>ref[1]).sum(),flush=True)
        if abs(e/ref[1]).max()>6 or (abs(e)>ref[1]).sum()>200000:continue
        v=fit(ww,a,ref=ref)
        v.update(spec=spec,screen=s)
        print(name,r,v['margin'],v['failed'],v['charge'],flush=True)
        fn.write_text(json.dumps(v,indent=2))
for item in sys.argv[1:]:
    spec=list(map(int,item.split('_')))
    run('n'+item,spec)

