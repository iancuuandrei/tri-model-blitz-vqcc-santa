# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
s=Path('continuous139.py').read_text()
s=s[:s.index('            elif mode == "shrink15"')]+'''
            elif mode in ("warm","trim"):
                assert (ROOT/'receipts/corrected.raw.json').is_file()
                with np.load(ROOT/('inputs/9_127_48.npz' if mode=='trim' else 'inputs/warm.npz')) as z:u,w=z['U'],z['W']
                if mode=='trim':
                    w=run_shrink(p,u,w,c,rounds=15)
                    p.snap(u,w,name+'_trunc')
                u,w=run_lm(p,u,w,name+'_lm',left(1.),[(.32,1.3e-6,9e-5,128),(.72,6e-7,7e-5,176),(1.,3.5e-7,5e-5,214)],mu=3e-4 if mode=='trim' else 1e-4)
            else:raise ValueError(mode)
'''+s[s.index('        (out_dir / (name+".finished")'):]
s=s[:s.index("        if name=='15_95_29'")]+'''
        if mode=='warm' and v>=12.759001548475469:
            v,lam,path=12.759001548475469,46.92079393861967,ROOT/'inputs/warm.npz'
        dest=ROOT/'inputs'/(name+'.npz')
        shutil.copyfile(path,dest)
        gate=15.0
'''+s[s.index('        summary=dict'):]
Path('continuous146.py').write_text('# Modified for #146. SPDX-License-Identifier: Apache-2.0\n'+s)
s=Path('lock139.py').read_text()
s=s[:s.index('    stages,steps=')]+'    stages,steps=320,(200 if tag=="9_127_48" else 240)\n'+s[s.index('    with np.load(src)'):]
s=s.replace('beta=1.5e-6','beta=1.3e-6').replace('else 480','else 640').replace('job.polish(4,72)','job.polish(5,84)')
s=s[:s.index("    if tag=='15_95_29' and")]+'    release135(tag)\n'
Path('lock146.py').write_text('# Modified for #146. SPDX-License-Identifier: Apache-2.0\n'+s)

