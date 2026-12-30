# SPDX-License-Identifier: Apache-2.0
"""A separate CUDA-hidden interpreter evaluates each checkpoint when sealed."""
import sys,time,os,subprocess
from working_set import limit_rss
limit_rss(1038)
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
root=Path('runs')/sys.argv[1]
ks=['152','167','182','197','212','217','227','227reset'] if root.name=='depth' else ['77','92','107','122','137']
if '--partial' in sys.argv:ks=ks[:-1]
for name in ks:
    p=root/('k'+name)
    end=time.monotonic()+540
    while not (p/'run.json').is_file():
        if time.monotonic()>end:raise RuntimeError('No new checkpoint')
        time.sleep(2)
    if not (p/'cpu.json').is_file():
        print('evaluating',p,flush=True)
        subprocess.run([sys.executable,'-u','-B','evaluate95.py',str(p)],check=True)

