# SPDX-License-Identifier: Apache-2.0
"""Run the in-tree optimizers once the builder has finalized the raw member."""
from pathlib import Path
import json, sys, time, subprocess, os
root=Path(__file__).resolve().parent
def run(name,extra,hops):
    f=root/name
    assert f.parent==root
    dest=f/f'post_{extra}_{hops}'
    cmd=[sys.executable,'-B','-u',str(root/'post.py'),name]
    if not (dest/'post.json').exists():
        with (f/f'post_{extra}_{hops}.log').open('w') as stream:
            subprocess.run(cmd+['--extra',str(extra),'--hops',str(hops)],check=True,stdout=stream,stderr=subprocess.STDOUT)
    stats=json.loads((dest/'post.json').read_text())
    path=dest/stats['output']
    info=json.loads(path.with_suffix('.resources.json').read_text())
    print(path,info['Q'],info['static_T'],info['sha256'],flush=True)
    (f/f'post_{extra}_{hops}.done').write_text(str(path.relative_to(root).as_posix())+'\n')
if __name__=='__main__':
    os.chdir(root)
    names=sys.argv[1:] or ['early','hybrid']
    end=time.time()+1800
    while names and time.time()<end:
        for name in names.copy():
            folder=root/name
            if (folder/'wires.json').is_file() and (folder/'scalar_handoffs.json').is_file():
                run(name,0,8)
                names.remove(name)
            elif (folder/'build.log').exists() and 'Traceback (most recent call last)' in (folder/'build.log').read_text():
                print(name,'compiler error, see build.log',flush=True)
                names.remove(name)
        if names:time.sleep(5)
    if names:raise SystemExit('Not finalized: '+str(names))
