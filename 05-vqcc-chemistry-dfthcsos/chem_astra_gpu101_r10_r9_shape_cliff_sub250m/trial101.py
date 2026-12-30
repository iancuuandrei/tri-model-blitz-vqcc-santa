# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# SPDX-License-Identifier: Apache-2.0
"""Same-grid low-normalization warm starts for each hash-checked parent."""
from polish96 import *
from designs101 import designs
def run():
    checkenv()
    source,arm,design,rounds,tries,steps,opts=sys.argv[1:8]
    assert source in ('end9','end10','end41') and arm.replace('_','').isalnum()
    path=HERE/'arms'/arm
    path.mkdir(parents=True,exist_ok=True)
    assert not (path/'report.json').exists()
    raw=Raw();raw.dual()
    base=HERE/'runs'/source/'base.npz'
    rec=json.loads(base.with_suffix('.cpu.json').read_text())
    assert digest(base)==rec['sha256'] and rec['passes']
    cfg=designs()[design]
    cfg.pop('projected_ccx',None)
    assert rec['addresses']==76+np.prod(rec['shape'][:2])
    cfg.update(source_run=source,rounds=int(rounds),tries=int(tries),design=design,options=opts,steps=int(steps))
    for arg in opts.split(','):
        if arg=='wf':cfg['waterfill']=True
        elif arg=='scr':cfg['screen']=True
        elif arg.isdigit():cfg['seed']=int(arg)
        elif arg.startswith('v'):cfg['variant']=int(arg[1:])
        elif arg.startswith('imp'):cfg['improve']=int(arg[3:])
        elif arg.startswith('quad'):cfg['quad']=int(arg[4:])
        else:assert arg in ('std','short')
    if not (path/'config.json').exists():
        project(raw,path,base,cfg,int(rounds),int(tries))
    else:
        old=json.loads((path/'config.json').read_text())
        assert old['source']==digest(base) and all(old[s]==cfg[s] for s in ('options','seed','design','rounds','tries','steps'))
        assert digest(path/'projected.npz')==old['initial']
    solve_arm(raw,path,load(),int(steps),'short' not in opts)
if __name__=='__main__':run()
