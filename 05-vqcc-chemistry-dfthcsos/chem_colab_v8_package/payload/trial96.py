# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""A run on an identified free base, with restart only from authenticated projections."""
from polish96 import *
checkenv()
root,source,arm=sys.argv[1:4]
assert root in ['arms','development']
assert (HERE/'runs'/source).resolve().is_relative_to(HERE/'runs')

if root=='development' and arm not in ('A3six','B3mixs'):
    # The first controls used the original ten-word traversal and tie order.
    import project96,polish96,codes
    project96.solve=polish96.solve=codes.solve
path=HERE/root/arm
path.mkdir(parents=True,exist_ok=True)
assert not (path/'report.json').exists()
raw=Raw();raw.dual()
base=HERE/'runs'/source/'base.npz'
rec=json.loads(base.with_suffix('.cpu.json').read_text())
assert digest(base)==rec['sha256'] and rec['passes']
cfg=copy.deepcopy(ARMS[arm.split('__')[-1]])
if not (path/'config.json').exists():
    rounds,tries=map(int,sys.argv[4:6])
    cfg.update(source_run=source,rounds=rounds,tries=tries)
    project(raw,path,base,cfg,rounds,tries)
else:
    old=json.loads((path/'config.json').read_text())
    assert old['source']==digest(base) and old['seed']==cfg['seed']
steps=int(sys.argv[6])
solve_arm(raw,path,load(),steps,'--screen' not in sys.argv)

