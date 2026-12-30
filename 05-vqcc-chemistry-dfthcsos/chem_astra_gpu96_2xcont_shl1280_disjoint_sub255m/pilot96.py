# SPDX-License-Identifier: Apache-2.0
"""Development checks using only this run's own first probe. Excluded from the ranking."""
from polish96 import *
checkenv()
name=sys.argv[1]
folder=HERE/'pilot'/(name+('' if len(sys.argv)==2 else sys.argv[2]))
folder.mkdir(parents=True)
raw=Raw();raw.dual()
source=HERE/'runs/probe_k137/grid.npz'
assert digest(source)==json.loads((source.parent/'cpu.json').read_text())['rows'][-1]['grid_sha256']
z=dict(np.load(source));q,w,e=z['q'],z['w'],z['e']
raw.e=e
y=y_of(decode(q,e),w)
o=soften(raw,y,raw.offsets(y,w)[0],.10)
w,o=gap_retract(raw,y,w,o)
H=raw.base-unpack(o.ravel()@y_of(decode(q,e),w))
q1=one_grid(H,e,share=.068,inner=40)
q1=polish_one(H,q1,e,rounds=8)[0]
q=np.vstack([frame(q1,e,OFF[:76])[0],q]);pure(q)
store(raw,q,w,o,folder/'start.npz')
info('initial')
cfg=copy.deepcopy(ARMS[name])
project(raw,folder,folder/'start.npz',cfg,2,1)
solve_arm(raw,folder,load(),3,False)

