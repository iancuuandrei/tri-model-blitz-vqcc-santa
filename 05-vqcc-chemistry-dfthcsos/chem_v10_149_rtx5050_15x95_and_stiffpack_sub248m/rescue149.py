# SPDX-License-Identifier: Apache-2.0
"""Retain the new low-mask checks while reopening the surrounding bank assignments."""
from bank98 import *
from fit144 import measure,save
from engine144 import context
from weights94 import exact_refit
import soft144,polish96,joint96
soft144.install()
raw,inputs=context()
base_proposal=polish96.proposal
def restricted(x,g,h,spec,start,margin,conditional=False):
    # The third node of island 6..8 has a fixed difference from the second.
    # An equal lane xor at all three nodes preserves both differences.
    alt=[dict(m,mode='tied') if m['start']==6 else m for m in spec]
    return base_proposal(x,g,h,alt,start,margin,conditional)
def run(name):
    q,w,o=loadq(Path('exports')/(name+'.npz'))
    raw.e=np.load(Path('exports')/(name+'.npz'))['tree_edges']
    reduced=name.startswith(('a20_14','strict20_14'))
    polish96.proposal=joint96.proposal=restricted if reduced else base_proposal
    spec=json.loads(Path('partition.json' if reduced else 'partition_'+name+'.json').read_text())
    derive(q,spec)
    d8=q[:,35:40]^q[:,40:45]
    folder=HERE/'extensions'/('rescue_'+name)
    folder.mkdir(exist_ok=True,parents=True)
    records={}
    def write(label):
        if reduced:assert np.array_equal(q[:,35:40]^q[:,40:45],d8)
        return save(raw,folder,label,q,w,o,records,inputs)
    def mark():
        best=min(records.values(),key=lambda z:(not z['passes'],max(0.,max(z['official']['error_1'],z['official']['error_2'])-.02),z['official']['lambda_eff']))
        savejson(folder/'best.json',best)
    info('rescue',name)
    write('start')
    if reduced:
        w=exact_refit(decode(q[76:],raw.e),w,raw.target,5)
        q,_=sweep(raw,spec,q,w,o,0)
    for i,alpha in enumerate([.016,.005,.002]):
        if i: q,w,o=loadq(HERE/json.loads((folder/'best.json').read_text())['path'])
        for j in range(7):
            if j==0:refresh(raw,q,w,o,spec,alpha)
            if not step_joint(raw,q,w,o,spec,alpha,j):break
            if j==3:q,_=sweep(raw,spec,q,w,o,i)
        q,_=sweep(raw,spec,q,w,o,i)
        w,o=gap_retract(raw,y_of(decode(q[76:],raw.e),w),w,o)
        w,o,st=continuation(raw,q,w,o,18.,[3e-7,1.e-7,2.e-8][i],.01986,n=200)
        q,_=sweep(raw,spec,q,w,o,i)
        rec=write('step'+str(i));mark()
        if rec['passes'] or max(rec['official']['error_1'],rec['official']['error_2'])>.023:break
    print('done',name,(folder/'best.json').read_text(),flush=True)
for name in sys.argv[1:]:run(name)


