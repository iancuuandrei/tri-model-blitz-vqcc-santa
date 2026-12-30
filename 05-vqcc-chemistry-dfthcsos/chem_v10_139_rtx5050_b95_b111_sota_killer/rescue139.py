# SPDX-License-Identifier: Apache-2.0
"""Unrestricted grid and H2_I recovery from a fully locked table, then raw replay."""
from guard135 import start135,release135
start135()
from trellis139 import *
def repair(p,src):
    with np.load('exports/'+src+'.npz') as z:
        q,e,w=z['angle_words'],z['tree_edges'],z['W']
        o=z['H2_I']-w.sum(1)
    tag=src+'_repair'
    file=fit(p,tag,q,e,w,o,{},dict(source=src))
    flush()
    verify([file])
    r=json.loads(Path('receipts/'+tag+'.raw.json').read_text())
    if r['chemistry_pass']:run(p,tag,'flex_'+tag)
if __name__=='__main__':
    p=Problem()
    for arg in sys.argv[1:]:repair(p,arg)
    del p
    release135('rescue')

