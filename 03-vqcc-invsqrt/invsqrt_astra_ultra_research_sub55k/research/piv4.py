# SPDX-License-Identifier: Apache-2.0
"""Exchange the affine projection basis for a different fourth rounding bit."""
from mux4lp import *
import pivot,inspect
def tune(src,tag,seed=35183,it=50):
    assert not (BASE/f'receipts/{tag}_search.json').exists()
    assert not (BASE/f'receipts/{tag}_winner.json').exists()
    body=inspect.getsource(pivot.search)
    body=body.replace("json.loads((BASE/'receipts/cbase6.json').read_text())['fits'][1]['mods']","read('mux4lp')['iterations']['1']['mods']")
    body=body.replace("w=t=cube_table(6)","w=t=table()")
    ns=dict(pivot.__dict__,table=table,read=read)
    exec(compile(body,'pivot4','exec'),ns)
    ns['search'](src,tag,seed,it)
if __name__=='__main__':tune(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
