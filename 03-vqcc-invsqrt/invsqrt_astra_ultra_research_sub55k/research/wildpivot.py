# SPDX-License-Identifier: Apache-2.0
"""Exchange the shortened MAIN features on the actual coupled word table."""
from wildcasc import *
import inspect,pivot
def alltable(code):
    f=BASE/f'scratch/wca{1000+code}.bin'
    assert f.stat().st_size==N*40
    return np.memmap(f,mode='r',dtype=np.dtype(TS.descr[4:]),shape=(N,))
def go(code,src,tag,n=32,seed=6521):
    assert not (BASE/f'receipts/{tag}_search.json').exists()
    assert not (BASE/f'receipts/{tag}_winner.json').exists()
    code=int(code)
    body=inspect.getsource(pivot.search)
    body=body.replace("json.loads((BASE/'receipts/cbase6.json').read_text())['fits'][1]['mods']","read('wco_'+str(code))['winner']['mods']")
    body=body.replace('w=t=cube_table(6)','w=t=alltable(code)')
    body=body.replace("keys=[tuple(k) for k in json.loads((BASE/'receipts/bus_start.json').read_text())['columns']]","keys=trunc()")
    ns=dict(pivot.__dict__,alltable=alltable,read=read,code=code,trunc=trunc)
    exec(compile(body,'wildpivot','exec'),ns)
    ns['search'](src,tag,int(seed),int(n))
if __name__=='__main__':go(*sys.argv[1:])
