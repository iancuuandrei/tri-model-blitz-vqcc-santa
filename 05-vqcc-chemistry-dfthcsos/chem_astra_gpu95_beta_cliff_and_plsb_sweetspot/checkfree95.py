# SPDX-License-Identifier: Apache-2.0
from recovery95 import *
def main():
    checkenv()
    f=HERE/'runs'/sys.argv[1];m=json.loads((f/'report.json').read_text())
    assert digest(f/'grid.npz')==m['grid_sha256']
    z=dict(np.load(f/'grid.npz'))
    x=Raw();x.dual();x.e=z['e']
    q,w=z['q'],z['w']
    y=tensor(decode(q,x.e),w)
    o,_=x.offsets(y,w);w,o=gap_retract(x,y,w,o);w,o=rotate(w,o,iters=140)
    h=x.base-unpack(o.ravel()@tensor(decode(q,x.e),w))
    a,*_=v8.one_grid_solve(h,x.e,np.zeros((76,5),dtype='u1'),share=.065,inner=32,polish_rounds=10)
    path=f/'free.npz';store(x,np.vstack([a,q]),w,o,path)
    v=table(path,load());savejson(path.with_suffix('.cpu.json'),v)
    print(v['official'],v['passes'],v['process'])
if __name__=='__main__':main()
