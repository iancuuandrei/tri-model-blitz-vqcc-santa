# SPDX-License-Identifier: Apache-2.0
"""Non-promotable regression test for N1. Use 64-wave words and identity one-body placeholders."""
from trial101 import *
from designs101 import designs
from terminal101 import regular,omega
from physics import angles,words
from bank98 import refresh,derive
from replay101 import sym85
from columns93 import ends
def main():
    checkenv()
    p=HERE/'runs/probe10_T167_archived'
    v=json.loads((p/'cpu.json').read_text())
    assert digest(p/'grid.npz')==v['rows'][-1]['grid_sha256']
    z=dict(np.load(p/'grid.npz'));q,w,e=z['q'],z['w'],z['e']
    x=Raw();x.dual();x.e=e
    a=frame(words(angles(np.eye(76),e)),e,planted_shift(76))[0]
    q=np.vstack((a,q));pure(q)
    y=y_of(decode(q[76:],e),w);o,_=x.offsets(y,w)
    cfg=designs()['N1'];cfg.update(improve=8,quad=7)
    with TemporaryDirectory(dir=HERE,prefix='smoke') as folder:
        d=Path(folder)
        store(x,q,w,o,d/'identity.npz')
        out,w,o=project(x,d,d/'identity.npz',cfg,2,1)
        spec=cfg['chains']
        out=two(x,out,w,spec,2)
        derive(out,spec);refresh(x,out,w,o,spec,0.)
        records=[]
        for k,m in cfg['batches'].items():
            a,b=ends(out,k)
            op,st=omega(a,b) if m=='omega' else regular(a,b,m)
            v=sym85.verify_trace(op,a,b)
            print(k,m,v,flush=True)
            records.append(dict(k=k,mode=m,primary=v,method=st['method']))
        savejson(HERE/'exercise101.json',dict(test_only=True,placeholder='identity',packets=records,process=cpu_info()))
if __name__=='__main__':main()
