# SPDX-License-Identifier: Apache-2.0
"""Bounded fixed-assignment screen for high residuals, scored on actual physical words."""
from joint96 import *
from scale96 import promote
def run(arm):
    checkenv()
    p=HERE/'arms'/arm/'coupled0.npz'
    cfg=json.loads((p.parent/'config.json').read_text())
    tag=arm+'screen'
    d=HERE/'extensions'/tag
    d.mkdir(parents=True)
    raw=Raw();raw.dual()
    inp=load()
    q,w,o=loadq(p);raw.e=np.load(p)['tree_edges']
    spec=cfg['chains']
    derive(q,spec)
    cfg.update(origin_screen=p.relative_to(HERE).as_posix(),input_screen=digest(p))
    savejson(d/'config.json',cfg)
    for j in range(3):step_joint(raw,q,w,o,spec,[.15,.08,.04][j],j)
    q,err=sweep(raw,spec,q,w,o,0)
    w,o=gap_retract(raw,y_of(decode(q[76:],raw.e),w),w,o)
    w,o,st=continuation(raw,q,w,o,10.,5e-7,.01978,n=215)
    q,err=sweep(raw,spec,q,w,o,1)
    info('fixed',st)
    r=save_result(raw,d,'step0',q,w,o,{},inp)
    savejson(d/'best.json',r)
    if r['passes']:promote(HERE/r['path'],HERE/'arms'/tag)
if __name__=='__main__':run(sys.argv[1])
