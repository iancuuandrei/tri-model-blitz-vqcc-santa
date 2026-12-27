# SPDX-License-Identifier: Apache-2.0
"""Re-fit every sparse polynomial on the original integer rows and refresh the carry certificate."""
from predict import *
from lift import config as readplan
from build import compile_circuit
def refit(file):
    sp=config(file)
    ch=Chart(*sp['s'])
    ch.code(sp['code'])
    H,terms,bias=coefficients(sp)
    ch.prepare(H,sp['L'],mode=sp['mode'])
    print(file,ch.range,H.min(),H.max(),flush=True)
    rr=[ch.opt(n,False) for n in (33,32,31)]
    for a in rr:print(quick(a),flush=True)
    valid=[r for r in rr if r.get('margin',-1)>0]
    if not valid:return
    sp['angles']=min(valid,key=lambda r:r['charge']);sp['trials']=rr
    sp.update(C=[int(H.min()),int(H.max())],score=sp['angles']['margin'])
    name=Path(file).stem[3:]
    path=Path(f'analysis/sel{name}.json')
    path.write_text(json.dumps(sp,indent=2))
    run(path)
    c,meta=compile_circuit(name)
    print('cost',name,meta['estimate'],flush=True)
if __name__=='__main__':
    for job in sys.argv[1:]:
        try:refit(job)
        except Exception:
            import traceback;traceback.print_exc()
