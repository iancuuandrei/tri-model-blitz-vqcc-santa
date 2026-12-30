from pathlib import Path
import numpy as np
from h1_bit7_q36 import correction,ROOT
from v3_model import fit,reference,load,words
import sys,json
def refit(src):
    cfg=json.loads(Path(src).read_text());spec=cfg['spec']
    k,q,D,P=load(5)
    h,vals=correction(cfg)
    U=2*(P+h[(P+2**18)>>6])+(((P>>6)^spec['parity'])&1)
    U^=(k>=9).astype('i8')
    try:
        from quick import fastwords as route
    except OSError:route=words
    W=route(k,q,U)
    del k,q,D,P,U
    X,T=reference()
    for n in (32,33):
        res=fit(W,X,T,n)
        spec.update(res)
        print(n,res['margin'],res['max_ratio'],res['c_rot'],flush=True)
        cfg['min_margin']=res['margin']
        (ROOT/f'refit_{n}.json').write_text(json.dumps(cfg,indent=2))
if __name__=='__main__':refit(sys.argv[1])
