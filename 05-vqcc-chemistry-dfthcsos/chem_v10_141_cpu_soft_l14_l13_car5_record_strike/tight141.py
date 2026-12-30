# SPDX-License-Identifier: Apache-2.0
from fixed141 import *
def choose():
    rows=json.loads(Path('fixed.json').read_text())
    if Path('tight.json').exists():rows+=json.loads(Path('tight.json').read_text())
    return min((r for r in rows if r['official']['pass_all']),key=lambda r:r['official']['lambda_eff'])
import wave141 as wave
def main():
    wave.start=time.monotonic();wave.inp=rawinit();wave.jfile='tight.json'
    rows=[]
    for j,(eta,alpha,cut,it) in enumerate([(4.8e-5,85.,.019975,230),(7.5e-5,115.,.019974,210),(1.e-4,145.,.019975,190)]):
        best=choose()
        t=load(root/'tables'/(best['name']+'.npz'))
        tt,info=optimize(t,it,eta,alpha,cut,gap=3.9149005)
        tt,info['fraction']=lines(t,tt,limit=.01999980)
        w1,o1=lf.rotate(tt[2],tt[3],n=100)
        log('tight134_%d'%j,(*tt[:2],w1,o1),rows,dict(kind='coupled',parent=best['name'],fit=info))
    best=choose()
    q,e,w,o=load(root/'tables'/(best['name']+'.npz'))
    u=co.decode(q,e)
    # Adjust the physical identity offsets in the tangent space at fixed W.
    off,meta=lf.tangent_table(u[76:].reshape(*w.shape[:2],76),w,o,u[:76],steps=100,one_limit=19.99975)
    log('tight134_tan',(q,e,w,off),rows,dict(kind='offset-tangent',parent=best['name'],meta=meta))
    best=choose()
    print('BEST',best['name'],best['official']['lambda_eff']*405*13633,flush=True)
if __name__=='__main__':main()

