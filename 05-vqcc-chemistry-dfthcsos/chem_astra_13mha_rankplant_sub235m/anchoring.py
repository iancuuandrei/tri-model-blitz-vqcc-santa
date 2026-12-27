# SPDX-License-Identifier: Apache-2.0
"""Independent full-space checks on the joint optimizer outputs."""
from bounds import *
def verify(tags):
    v,a,g0=load()
    seed=np.load('linked_lambda_0.09.npz')
    orig=seed['W']
    anchor=(seed['H2_I']-orig.sum(1)).ravel()@makeY(seed['V'],orig)
    output={}
    for name in tags:
        w,o,u,r=stored(name)
        x=makeY(u,w)
        p=(u[:,:,i]*u[:,:,j]*fac).reshape(-1,len(fac))
        q,_,_=qr(p.T,mode='economic',pivoting=True,check_finite=False)
        H=q.T@v
        floor=1000*float(np.linalg.norm(v-q@((H@q)@q.T)))
        best_anchor=1000*float(np.linalg.norm(anchor-q@(q.T@anchor)))
        drift=1000*float(np.linalg.norm(o.ravel()@x-anchor))
        e2=1000*float(np.linalg.norm(v-x.T@x))
        rows=from_words(np.load(Path(name)/'submission.npz')['angle_words'][:76],7)
        metrics=measure(a,g0,x,w,o,rows,e2/1000)
        assert abs(e2-json.loads(Path(name+'.json').read_text())['calibrated']['e2_mHa'])<1.e-6
        assert floor<=e2+1.e-7 and best_anchor<=drift+1.e-7
        output[name]=dict(sum_r=sum(r),e2_floor_mHa=floor,anchor_floor_mHa=best_anchor,anchor_actual_mHa=drift,metrics=metrics)
        print(name,output[name],flush=True)
        Path('anchor_bounds.json').write_text(json.dumps(output,indent=2)+'\n')
if __name__=='__main__':verify(['linked_-1','linked_2','stepped'])
