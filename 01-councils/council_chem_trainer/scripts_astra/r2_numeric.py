"""Differentiate the live periodic term and reproduce the precision check with the actual FP32 subtraction."""
from r2_showdown import *
def precision(y,seed):
    rng=np.random.default_rng(seed)
    dy=rng.standard_normal(y.shape);dy*=1e-3*np.linalg.norm(y)/np.linalg.norm(dy)
    y1=y+dy;e0=y.T@y-M;e1=y1.T@y1-M
    a=y.astype('f');b=y1.astype('f')
    def anc(d):
        p=d.T@(a+.5*d)
        return e0.astype('f')+(p+p.T)
    methods={'direct':b.T@b-M.astype('f'),'true_delta':anc(dy.astype('f')),'cast_subtract':anc(b-a)}
    return {k:dict(relative=np.linalg.norm(v-e1)/np.linalg.norm(e1),delta_mHa=1e3*np.linalg.norm(v-e1)) for k,v in methods.items()}
def compare():
    u,w,sha0=checkpoint();tree=abstree(u,w);a=tree.encode(u)
    y=model(u,w)[1];z,y0,e=model(u,w);Y=y.reshape(-1,P);mu=dots(add(w@y),add(w@y))
    h=np.minimum(2.,np.maximum(1.e-8,.008*np.minimum(15.,(mu**.5)*abs(tree.decode(a)[1][2])/.048)**8))
    def live(a,w):return fg(a,w,tree,pen=(h,64.,0.))
    f,d,state=live(a,w)
    # Formula implemented in the peer's 02 M1, with all live coefficients in its objective.
    _,da,dw,_,v,amp,_,_=Zmd.eval_and_grad_angles(a,w,edges)
    direct=da+mu*amp**2*h*np.sin(128*a)/64.
    reported=vec(direct,dw)
    theta=unit((d-reported)[None])[0];v,k=split(theta,23)
    eps=1.e-6
    numerical=(live(a+eps*v,w+eps*k)[0]-live(a-eps*v,w-eps*k)[0])/(2*eps)
    assert abs(numerical-dot(d,theta))<1e-9
    info=dict(relative_grad_error=np.linalg.norm(d-reported)/np.linalg.norm(d),
              finite=numerical,full=dot(d,theta),partial=dot(reported,theta),
              missingW=np.linalg.norm(split(d-reported,23)[1]),missingAngle=np.linalg.norm(split(d-reported,23)[0]))
    out=dict(gradient=info,precision=[precision(Y,s) for s in (42,8731,5507)],peak=peak())
    print(out,flush=True);save('r2_numeric.json',out)
if __name__=='__main__':compare()
