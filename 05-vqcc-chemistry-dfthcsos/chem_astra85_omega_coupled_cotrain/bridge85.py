# SPDX-License-Identifier: Apache-2.0
"""Isolated trainer API, exact post-sign, cross-bank and child-compiler tests."""
import os,sys
env=dict(os.environ);cwd=os.getcwd()
import omega_cotrain85 as om
assert cwd==os.getcwd() and env==dict(os.environ)
assert not any(k in sys.modules for k in ('common','torch','chains80','trace80'))
from run85 import *
def main():
    x=load(42)
    H=weighted(x,.12);P=bank.output_basis(24,82)
    before=hasharr(x.q),hasharr(x.w)
    calls=[]
    def relax(t,h,p,idx):
        assert np.array_equal(p,P) and t.shape==h.shape==(1473,3,5)
        calls.append('relax')
        return t
    def refit(q,w,idx):
        calls.append('refit')
        assert np.array_equal(w,x.w.reshape(A-N,-1)[idx[N:]-N].reshape(w.shape))
        return exact_refit(decode(q[N:],x.e),w,x.M,1)
    res=om.lock_suffix(x.q,x.e,x.w,H,GA,2,24,sweeps=0,trials=1,relax=relax,refit=refit)
    assert calls==['relax','refit'] and res['refit'].shape==x.w.shape
    assert (hasharr(x.q),hasharr(x.w))==before
    test6=om.lock_suffix(x.q,x.e,x.w,H,GA,2,22,L=6,sweeps=1,trials=1)
    path=test6['q'][:,60:].reshape(A,3,5)
    assert abs(om.parity_loss_l6(bank.signed(path),test6['P']))<1e-12
    assert np.all(np.diff(test6['history'])<=1e-14)
    assert not np.array_equal(test6['order'],np.arange(A))
    q=np.load('tables/A_42_2_24_12.npz')['angle_words']
    scores=om.compile_chain(q[:,60:].reshape(A,3,5),P,12)
    l6=np.load('tables/A_42_1_30_6.npz')['angle_words']
    scores+=om.compile_chain(l6[:,65:].reshape(A,2,5),bank.output_basis(30),6)
    for i,r in enumerate(scores[:2]):
        full=json.loads(Path('results/A_42_2_24_12_full.json').read_text())
        assert r['checked']==full['rows'][i+13]['checked']
    from train85 import grad_theta
    rng=np.random.default_rng(815)
    th=x.q.astype(float)
    th[:,60:]+=rng.uniform(-1e-3,1e-3,(A,15))
    grad=grad_theta(x,th,x.w,x.o)
    def obj(t):
        u=decode(t,x.e)
        y=tensor(u[N:],x.w);e=matched(x.base-unpack(x.o.ravel()@y),u[:N])[0]
        r=y.T@y-x.M
        return np.vdot(r,r)+.12*np.vdot(e,e)
    errors=[]
    for sl in (slice(0,N),slice(N,A)):
        dr=np.zeros_like(th);dr[sl,60:]=rng.normal(size=th[sl,60:].shape)
        dr/=np.linalg.norm(dr)
        eps=2.e-5
        num=(obj(th+eps*dr)-obj(th-eps*dr))/(2*eps)
        errors.append(abs(num-np.vdot(dr,grad)))
    assert max(errors)<1.e-7,errors
    result=dict(import_pure=True,caller_unchanged=True,callbacks=calls,smoke=scores,peak=check(),
                multi_L6_order=test6['history'].tolist(),physical_gradient_errors=errors)
    save('results/bridge85.json',result)
    print(result)
if __name__=='__main__':main()
