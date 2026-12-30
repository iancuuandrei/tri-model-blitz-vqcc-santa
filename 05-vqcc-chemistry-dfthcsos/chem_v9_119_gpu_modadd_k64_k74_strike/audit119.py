# SPDX-License-Identifier: Apache-2.0
"""Verify checkpoint hashes, shared-angle semantics, provenance, all cached
metrics, and perform a standalone scalar finite-difference gradient test."""
from common import *
from replay119 import selected,inputs
from pathlib import Path
import math
def scalar_test():
    # Differentiate the selected model's exact FP64 objective on one joint
    # (bank, shift, W) line without importing any CUDA training modules.
    rec=min(selected(),key=lambda d:d['e2_mHa'])
    file=ROOT/'checkpoints'/(rec['tag']+'.npz')
    import span
    z=np.load(file)
    U,W,B,A,pi,ed=z['U'],z['W'],z['B'],z['alpha'],z['pi_map'],z['tree_edges']
    x=np.arange(80,76+np.prod(W.shape[:2]))
    take=pi[x//16]*16+x%16
    rng=np.random.default_rng(119)
    dB=rng.normal(size=B.shape)
    dA=rng.normal(size=A.shape);dA[:5]=0
    dW=rng.normal(size=W.shape)*.003
    th=np.vstack((z['free4'],B.reshape(-1,75)[take]+A[x//16]))
    ht=np.vstack((np.zeros((4,75)),dB.reshape(-1,75)[take]+dA[x//16]))
    def calc(t,grad=False):
        a=th+t*ht
        u,amp=span.decode_angles(a,ed,True)
        w=W+t*dW
        y=span.build_Y(u.reshape(U.shape),w)
        E=y.T@y-span.M_MMAP
        if not grad:return .25*float(np.vdot(E,E))
        gy=(y@E).reshape(len(w),-1,D)
        gw=span.proj_P(u.reshape(U.shape))@gy.swapaxes(1,2)
        gu=2*(span.unpack_sym(w@gy).reshape(-1,N,N)@u[:,:,None]).squeeze(-1)
        gt=np.empty_like(th)
        for k in reversed(range(75)):
            l,r=ed[k]
            s,c=np.sin(a[:,k]),np.cos(a[:,k])
            gt[:,k]=amp[:,k]*(c*gu[:,r]-s*gu[:,l])
            gu[:,l]=c*gu[:,l]+s*gu[:,r]
        gb=np.zeros_like(B).reshape(-1,75);ga=np.zeros_like(A)
        np.add.at(gb,take,gt[4:])
        np.add.at(ga,x//16,gt[4:])
        return float(np.vdot(gb,dB)+np.vdot(ga,dA)+np.vdot(gw,dW))
    grad=calc(0,True)
    h=2e-6
    f=lambda h:(calc(h)-calc(-h))/(2*h)
    fd=(4*f(h/2)-f(h))/3
    rel=abs(grad-fd)/max(abs(grad),abs(fd),1e-14)
    assert rel<1e-4 or abs(grad-fd)<1e-9,(grad,fd,rel)
    return dict(tag=rec['tag'],analytic=grad,central_Richardson=fd,relative=rel)
def main():
    raw=json.loads(Path('replay_continuous.json').read_text())
    rows=selected()
    assert len(rows)==len(raw['checks'])==36
    for s,r in zip(rows,raw['checks']):
        assert s['tag']==r['tag'] and s['sha256']==r['sha256']==sha(r['file'])
        assert s['lambda_eff']<47. and r['angle_model_checked']
    attempts=[]
    for f in sorted(Path('checkpoints').glob('*.json')):
        m=json.loads(f.read_text())
        assert m['sha256']==sha(f.with_suffix('.npz')) and m['source_sha256']==sha(m['source'])
        attempts.append(m)
    ctx=json.loads((SRC/'inputs.json').read_text())
    assert sha(SRC/'M.npy')==ctx['packed_sha256'] and sha(SRC/'context.npz')==ctx['context_sha256']
    check=scalar_test()
    data=dict(continuous_checks=len(rows),attempts=len(attempts),gradient_check=check,packed_sha256=ctx['packed_sha256'],context_sha256=ctx['context_sha256'],peak_bytes=peak(),pins=inputs())
    assert peak()<=850000000
    save('audit119.json',data)
    print(data)
if __name__=='__main__':main()

