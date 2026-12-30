# SPDX-License-Identifier: Apache-2.0
from common150 import *
from grid156 import *
from schur_fast import schur_numpy
src150=next(w.parent.glob("chem_v10_150_*"))/"chem"
def schur156(q,ed,W):
    out=[]
    for z,bw in zip(q.reshape(*W.shape[:2],75),W,strict=True):
        u=np.zeros((len(z),76));u[:,0]=1.
        du=np.zeros((len(z),75,76))
        for j,(a,b) in enumerate(ed):
            co=np.cos(z[:,j]*STEP156);sn=np.sin(z[:,j]*STEP156)
            u[:,b]=u[:,a]*sn;u[:,a]*=co
            du[:,:j,b]=du[:,:j,a]*sn[:,None]
            du[:,:j,a]*=co[:,None]
            du[:,j,a]=-u[:,b];du[:,j,b]=u[:,a]
        out.append(schur_numpy(u,bw,du))
    h=np.vstack(out)
    assert h.min()>-1e-10
    return h.clip(0)
def prepare(name,relaxed=False):
    base=c/name/'candidate.npz';f=dict(np.load(base));old=f['tree_edges']
    if name.startswith('11'):
        tag=name[-2:]
        order=np.array(json.loads((src150/f'mapping_{tag}.json').read_text())['new_to_old'])
        diag=np.load(src150/f'diag_{tag}.npz')['e1'][:76,order].clip(0)
        base=src150/f'topo_car5_{tag}.npz'; f=dict(np.load(base))
        assert np.array_equal(old[order],f['tree_edges'])
    else:
        z=f['angle_words']
        h=schur156(z[76:],old,f['W'])
        order=pack_order(old,h.sum(0))
        f['tree_edges']=old[order]
        f['angle_words']=z[:,order]
        diag=np.ones((76,75))
    ed=f['tree_edges'];q=f['angle_words'];car=((q[:,:5]>>6)^(q[:,:5]>>5))&1
    if not name.startswith("11"):
        car=make_car5_rows(len(q));x,mid=chart156(decode156(q,ed),ed,car)
        new=((np.rint(x)+mid)%128).astype('u1')
        assert abs(abs((decode156(new,ed)*decode156(q,ed)).sum(1))-1).max()<2e-12
        q=f['angle_words']=new
    check_planes(q,car,np.zeros(75,int))
    mid=64*car[:,np.arange(75)%5].astype(int)
    x=((q.astype(int)-mid+64)%128-64).astype(float)
    if relaxed:
        base=Path('chem/relax_'+name+'.npz');z=np.load(base)
        f['W']=z['W']
        x[76:],_=chart156(z['U'],ed,car[76:])
        u=decode156((x+mid)[76:],ed)
        assert np.max(abs(abs(np.sum(u*z['U'].reshape(-1,76),1))-1))<2e-12
    h=schur156((x+mid)[76:],ed,f['W'])
    return f,car,x,mid,np.vstack((diag,h)),order,g.sha256_file(base)
def snap(name):
    from refit import optimize_fit,update
    f,car,x,mid,h,order,sha=prepare(name)
    for count in (1,2,3,5):
        k=name+'_'+str(count);path=Path(f'chem/fit_{k}.json')
        if path.exists():continue
        p=widths([20]*count)
        H,v=optimal(x,h,p)
        q=((v+mid)%128).astype('u1')
        proof=check_planes(q,car,p,shared=False)
        z=update(f,angle_words=q)
        np.savez(f'chem/plan_{k}.npz',H=H,p=p)
        fit,info=optimize_fit(z,80,18)
        np.savez('chem/snap_'+k+'.npz',**fit)
        info.update(proof=proof,sha=sha,changed=int((q!=f['angle_words']).sum()))
        g.safe_dump_json(path,info)
        print(k,info['pre'],info['post'],info['seconds'],info['peak'],flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:snap(name)

