# SPDX-License-Identifier: Apache-2.0
from start import *
from measure import prepare,decode156
from mapping import address
from refit import xy,basis,mat,ref,raw
from t_hyperplane import contract_general
from scipy.optimize import linear_sum_assignment
def run():
    data={}
    for name in ('35','37'):
        fixture=old/f'chem/base_11_127_{name}.npz'
        z=dict(np.load(fixture));v=decode156(z['angle_words'],z['tree_edges'])
        f,car,x,mid,h,order,sha=prepare('11_127_'+name)
        u=decode156(f['angle_words'],f['tree_edges'])
        delta=float(np.linalg.norm(xy(v,z['W'])-xy(u,f['W'])))
        assert delta<1e-12
        score=h[76:,70:]@(4.**np.array([3,3,3,3,2])-1)
        rec=json.loads(Path('chem/C_'+name+'_1_16_8.json').read_text())
        ex=np.array(rec['perm'][76:128])-76
        top=np.argsort(-score)[:48];group_top=np.argsort(-score[:127])[:48]
        assert set(group_top)<=set(ex)
        ncomp=0
        for path in sorted(Path('chem').glob('[BC]_'+name+'_*.npz')):
            obj=dict(np.load(path));q=obj['angle_words'];k=path.stem.split('_')
            j=75-5*int(k[2])
            if k[0]=='B':
                ix=address(1<<int(k[3]),len(q))[0]
                assert np.array_equal(q[:,j:],q[np.unique(ix,return_index=True)[1][ix],j:])
            else:
                p=np.array(json.loads(path.with_suffix('.json').read_text())['p'])
                ix=np.arange(16*int(k[4]),len(q))
                assert not np.any((q[ix]^q[ix//16*16])&((1<<p)-1))
            ncomp+=1
        data[name]=dict(input=g.sha256_file(fixture),topo_car5=sha,delta_Y=delta,checked=ncomp,top48_groups=np.bincount(top//127,minlength=11),global_top48_in_prefix=len(set(ex)&set(top)),local_top48_in_prefix=len(set(ex)&set(group_top)),permutation_exempted=ex)
    for path in sorted(Path('chem').glob('opt_*.npz')):
        z=dict(np.load(path));q=z['angle_words'];p=(1<<np.array([3,3,3,3,2]))-1
        assert not np.any((q[128:,70:]^q[np.arange(128,len(q))//16*16,70:])&p)
        data[path.stem]=dict(incoming_mixed_rank=len(contract_general(q[:,65:70]^q[:,70:75],low_bits=4)[1]),core_incoming_mixed_rank=len(contract_general(q[128:,65:70]^q[128:,70:75],low_bits=4)[1]))
    print(data['37'],cap());g.safe_dump_json('checks.json',data)
if __name__=='__main__':run()

