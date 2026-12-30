"""Embed the 14-column prototypes into complete words for a chemistry falsification test."""
from chem import *
def run():
    z=np.load('inputs/R11B_ref.npz');raw=official_raw()
    rows=[]
    for n,J in [(1219,6),(1219,5),(1346,5),(1473,5)]:
        k=11 if J==6 else 13;R=(n-76)//127
        f=f'circuits/quad_{n}_{J}_14'
        t=np.load(f+'.npz');order=np.load(f+'_order.npy')
        e=z['tree_edges'];q=z['angle_words'][order]
        g=t['G'][np.arange(n)//16]
        w=plant(q,e,g)
        assert np.array_equal(w[:,(k-1)*J:k*J],t['prev'])
        source=w[:,k*J:(k+1)*J].copy()
        d=payload(t['prev'])^payload(source)
        assert np.array_equal(d&((1<<14)-1),payload(t['prev'])^payload(t['post']))
        w[:,k*J:(k+1)*J]=t['post']
        W=z['W'][:R].reshape(-1,37)[order[76:]-76].reshape(R,127,37)
        o=z['H2_I'][:R]-W.sum(1)
        v=official(w,e,W,o,raw)
        rec=dict(A=n,J=J,k=k,shape=f'{R}/127/37',changed_words=int(np.count_nonzero(w[:,k*J:(k+1)*J]!=source)),
            e1_mHa=v['error_1']*1000,e2_mHa=v['error_2']*1000,lambda_eff=v['lambda_eff'],chemistry=bool(v['gap_in_domain'] and v['E_gap']>3.914898 and v['Lambda']>49 and max(v['error_1'],v['error_2'])<=.020))
        print(rec,flush=True);rows.append(rec)
        save(f'results/quad_{n}_{J}_official.json',v)
        csvsave('prototype_chem.csv',rows)
        check()
if __name__=='__main__':run()
