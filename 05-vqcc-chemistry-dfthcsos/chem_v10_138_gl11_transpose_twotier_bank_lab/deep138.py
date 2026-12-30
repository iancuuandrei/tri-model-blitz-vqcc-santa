# SPDX-License-Identifier: Apache-2.0
"""Second independent raw test with ALL submitted angles frozen.
Refit weights and offsets, retaining exact circuit input words."""
from raw138 import *
def deeper(tab,q):
    z=tab.z;e=z['e']
    u=decode(q[76:],e).reshape(*z['W'].shape[:2],76)
    u/=np.linalg.norm(u,axis=-1,keepdims=True)
    w=exact_blocks(u,z['W'],24)
    H,y,w,o=offset(u,w)
    one=decode(q[:76],e)
    for _ in range(8):
        H,o,norm=bend_packed(one,H,w,o,y,g0,float('inf'))
        if not norm:break
    return w,o+w.sum(1)
def run_deep():
    assert Path('raw_done.json').is_file()
    start()
    folder=Path('deep');folder.mkdir(exist_ok=True)
    cases0=[json.loads(p.read_text()) for p in Path('raw').glob('*_mode*.json')]
    for r in inputs:
        tab=Table(r);z=tab.z
        chosen={label(r,0,15,3,10,1)}
        for n in (7,10,14,15):
            for mode in (1,2,3):
                candidate=min((x for x in cases0 if x['r']==r and x['nj']==n and x['mode']==mode and x['changed'] and 'reused' not in x),key=lambda x:x['error_2'])
                chosen.add(label(r,candidate['fi'],n,mode,candidate['m'],candidate['L']))
        for key in sorted(chosen):
            f=folder/(key+'.json')
            if f.exists():continue
            t=time.time()
            rec=json.loads((Path('raw')/(key+'.json')).read_text())
            q,js=tab.make(rec['fi'],rec['nj'],rec['m'],rec['L'])
            assert rec['projected']==qhash(q)
            for j in js:
                stiff=z['stiff'][rec['fi'],tab.h,j]
                assert np.array_equal(q[stiff,5*j:5*j+5],tab.q[stiff,5*j:5*j+5])
            w,h2=deeper(tab,q)
            m=score(q,w,h2,z['e'])
            m.update(key=key,qhash=qhash(q),seconds=time.time()-t,peak_bytes=peak(),sweeps=24,frozen=True)
            if key==label(r,0,15,3,10,1):
                verified=np.load(f'circuits/{tab.a}_sparse/words.npz')['q']
                assert np.array_equal(q,verified)
                m['matches_verified_family']=f'{tab.a}_sparse'
            if m.get('matches_verified_family') or m['pass_chemistry'] or (rec['nj']==7 and rec['mode']==1):
                np.savez(f.with_suffix('.npz'),W=w,H2_I=h2,tree_edges=z['e'],brot=7,angle_words=q,**fixed()[0])
            save(f,m)
            print(key,m['error_1']*1000,m['error_2']*1000,m['lambda_eff'],peak(),time.time()-t,flush=True)
    save('deep_done.json',dict(peak_bytes=peak(),records=len(list(folder.glob('*.json')))))
if __name__=='__main__':run_deep()
