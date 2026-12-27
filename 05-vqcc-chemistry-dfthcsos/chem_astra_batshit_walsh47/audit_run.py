# SPDX-License-Identifier: Apache-2.0
"""Independent character, data, and artifact checks for the measured run."""
from pathlib import Path
import numpy as np
from random import Random
import hashlib,json,csv,zipfile,sys
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def js(x):return json.loads(Path(x).read_text())
def direct_test():
    from walsh import nativext,span,mul,bits
    rng=Random(311151)
    count=0;instances=0
    for n,b in [(4,4),(5,5),(6,3),(8,4)]:
        for r in range(2,9):
            F=[];N=n*b
            while len(F)<r:
                u=rng.getrandbits(N)
                if len(span(F+[u]))>len(F):F.append(u)
            rows=list(nativext(F,n,b,1<<r))
            expected=[]
            for v in range(1,1<<r):
                i=v.bit_length()-1
                P=[x^(F[i] if v>>j&1 else 0) for j,x in enumerate(F) if i!=j]
                cap=0
                for c in range(1,1<<b):
                    Y=[]
                    for x in P:
                        h=0
                        for j in bits(c):h^=x>>(j*n)
                        Y.append(h&((1<<n)-1))
                    cap+=(n-len(span(Y)))//2
                if 2*cap>=N-r+1:expected.append((P,cap))
                count+=1
            expected.sort(key=lambda p:-p[1])
            assert expected==rows,(n,b,r)
            instances+=1
    print('Direct-vs-Walsh',instances,count,flush=True)
    return dict(cases=instances,nonzero_syndromes=count)
def domain():
    seed=dict(np.load('inherited/guarded.npz'))
    out=dict(np.load('family/submission.npz'))
    assert set(seed)==set(out)
    assert all(np.array_equal(seed[x],out[x]) for x in seed if x!='angle_words')
    before=seed['angle_words'];after=out['angle_words']
    assert before.shape==after.shape==(1219,75) and 0<=after.min()<=after.max()<128
    # Track structural zeros directly, including both 32,96 cosine
    # zeros and 0,64 sine zeros. No floating-point threshold.
    zero=np.ones((1219,76),bool);zero[:,0]=False
    free=np.zeros_like(after,dtype=bool)
    for i,(a,b) in enumerate(seed['tree_edges']):
        free[:,i]=zero[:,a]
        assert np.all(zero[:,b])
        zero[:,b]=zero[:,a]|np.isin(before[:,i],[0,64])
        zero[:,a]|=np.isin(before[:,i],[32,96])
    changed=before!=after
    assert free.sum()==2315 and not (changed&~free).any()
    assert after.astype(np.uint8).tobytes()==Path('family.decoded/words.bin').read_bytes()
    def values(t):
        result=np.zeros((len(t),76));result[:,0]=1
        for i,(a,b) in enumerate(seed['tree_edges']):
            theta=np.pi*t[:,i]/64
            result[:,b]=result[:,a]*np.sin(theta)
            result[:,a]*=np.cos(theta)
        return result
    delta=np.max(np.abs(values(before)-values(after)))
    assert delta<1e-13
    by_k=changed.reshape(1219,15,5).sum(axis=(0,2)).tolist()
    return dict(seed_sha256=sha('inherited/guarded.npz'),dead_cells=int(free.sum()),edits=int(changed.sum()),
                live_edits=0,all_other_arrays_unchanged=True,maximum_rotation_change=float(delta),edits_by_loader=by_k)
def audit():
    K=[2,3,4,6,8,9,10,12,13,14]
    stats=domain();proof=js('family.proof.json');simd=js('avx512.json')
    assert simd['status']=='PASS' and simd['ccx_per_pass']==proof['ccx_per_pass']
    assert simd['hmr_per_pass']==sum(r['measurements'] for r in proof['loaders'])
    rows=js('splits.json');assert len(rows)==45
    char=direct_test()
    result=[];high_movements=0;odds=0
    for k,j in enumerate(proof['loaders']):
        assert j['k']==k and sha(f'family/angle_k_{k}.kmb')==j['sha256']
        assert sha(f'family.decoded/{k}.kmx')==j['decoded_sha256']
        assert j['qubits']<=128 and j['arbitrary_target_bits']==35 and j['valid_addresses']==1219
        assert j['phase_coefficients_zero'] and j['clean_workspace']
        assert j['z_pow']==j['word_controls']==j['target_to_target_cx']==0
        alt={z['split']:z['full_cache_ccx'] for z in rows if z['k']==k}
        assert len(alt)==3
        rec=dict(k=k,split='4+7' if k in K else '3+8',ccx=j['ccx'],qubits=j['qubits'],hmr=j['measurements'],
                 changed=stats['edits_by_loader'][k],**{'stationary_'+t:v for t,v in alt.items()})
        if k in K:
            q=js(f'final47/report{k}.json')
            assert q['edits']==rec['changed'] and q['ccx']==j['ccx']
            high_movements+=sum(g.get('switches',0)>0 for g in q['groups'])
            odds+=sum(g.get('odd_dependency',False) for g in q['groups'])
            rec.update(cache=79,products=q['products'],blocks=' + '.join(str(g['products']) for g in q['groups']))
        else:
            assert rec['changed']==0
            rec.update(cache=147,products=j['ccx']-147,blocks='96 + 2' if k==0 else '96')
        assert rec['cache']+rec['products']==j['ccx']
        result.append(rec)
    with open('counts.csv','w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
    summary=dict(domain=stats,walsh_check=char,loaders=result,groups_with_transvections=high_movements,odd_groups=odds,
                 total_by_split={t:sum(x['ccx'] for x in result if x['split']==t) for t in ('3+8','4+7')})
    print({k:v for k,v in summary.items() if k!='loaders'},flush=True)
    Path('audit.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':audit()
