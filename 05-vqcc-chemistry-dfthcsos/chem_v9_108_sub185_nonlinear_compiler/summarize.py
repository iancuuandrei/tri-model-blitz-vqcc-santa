# SPDX-License-Identifier: Apache-2.0
"""Consolidate native receipts. All reported costs exclude chemistry certification."""
from native import *
from costs_prepare import SpinFreeData_V1
import json,math
from fractions import Fraction
def parse(x):return [json.loads(l) for l in Path(x+'.jsonl').read_text().splitlines()]
def model(r,b,c):
    x=SpinFreeData_V1(R=r,B=b,C=c,N=76,chi=10,beta=7)
    a=x.outer_state_prep_qubit_cost();d=x.inner_state_prep_qubit_cost()
    q=int(a['persistent']+d['persistent']+35+max(a['temporary'],d['temporary'],82))
    t=int(x.outer_state_prep()+x.inner_state_prep()+x.givens_rotations())
    return q,t
def bound(q,t,l):
    return math.ceil((Fraction(200000000,q)/Fraction(str(l))-t)/2)-1

def main():
    grid=parse('grid')
    struct=parse('structured');window=parse('window')
    assert (len(grid),len(struct),len(window))==(76,12,12)
    fam={A:parse('family_'+str(A)) for A in [1501,1588]}
    extra=parse('protected')
    assert len(extra)==4
    rows=grid+struct+window+extra+fam[1501]+fam[1588]
    assert len(set(r['name'] for r in rows))==len(rows)
    for r in rows:
        assert r['sha256']==sha(Path('circuits/'+r['name']+'.kmb').read_bytes())
        assert r['strict_xor'] and r['q']<=128 and r['shots_each']==r['A']*64
        assert r['mean']==sum(r['executed'])/(2*r['shots_each'])
        assert not any(v for k,v in r.items() if k.endswith('_errors') or k=='z_pow')
    src=BASE/'chem_astra100_certify_gpu98_260m_allgreen/src/inputs/N1final.npz'
    other=BASE/'chem_v9_106_gpu_v9_locking_strike/checks/a1_4.npz'
    with np.load(src) as f:ref=f['angle_words']
    integrated={}
    for A in [1501,1588]:
        t=np.load(f'family_{A}.npy')
        actual=Path(f'replay_{A}.json')
        info=json.loads(actual.read_text())
        assert info['table_sha256']==sha(Path(f'family_{A}.npy').read_bytes())
        assert info['bidirectional_cost']==2*sum(x['ccx'] for x in fam[A])
        assert all(r['batch']==k for k,r in enumerate(fam[A]))
        assert np.array_equal(t[:76],ref[:76])
        matches=t[:1473]==ref
        integrated[A]=dict(replay=info,all_one_body_rows_equal=True,exact_original_rows=int(matches.all(axis=1).sum()),
            exact_original_words=int(matches.sum()),delta_count_per_loader=[r['ccx'] for r in fam[A]])
    limits=[]
    for r,b,c,ceiling in [(15,95,29,2393),(24,63,24,2740),(24,63,22,2849),(24,63,20,2975),(18,63,23,3168),(24,47,17,3405)]:
        q,t=model(r,b,c);A=r*b+76
        x=dict(shape=f'{r}/{b}/{c}',A=A,Q=q,T_nonloader=t,supplied_ceiling=ceiling,at_46_86=bound(q,t,46.86),at_46_95=bound(q,t,46.95))
        if A in fam:
            v=sum(y['ccx'] for y in fam[A])
            x.update(pass_ccx=v,excess_over_supplied=v-ceiling,walk=t+2*v,resource_factor=q*(t+2*v),
              lambda_for_200M=2e8/(q*(t+2*v)),score_if_46_86=round(46.86*q*(t+2*v),3),
              score_if_46_95=round(46.95*q*(t+2*v),3),excess_at_46_95=v-bound(q,t,46.95))
        limits.append(x)
    files=[src,other,Path(km.__file__),OFFICIAL/'circuits.py',OFFICIAL/'costs_prepare.py']
    summary=dict(license='Apache-2.0',chemistry_certified=False,upload=False,seed=108,shots_per_address_per_direction=64,
          peak_single_benchmark_rss_bytes=max([r['peak_rss_bytes'] for r in rows]+[v['replay']['peak_rss_bytes'] for v in integrated.values()]),
          grid_peak=max(r['peak_rss_bytes'] for r in grid),
          structured_peak=max(r['peak_rss_bytes'] for r in struct),
          window_peak=max(r['peak_rss_bytes'] for r in window),
          family_peak=max(r['peak_rss_bytes'] for r in fam[1501]+fam[1588]),
          total_mutations=sum(r['mutations_rejected'] for r in rows),
          total_loader_shots_both_directions=sum(2*r['shots_each'] for r in rows),
          loader_cases=len(rows),unique_kmb=len({r['sha256'] for r in rows}),max_q=max(r['q'] for r in rows),
          errors=0,strict_xor=True,uses_carriers=False,limits=limits,families=integrated,
          sources={str(x):sha(x.read_bytes()) for x in files},
          build=json.loads(Path('build.json').read_text()),cases=rows)
    Path('results.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='cases'},indent=2))
if __name__=='__main__':main()


