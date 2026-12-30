"""Recheck the receipts, arithmetic and strict score ceilings without a solver."""
from pathlib import Path
import math,hashlib,json
import numpy as np
root=Path(__file__).resolve().parent
arch=root.parent
control=arch/'chair/fusion36'
N=3133452
def data(path):return json.loads(Path(path).read_bytes())
def get(k):return data(root/(k+'.json'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def analyze():
    ledger=data(control/'output/stages.json')
    sha=digest(control/'output/invsqrt.kmb')
    assert ledger['kmb_sha256']==sha=='117e7a3cf778656e5daae008d2d74ba8dad7240b1767e4f47cc52e5254efbbf2'
    scores=[]
    for suffix in ('default','A','B'):
        z=data(control/('official_'+suffix+'.json'))
        assert z['circuit_sha256']==sha and z['status']=='PASS' and z['num_qubits']==36
        scores.append(z['score'])
    baseline=ledger['expected_score']
    assert math.isclose(baseline,36*(ledger['expected_toffolis']+ledger['rotation_equivalents']+ledger['direct_t']/4))
    old=get('mixed');scan=get('sweep');iso=get('witness');oldcenter=get('center')
    assert old['checked']==N and old['phase_failures']==old['data_failures']==0
    assert oldcenter['checked']==N and oldcenter['control_angles_old_curve_errors']==2742167
    assert get('window')['no_extra_any_order']['checked']==207
    assert iso['independent_both_directions']==252
    new=get('bridge12');out=new['outer'];check=new['check'];proof=get('rank12')
    h=get('replay35');f=get('fuse');stream=get('stream')
    assert out['checked']==new['inputs']==h['keep']['checked']==h['release']['checked']==f['checked']==N
    assert h['keep']['errors']==h['release']['errors']==f['wrong_output']==f['restore_errors']==0
    assert out['phase_failures']==out['data_failures']==new['fit']['actual_failed']==0
    assert f['phase_word_sha256']==out['phase_word_sha256']==new['phase_word_sha256']
    assert check['increment_errors']==check['collisions_new_all']==check['collisions_new_active']==0
    assert check['checked_increments']==check['all_P']==524288
    assert check['reached_P']==proof['active_P']==447843
    assert out['margin']==new['fit']['min_slack']>0
    assert stream['errors']==0 and stream['checked']==65536
    tab=np.load(root/'W12.npy').astype(np.int64)
    assert (tab!=np.load(root/'W.npy')).sum()==new['changed']
    assert np.max(abs(np.roll(tab,1)-tab))<=1
    dif=tab[31::32]-tab[::32]
    assert not np.any((dif>0)&((dif&1)==0))
    p=np.arange(-262144,262144,dtype=np.int64)
    u=2*p+3*tab[(p>>6)+4096]
    both=((2*p)&1044480)|(u&4095)
    assert np.count_nonzero(np.bincount(both))==np.count_nonzero(np.bincount(u&1048575))==len(p)
    assert out['price']==sum(v[3]+v[4] for v in out['ledger'])
    phase=new['fit']['charge'];assert phase==h['phase']==out['phase']
    p35,p36=[q['total'] for q in check['pricing']]
    assert p36==out['increment']
    separate=sum(z['degree']-1 for z in check['isolated_degree'])
    forward,joint=[z['forward_lower_bound'] for z in proof['bounds']]
    inv=proof['joint_inverse_min']
    post=check['isolated_degree'][1]['degree']-1
    floor_joint=joint+inv+post
    floor_split=forward+proof['low_inverse_min']+separate
    assert (floor_joint,floor_split)==(41,49)
    cap36=58000/36-out['price']-phase-p36
    assert math.isclose(cap36,out['available'])
    stages=data(arch/'neon_width/proto_stages1to9_q35_postpass.json')['stages']
    norm=sum(g['t35'] for g in stages if g['stage'] in ('NORM','ROOT','CENTRE'))
    endpoint=next(g[3]+g[4] for g in out['ledger'] if g[0]=='END')
    assert (norm,endpoint)==(184.75,151.5)
    cap35=58000/35-phase-norm-endpoint-h['front']-h['keep']['total']-p35
    cap_proj=58000/35-phase-h['front']-f['body_gates']
    carry_split=[]
    for pieces,row in zip(check['isolated_ranks'],scan['rows']):
        assert pieces['m']==row['width']
        other=pieces['E']['total']+pieces['updates']['total']+separate
        price=row['gates']['price']
        carry_split.append(dict(width=row['width'],known=price,other_min=other,
             subtotal_min=price+other,remaining=cap36-price-other))
    external=data(arch/'rethink_width/budget_summary.json')['scenarios']
    projected=next(j['score']for j in external if 'next-DIV' in j['name'] and 'opt Q0' in j['name'])
    return dict(control=dict(binary=sha,expected=baseline,receipts=scores,mean=sum(scores)/len(scores),
       score_gap=baseline-58000,product_gap=(baseline-58000)/36),
       achieved_below_target=False,new_full_kmb=False,
       original_map=dict(isolated_transfer_only_minimum=iso['independent_both_directions'],
          isolated_Q36_min=36*(old['price']+old['phase']+old['kernel']+7+iso['independent_both_directions'])),
       new_map=dict(table=digest(root/'W12.npy'),changed=new['changed'],input_count=N,all_P=check['all_P'],
          active=check['reached_P'],collisions_before=[check['collisions_original_all'],check['collisions_original_active']],
          collisions_after=[0,0],margin=out['margin'],worst=out['worst'],phase=phase,selector_reverse_min=post,
          conditional_joint_min=floor_joint,conditional_separate_min=floor_split),
       Q36=dict(outside=out['price'],increment=p36,phase=phase,available_strict=cap36,
          remaining_over_joint_bound=cap36-floor_joint,split_bounds=carry_split),
       Q35=dict(norm_assumed=norm,end_assumed=endpoint,linear_front=h['front'],increment=p35,
          head_body_keep=h['keep']['total'],head_body_regenerate=h['release']['total'],
          available_strict_keep=cap35,conditional_min_keep=58000+35*(floor_joint-cap35),
          max_norm_end_keep_if_joint_ideal=norm+endpoint+cap35-floor_joint,
          body=f['body_gates'],budget_for_fused_map_plus_norm_and_end=cap_proj,
          fused_budget_with_assumptions=cap_proj-norm-endpoint,
          tested_streaming_upper=stream['total'],streaming_upper_excludes=stream['unpriced'],
          projection_without_correction_proof=projected,
          errors_of_direct_transplant=oldcenter['control_angles_old_curve_errors']))
if __name__=='__main__':
    results=analyze()
    print(json.dumps(results,indent=2))
    (root/'results.json').write_text(json.dumps(results,indent=2)+'\n')

