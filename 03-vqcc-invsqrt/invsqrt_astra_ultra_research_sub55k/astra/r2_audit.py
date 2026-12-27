"""Pin this round and confirm no change to the original Round 1 deliverables."""
from common import *
def main():
    parent=ROOT.parent
    files=['research/pade.py','research/one_div.py','research/taper.py','research/common.py',
           'receipts/pade_obstruction.json','receipts/single_minimax_128_F25_g18_u1.json',
           'receipts/vqk_burst1.json','work/burst1/front.py','work/burst1/bm.py','work/burst1/ledger.log','work/burst1/branches.log']
    paths={s:digest(parent/s) for s in files}
    existing=ROOT/'SHA256SUMS.txt'
    assert digest(existing)=='8af005e9458f9132d8f43ce9be8270a2daada3ee7bd052c7b0f0a8cf780310d7'
    preserved={}
    for line in existing.read_text().splitlines():
        h,s=line.split('  ',1)
        assert digest(s)==h,s
        preserved[s]=h
    receipts={}
    for name in ['prefix','branches','gain','mixed_math','decoder','replay','rank','rankcheck','pade','taper_proof','validate','pole_math','pole_native','wrap']:
        f='r2_'+name+'.json'
        r=json.loads((ROOT/f).read_text())
        for s,h in r['sources'].items():assert digest(s)==h,(name,s)
        assert r['rss_bytes']<500000000
        receipts[f]=r
    get=lambda name:receipts['r2_'+name+'.json']
    assert get('pole_native')['results']==get('pole_math')['results']
    assert get('pole_native')['kmb']==json.load(open(parent/'receipts/single_minimax_128_F25_g18_u1.json'))['measured']['sha256']
    assert get('decoder')['phase_hash']==get('replay')['phase_hash']
    assert get('decoder')['checked']==get('replay')['packed']==get('mixed_math')['results']['28']
    assert get('prefix')['cases']==get('decoder')['checked']['count']==get('pole_native')['native']['shot_count']==N
    assert get('branches')['all_outcomes'] and get('branches')['paid']==get('prefix')['measurements']
    assert get('validate')['taper']['bound']==36
    results=dict(first_step_expected=get('prefix')['expected_total'],first_step_delta_from_R1=742-get('prefix')['expected_total'],
                 mixed_rotations=get('decoder')['kernel']['rotations'],mixed_products=get('decoder')['kernel']['products'],
                 decoder_products=get('replay')['products'],decoder_margin=get('replay')['packed']['margin_units'],
                 pole_native_score=get('pole_native')['native']['price']['score'],pole_proof=get('validate')['taper']['bound'],
                 prefix_trace_lower_score=min(x['prices']['33']['with_rotations_lower'] for x in get('rankcheck')['profiles']))
    d=dict(previous_files_checked=len(preserved),outputs_preserved=True,results=results,inputs=paths,
       peak_by_program={s:v['rss_bytes'] for s,v in receipts.items()},no_temp_circuits=not any(ROOT.glob('*.km[bx]')))
    assert d['no_temp_circuits']
    print(results,flush=True)
    save('r2_audit',d,['common.py','r2_audit.py','SHA256SUMS.txt']+list(receipts))
if __name__=='__main__':main()
