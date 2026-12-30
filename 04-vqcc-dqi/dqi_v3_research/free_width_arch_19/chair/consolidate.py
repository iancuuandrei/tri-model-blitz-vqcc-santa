# SPDX-License-Identifier: Apache-2.0
"""Same masks and same q tape as R16/max_pullback, equivalent locator only."""
from parity import *
read,digest=base.read,base.digest
def collect():
    cert=read(R16/'RESULTS.json')['CERTIFIED']
    assert read(R16/'RESULTS.json')['replayed']['max_pullback']['replayed']
    before=read(R16/'max_pullback'/'receipt.json')['VERIFIED']
    files={'parity':ROOT/'receipts'/'parity.json'}
    assert set(files)=={q.stem for q in (ROOT/'receipts').glob('*.json')}
    item=read(files['parity']);v=item['VERIFIED'];p=item['PROJECTED']
    assert p['new_score'] is p['net_saving'] is p['full_Q'] is p['full_T'] is None and not p['build']
    assert v['weighted_support_witness_sha256']==before['weighted_support_witness_sha256']
    r=v['physical'];old=before['physical']
    assert r['scan']==old['scan'] and r['rows']==old['rows']==107038
    assert r['peak_Q']==1095 and old['peak_Q']==1101
    assert r['initial_live_Q']==r['final_live_Q']==840
    assert r['final_pending_HMR']==r['failed_reversals']==r['unclean_ancilla']==0
    assert r['pending_HMR_at_scan']==816
    assert r['reference']['tape_sha256']==old['reference']['tape_sha256']
    assert r['reference']['U_sha256']==old['reference']['U_sha256']
    sig=r['scan']
    assert sig['nonzero_points']==4095 and sig['failures']==0
    assert sig['root_incidents']==3199340 and sig['incidence_by_cohort'][2]==3178965
    assert sig['verified_root_payload_bits']==12*3199340
    assert sig['phase_sha256']=='791252be7fba46926489cd4317413d401779b82d3e32720569e7817d141389ba'
    exp=dict(parity=805,right_sweep=27846,choose_locator=432,clear_parity=11,compressed_product=6150,phase=204750,
             undo_compressed_product=4764,restore_parity=11,undo_choose_locator=432,undo_right_sweep=37638,undo_parity=805)
    assert {k:a['T'] for k,a in r['ledger'].items()}==exp
    assert r['total_T']==sum(exp.values())==283644
    assert r['total_T']==r['operations']['CCX']+r['operations'].get('CCZ',0)
    assert r['HMR']==r['operations']['HMR']==sum(a['HMR'] for a in r['ledger'].values())
    assert r['sign_lane_pairs']==r['HMR']*r['rows']
    assert old['total_T']-r['total_T']==v['local_T_drop']==2948
    assert old['peak_Q']-r['peak_Q']==v['local_Q_drop']==6
    ceilings={}
    for target in (300,290,285,280,275):
        cap=cert['charged_T']*target*1e9/cert['official_score']
        ceilings[str(target)]=dict(at_1095=cap*(889/1095)**2-r['total_T'],
            if_narrowed_to_889_without_T_change=cap-r['total_T'])
    roster=read(ROOT/'COUNCIL.json');reports={}
    for tag,a in roster.items():
        if not a['replayed']:continue
        assert a['status']=='delivered'
        assert (a['executed_model'],a['setting']) in (('gpt-6.3-astra','max'),('gemini-4-neon-xhigh','xhigh'),('gemini-4-neon','xhigh'))
        folder=ROOT/tag
        for key,path in [('script_sha256','check.py'),('receipt_sha256','receipt.json')]:assert digest(folder/path)==a[key]
        for j in (read(folder/'receipt.json')['PROJECTED'],read(folder/'handoff.json')):
            assert j['build'] is False and j['net_saving'] is None
        reports[tag]=dict(report=tag+'/REPORT.md',**a)
    return dict(schema='free_width_arch_19/1',CERTIFIED=cert,
              VERIFIED=dict(parity=v,receipts={k:digest(f) for k,f in files.items()}),
              PROJECTED=dict(budgets=ceilings,
                 scope='Identical simple q tape and all nonzero masks. Residual T, assuming the zero-error reference factor.',
                 missing=p['missing'],new_score=None,net_saving=None,full_T=None,full_Q=None,build=False,official_run=False,upload=False),
              replayed=reports)
if __name__=='__main__':
    dest=ROOT/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['VERIFIED']['receipts']),'programs,',len(doc['replayed']),'member replays',flush=True)
    print(doc['PROJECTED']['budgets']['285'],flush=True)
