# SPDX-License-Identifier: Apache-2.0
"""Aggregate CPU receipts. Numeric trial results do not imply a compiled loader."""
from audit98 import read
from receipt92 import *
from hybrids98 import designs
def measure(v):
    m=v['official']
    return dict(passes=v['passes'],e1_mHa=1000*m['error_1'],e2_mHa=1000*m['error_2'],lambda_eff=m['lambda_eff'],Lambda=m['Lambda'],gap=m['E_gap'],path=v['path'],sha256=v['sha256'])
def vector(folder):
    c=read('runs/'+folder+'/cpu.json')
    return dict(label=folder,steps=c['steps'],delta=c.get('delta',0),e_c_mHa=c['official']['error_2']*1000,
        reported_norm_mHa=c['e_c_mHa'],lambda_eff=c['official']['lambda_eff'],E_gap=c['official']['E_gap'],
        state=c['state_sha256'],corrected=c['corrected_sha256'],source=c['source'])
def lock(folder):
    c=read('runs/'+folder+'/cpu.json')
    return [dict(wave=v['wave'],locked=v['locked'],steps=v['steps'],fit_mHa=v['fit_mHa'],e2_mHa=v['e2_mHa'],headroom_mHa2=v['headroom'],state=v['sha256']) for v in c['rows']]
def scores():
    out=[]
    for p in sorted((HERE/'arms').glob('*/result.cpu.json')):
        arm=p.parent
        cfg=read(arm/'config.json')
        v=read(p)
        plan=cfg['batches']
        item=dict(arm=arm.name,base=cfg['source_run'],design=cfg['design'],options=cfg['options'],followers=plan,
            nominal_ccx=cfg['projected_ccx'],**measure(v))
        if (arm/'lambda/summary.json').exists():
            v=read(arm/'lambda/summary.json')['best']
            item.update(measure(v))
        if (arm/'proof.json').exists():
            proof=read(arm/'proof.json')
            assert v['passes']
            count=proof['ccx']
            item.update(ccx=count,projected_score=(6439+2*count)*405*v['official']['lambda_eff'],
                        base_proof_sha256=digest(arm/'proof.json'),checked=proof['checked'],killed=proof['killed'])
        out.append(item)
    return out
def summaries():
    out=[]
    for p in sorted((HERE/'extensions').glob('*/best.json')):
        cfg=read(p.parent/'config.json')
        out.append(dict(extension=p.parent.name,base=cfg['source_run'],design=cfg['design'],options=cfg['options'],
            nominal_ccx=cfg['projected_ccx'],**measure(read(p))))
    return out
def results():
    d=read('independent_best.json')
    proof=read('proof_best.json')
    audit=read('audit98.json')
    b=read('baseline98.json')
    prev=b['reference96']
    c=[vector('start137')]+[vector('depth/k'+str(k)) for k in (152,167,182,197,212,227)]
    c9=[vector('start9')]+[vector('depth9/k'+str(k)) for k in (77,92,107,122,137)]
    end=read('runs/endgame/report.json')
    grid=read('runs/endgame/base.cpu.json')
    warm=read('runs/endgame/warm_start.json')
    sel=read('probe_selection.json')
    full=lock('SHL1280_early')
    g=grid['official']['error_2']*1000
    base_error=1000*read('runs/anchor96/base.cpu.json')['official']['error_2']
    gate=c9[-1]['e_c_mHa']<=13.0
    arms=scores()
    ranks=sorted([a for a in arms if 'projected_score' in a],key=lambda a:a['projected_score'])
    assert ranks and d['projected_score']==ranks[0]['projected_score'] and d['sha256']==ranks[0]['sha256']
    win=next(a for a in arms if a['arm']==d['arm'])
    m=d['official']['lambda_eff']
    score=d['projected_score']
    return dict(experiment='Astra GPU 98',problem='dfthcsos',molecule='FeMoCo76o113e',license='Apache-2.0',
        chemistry='VERIFIED',symbolic_status='VERIFIED',score_status='PROJECTED',official_certification_performed=False,
        provenance=dict(raw=PINS,source96=c[0]['source'],source90=c9[0]['source'],anchor96=b['anchor_pins'],receipt96=b['receipt']),
        track1=dict(shape=[11,127,37],gamma=0,beta=1e-5,added=90000,continuous=c,headroom_gain_mHa2=c[0]['e_c_mHa']**2-c[-1]['e_c_mHa']**2,
          checkpoint217=vector('depth/k217'),reset227=vector('depth/k227reset'),probe=sel,
          lock_name='SHL1280',waves=[984,160],lock=full,baseline_lock=b['lock_curve'],postfit=measure(grid),
          postfit_selected=end['winner'],anchor=warm,headroom_mHa2=400-g*g,baseline_postfit_mHa=base_error,
          postfit_gain_mHa2=base_error**2-g**2),
        track2=dict(shape=[9,127,48],gamma=0,beta=1e-5,added=75000,continuous=c9,gate_mHa=13.0,opened=gate,
          verdict='OPEN' if gate else 'CLOSED',probe_e2_pass=(lock('R9SHL320')[-1]['e2_mHa']<=20 if gate else None),probe=lock('R9SHL320') if gate else [],
          label_note='62k is the requested label. The source reports 7600 positive warm-up and 55500 signed steps. The last 10000 already used zero gamma.'),
        baseline=dict(score=prev['projected_score'],ccx=prev['symbolic']['ccx'],sha256=prev['sha256']),
        winner=win,official_metrics=d['official'],table_sha256=d['sha256'],word_sha256=proof['word_sha256'],proof_sha256=d['proof_sha256'],
        independent=dict(reparsed=d['reference_reparsed'],identical=d['metrics_equal_exactly'],exported=d['verified_on_export']),
        symbolic=d['symbolic'],ccx_by_loader=[r['ccx'] for r in proof['rows']],nonloader=6439,Q=405,
        projected_score=score,improvement=prev['projected_score']-score,improvement_ccx=prev['symbolic']['ccx']-proof['ccx'],
        thresholds=[dict(score=u,met=score<u,max_ccx=int(np.ceil((u/(m*405)-6439)/2))-1) for u in (262081105.1967285,260e6,259e6,258e6,256e6,255e6,254e6)],
        resources=audit,arms=arms,extensions=summaries(),ranking=ranks)
if __name__=='__main__':
    checkenv()
    if '--trials' in sys.argv:
        for a in scores()+summaries():
            print(a.get('arm',a.get('extension')),a['base'],a['design'],round(a['e1_mHa'],6),round(a['e2_mHa'],6),a['passes'],a.get('ccx','-'))
    else:
        z=results()
        if '--verify' in sys.argv:assert read('RESULTS.json')==z
        else:savejson(HERE/'RESULTS.json',z)
        print(z['winner'])


