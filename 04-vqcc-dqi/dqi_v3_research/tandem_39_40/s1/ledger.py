# SPDX-License-Identifier: Apache-2.0
"""Only a source-site projection. Never opens circuit or verifier files."""
from pathlib import Path
import hashlib, json
from fractions import Fraction
def read(n):return json.loads(Path(n+'.json').read_text())
def main():
    s=Path('../../source76')
    refs={'sites.py':['for i in range(1,16):','2 if i<=2 else 4','new=(293 if i<=8 else 294) if merged else 218','assert len(service)==32 and saved==82'],
          's1_dual.py':['lift.norm_paid','chart_norm(b,u,d,e,node)','b.push_condition(active[0])'],
          'return_pass.py':['for j in range(3):','b.push_condition(active[0])'],
          'stack/code/confluent_ext.py':['if 2 < a < 16:', 'chart=a if a in ALIGNED else None','targets,nxt,nrec,chart=a)'],
          'r2_early.py':['A.phase_affine_quotient(b,carry,[(C,hy.old_target_mask),(R,hr.old_target_mask)],A.source_mask(oldg))']}
    for f,items in refs.items():
        text=(s/f).read_text(encoding='utf-8')
        for item in items:assert item in text,(f,item)
    tests=read('tests')
    seams=read('seams')
    last=read('last_node')
    cut=read('cut')
    for r in (tests,seams,last):
        for file,digest in r['source_sha256'].items():
            if file.startswith('dqi_source/'):continue
            assert hashlib.sha256((s/file).read_bytes()).hexdigest()==digest,file
        for row in r['tests']:
            assert row['phase_errors']==0
    assert cut['rank_mod_deg2']==42 and cut['min_extra_at_inner_cut']==35
    assert all(t['phase_errors']>0 for t in tests['negative'])
    assert len(set((row['node'],row['dirty']) for row in seams['tests']+last['tests']))==10
    costs={dirty:{t['T'] for t in tests['tests'] if t['dirty']==dirty} for dirty in (False,True)}
    assert costs=={False:{158},True:{335}}
    rows=[]
    for i in range(1,17):
        merged=i>=7
        old=(45+15+19+3*(15+25)+15+4 if not merged else
             42+(63 if i<=8 else 64)+70+99+15+4)
        assert old==(218 if i<7 else 293 if i<9 else 294)
        entry=864+int(i>=9)
        rows.append(dict(node=i,label=seams['order'][i],entry=entry,
            mask='invNorm' if i==16 else 'invSource',targets=2 if i in (1,2,16) else 4,
            reference=old,standalone_exit=84*merged,
            wide=158+84*merged,wide_peak=entry+45,
            borrowed=335+84*merged,borrowed_peak=entry+24))
    for row in seams['tests']+last['tests']:
        c=rows[row['node']-1]
        k='borrowed' if row['dirty'] else 'wide'
        assert row['peak_payment']==c[k+'_peak'] and row['public_label']==c['label']
        assert row['T_return']==c[k]+99*c['targets']+(0 if row['node']==16 else 189+(c['entry']==865))
    totals={v:sum(r[v] for r in rows) for v in ['reference','standalone_exit','wide','borrowed']}
    assert totals==dict(reference=4246,standalone_exit=840,wide=3368,borrowed=6200)
    # The 19 guarded gates of #76 execute unless all six child masks are zero.
    old=Fraction(totals['reference'])-16*Fraction(19,64)
    projected={v:dict(static_saving=totals['reference']-totals[v],expected_saving_if_fair_HMR=float(old-totals[v]),
                      Q=max(r[v+'_peak'] for r in rows)) for v in ['wide','borrowed']}
    limits={}
    for key in ('min_extra_outer_repeats','min_repeats_fixed_cleanup'):
        replay=sum(cut[key][str(row['entry'])] for row in rows)
        limits[key]=dict(minimum_total_repeats=replay,maximum_static_saving_all_sites=projected['wide']['static_saving']-replay,
                         maximum_static_saving_best_subset=sum(max(0,row['reference']-row['wide']-cut[key][str(row['entry'])]) for row in rows))
    assert limits['min_extra_outer_repeats']['maximum_static_saving_best_subset']==206
    assert limits['min_repeats_fixed_cleanup']['maximum_static_saving_all_sites']==-434
    print('PROJECTED ceilings in fixed model',limits)
    out=dict(VERIFIED_isolated=dict(phase_shots=sum(t['shots'] for t in tests['tests']),
             paired_shots=sum(t['shots'] for t in seams['tests']+last['tests']),
             failed_negative_control_lanes=[t['phase_errors'] for t in tests['negative']],
             no_recompute_min_extra=cut['min_extra_at_inner_cut']),
             PROJECTED=dict(replay_limits=limits,static_sites=rows,totals=totals,variants=projected,accepted_saving=0))
    Path('ledger.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['VERIFIED_isolated'])
    print('PROJECTED',totals,projected)
if __name__=='__main__':main()

