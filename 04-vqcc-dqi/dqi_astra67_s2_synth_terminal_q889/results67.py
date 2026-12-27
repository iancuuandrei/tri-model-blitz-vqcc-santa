# SPDX-License-Identifier: Apache-2.0
"""Verify the comparison and write experiment receipts without an official score run."""
import json,hashlib
from pathlib import Path
from fractions import Fraction as R
W=Path(__file__).resolve().parent
def read(f):return json.loads((W/f).read_text())
def sha(f):return hashlib.sha256((W/f).read_bytes()).hexdigest()
def calc(path):
    key=read(path+'/simulation.json')
    full=read(path+'/full-stream.json')
    post=read(path+'/post.json')
    assert all(not e for e in full['errors'].values()),full['errors']
    assert key['shots']==51200 and full['shots']==1024 and full['q_peak']==889
    assert max(x['peak'] for x in key['stages'])==889
    assert all(x['peak']<=889 for x in full['stages'])
    assert full['raw_total']==sum(full['raw_T'].values())
    assert full['raw_mean']*full['shots']==sum(full['raw_T_sum'].values())
    assert not key['errors']['scratch']
    assert key['errors']['syndrome']==list(range(51170,51185))
    assert set(key['errors']['phase'])<=set(key['errors']['syndrome'])
    assert post['raw']==full['raw_T']['terminal_return']
    assert post['residual']==post['raw']-post['retain']['toffolis_saved']-post['merged']-post['rank']
    for s in ('terminal','terminal_return','synthesis','synthesis_return'):
        assert key['raw_T'][s]==full['raw_T'][s]
    disc=42+273+4+post['raw']-post['residual']
    stages=full['raw_by_stage']
    return dict(raw_static_T=full['raw_total'],Q=full['q_peak'],raw_mean_T=full['raw_mean'],
                raw_charged_sum=sum(full['raw_T_sum'].values()),raw_means=stages,
                streamed_shots=full['shots'],full_errors={k:len(v)for k,v in full['errors'].items()},
                raw_terminal_T=full['raw_T']['terminal']+post['raw'],
                raw_terminal_mean_T=stages['terminal']+stages['terminal_return'],
                raw_S2_T=full['raw_T']['synthesis']+full['raw_T']['synthesis_return'],
                raw_S2_mean_T=stages['synthesis']+stages['synthesis_return'],
                terminal_return_retain=post['retain']['toffolis_saved'],terminal_return_merge=post['merged'],terminal_return_rank=post['rank'],
                lower_discount=disc,expected_lowered_static_T=full['raw_total']-disc,
                fixed_trace_normalized_mean_T=full['raw_mean']-disc,
                key_shots=key['shots'],key_forward_sha256=key['forward_digest'],
                high_weight_random=50000,high_weight_edges=20,
                key_errors={k:len(v) for k,v in key['errors'].items()},
                key_failed_weights=list(range(1,16)),key_phase_on_value_correct=0,key_passed_all=51185,
                rss_peak_KiB=max(key['rss_kib'],full['rss_kib']),phase17_calls=full['phase17'],
                old_ladder_calls=full['ripple'],inverse_dispatch=full['dispatch'])
def main():
    before,after=calc('control'),calc('final67')
    s,t=read('control/full-stream.json'),read('final67/full-stream.json')
    for k in ('source_hash','masks_hash','shots','weights'):assert s[k]==t[k],k
    assert before['key_forward_sha256']==after['key_forward_sha256']
    assert before['raw_static_T']==326536 and after['raw_static_T']==326339
    assert before['expected_lowered_static_T']==326192
    assert after['expected_lowered_static_T']==326020
    def quotient(k,extra):
        zero=R(1,2**(12*k))
        return 59*(1-zero)+(27*zero*R(4095,4096) if extra else 0)
    old=7428-292+R(61,2)+quotient(2,False)+quotient(2,True)+quotient(4,True)
    new=7268-75+R(67,2)+8*R(63,64)
    saving=12+old-new
    assert 121<saving<122
    static_gain=before['expected_lowered_static_T']-after['expected_lowered_static_T']
    anchor=325943.067581
    model=anchor-float(saving)
    score=model*889**2*1.1912604648115832/1e9
    checks=read('patched/receipts/terminal67.json')
    assert checks[-1]['domain']==1<<24 and checks[-1]['phase_errors']==0
    assert checks[2]['negative'] and checks[2]['phase']==4095
    assert all(v.get('phase',0)==0 and v.get('syndrome',0)==0 and v.get('scratch',0)==0 for v in checks if not v.get('negative'))
    result=dict(benchmark='VQCC DQI #67',variant='terminal only on #55-Clean',Q=889,
        control=before,candidate=after,raw_static_saving=197,
        observed_unlowered_mean_saving_T=before['raw_mean_T']-after['raw_mean_T'],
        normalized_fixed_trace_saving_T=before['fixed_trace_normalized_mean_T']-after['fixed_trace_normalized_mean_T'],
        estimated_lowered_static_saving_T=static_gain,
        model=dict(law='independent uniform HMR, same nonterminal mean, inherited jet and cache deltas',
            control_return_T=float(old),candidate_return_T=float(new),
            terminal_control_mean_T=float(6347+old),terminal_candidate_mean_T=float(6335+new),
            expected_saving_T=float(saving),exact_saving=str(saving),
            S2_mean_T=63819.9375,S2_return_premium_mean_T=8379.9375,S2_static_premium_T=8382,
            baseline_official_mean_T=anchor,estimated_full_mean_T=model,projected_zero_error_B=score,
            additional_T_to_target=model-304.332e9/(889**2*1.1912604648115832)),
        component_results=checks,pair_trial=read('pair_trial.json'),joint_pass=read('joint67.json'),
        official_threshold_T=800,official_run=False,submission_built=False,uploaded=False,
        conflicts='Combined sibling branches were not available for a merged test.',
        caveats=['Raw streamed full gate simulation is distinct from official qualification.',
                 'Lowered arithmetic subtracts the inherited 315 jet and four cache T plus locally replayed retain/merge deltas. No binary verification.',
                 'Both key circuits fail the extra weight-1 through weight-15 fixtures. Some of these also fail HMR phase.',
                 'Isolated zero-scale tests use zero targets. An arbitrary target cannot be recovered after multiplying by zero.'],
        baseline_archive_sha256='78150f52e86e1bb5cb3a18d8fab667d700d7fc1b48694cce0aff39761c69f387',
        patch_sha256=sha('s2_terminal_patch.diff'),accounting_patch_sha256=sha('standalone_accounting.diff'))
    (W/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k]for k in ('observed_unlowered_mean_saving_T','normalized_fixed_trace_saving_T','model')},indent=2))
if __name__=='__main__':main()
