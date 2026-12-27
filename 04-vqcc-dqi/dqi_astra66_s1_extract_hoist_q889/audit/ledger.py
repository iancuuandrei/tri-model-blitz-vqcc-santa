# SPDX-License-Identifier: Apache-2.0
"""Reconcile both S1 traces and calculate the explicitly conditional non-emission projection."""
from pathlib import Path
import csv,gzip,hashlib,json,sys
from collections import Counter
W=Path(__file__).resolve().parent
def read(n):return json.loads((W/n).read_text())
def sha(path):
    with (W/path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def reconcile(tag):
    a=read('s1_'+tag+'.json')
    with (W/f'windows_{tag}.csv').open(newline='') as f:
        calls={int(r['call']):r for r in csv.DictReader(f)}
    total=Counter();hist=Counter()
    for i,w in calls.items():
        end=int(w['firstT'])+int(w['T'])
        assert max(int(w['entry']),int(w['exit']))<=int(w['peak'])<=889
        if w['parent']!='0':
            parent=calls[int(w['parent'])]
            assert int(parent['firstT'])<=int(w['firstT']) and end<=int(parent['firstT'])+int(parent['T'])
        else:total[w['dir']]+=int(w['T'])
    assert list(map(total.get,['f','r']))==a['raw']
    counts=Counter();by_node=Counter()
    with gzip.open(W/f'gates_{tag}.csv.gz','rt') as f:
        for i,r in enumerate(csv.DictReader(f),1):
            w=calls[int(r['call'])]
            assert w['node']==r['node'] and w['dir']==r['dir']
            assert int(r['T'])==i and int(w['firstT'])<=i<int(w['firstT'])+int(w['T'])
            free=int(r['free_q840_hex'],16)
            assert free.bit_length()<=49 and free.bit_count()==int(r['free'])==889-int(r['live'])
            ids=[int(r[x]) for x in ('x','y','z')]
            assert len(set(ids))==3 and all(0<=j<889 and not (((free<<840)>>j)&1) for j in ids)
            counts[r['dir']]+=1;hist[r['free']]+=1;by_node[r['dir'],r['node']]+=1
    assert total==counts and min(map(int,hist))==0
    for (direction,node),gates in by_node.items():assert a['nodes'][direction][node]['sum']==gates
    return dict(raw=a['raw'],peak_Q=a['peak'],gates=sum(counts.values()),calls=len(calls),
        free_qubits_histogram={str(n):hist[str(n)] for n in sorted(map(int,hist))},buckets=a['totals'])
def main():
    old=reconcile('parent');new=reconcile('final')
    assert old['raw']==[55498,60111] and new['raw']==[55213,59987]
    assert old['peak_Q']==new['peak_Q']==889
    assert old['gates']-new['gates']==409==2*42+9*27+8*8+2*9
    checks=read('dual_checks.json');hoist=read('hoist_checks.json')
    assert len(checks['cases'])==19 and all(r['phase_errors']>0 for r in checks['controls'])
    for row in checks['cases']+hoist['cases']+[read('six_check.json')]:
        assert row['n']>=50000 and not (row['phase_errors'] or row['value_errors'] or row['scratch_errors'])
    for row in checks['cases']:assert row['Q']<=889
    parent,final=[read(f'roundtrip_{t}_50160.json') for t in ('parent','final')]
    for key in ('n','seed','mask_seed','regular','singular','failure_lanes','phase_lanes','prefix_sha256','restored_sha256'):
        assert parent[key]==final[key],key
    assert final['regular']==dict(count=50120,value=0,scratch=0,phase=0)
    assert final['singular']==dict(count=40,value=20,scratch=0,phase=9) and final['phase_errors_correct_values']==0
    assert all(v['rank']==v['T'] for k in ('jb186','endpoints') for v in read('structural.json')[k])
    block=read('block_screen.json')
    assert block['pair6_T']==5964 and all(s['readout_rank']==72 for s in block['algebra'])
    rate=889**2*1.1912604648115832/1e9
    historical=325943.067581
    def conditional(extra):
        t=historical-405-extra
        return dict(static_T=325787-extra,credited_cache_T=extra,assumed_mean_T=t,projected_score_B=t*rate,
              further_mean_T_to_tie_304_332B=t-304.332/rate)
    receipts=['dual_checks.json','hoist_checks.json','block_screen.json','structural.json','six_check.json','placement.json']
    for tag in ('parent','final'):
        receipts.extend([f'roundtrip_{tag}_50160.json',f's1_{tag}.json',f'windows_{tag}.csv',f'gates_{tag}.csv.gz'])
    stages=dict(extract=55213,terminal=6389,synthesis=27720,converter=42194,chien=44031,
             converter_return=47038,synthesis_return=36102,terminal_return=7453,extract_return=59987)
    assert sum(stages.values())==326127
    delta=sum(parent[k]-final[k] for k in ('prefix_charged_T','return_charged_T'))
    result=dict(task='DQI #66, S1 only',status='verified isolated source changes, no full candidate binary or verifier score',
      parent_source_sha256='78150f52e86e1bb5cb3a18d8fab667d700d7fc1b48694cce0aff39761c69f387',
      baseline_report=dict(Q=889,static_T=326192,raw_T=326536,mean_T=historical,score_B=306.868280121,official_pass_draws=3,
                           native_errors=1,native_shots=512000,provenance='archived #55-Clean RESULTS.md, no rerun'),
      traces=dict(parent=old,candidate=new,scope='S1 source, including forward gauge. Return gauge belongs to terminal.',
           free_wire_indexing='Relative to 840, isolated LIFO allocator. Scratch inside live registers is excluded.'),
      savings=dict(forward_raw=285,return_raw=124,total_raw=409,hoist=84,forward_chart=243,return_chart=82,
           matched_isolated_charged_T=delta,guard_note='Actual matched S1 simulation. Different gate schedules consume different mask sequences.'),
      roundtrip=dict(parent=parent,candidate=final,seam='Terminal E copied from recorded prefix value. Independent phase debts injected for zero witnesses. No S2 or S3.'),
      isolated=dict(hoist=hoist,chart_calls=len(checks['cases']),shots_per_chart_call=checks['cases'][0]['n'],
               negative_control_phase_errors=[s['phase_errors'] for s in checks['controls']],errors=0,
               interpreter='Independent bit-sliced CPU source interpreter. Every charged gate, HMR phase, scratch release and AND cleanup checked.'),
      symbolic_full=dict(raw_stage_T=stages,raw_T=sum(stages.values()),Q=889,candidate_classical_bits=None,
          condition='Other #55 stages unchanged. Assume same 340 non-S1 lowerings, guard means and zero-error repetition factor. Old hoist cache sites overlap edited source.',
          no_new_cache_credit=conditional(0),if_four_credits_reappear=conditional(4),official_candidate_score_B=None),
      emission=dict(threshold=800,emitted=False,official_run=False,native_run=False,submitted=False),
      package=dict(sha256={p:sha(p) for p in ['s1_patch.diff','s1_generator.zip']},digest_manifest_entries=539),
      receipt_sha256={p:sha(p) for p in receipts})
    (W/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print('Raw S1 saving',result['savings'],'projection',conditional(0),flush=True)
if __name__=='__main__':main()
