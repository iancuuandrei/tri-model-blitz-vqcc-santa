# SPDX-License-Identifier: Apache-2.0
"""Summarize measured trials using one common input draw and separate qualification draws."""
from pathlib import Path
import math, json, csv, hashlib, re
from summary import sha,dump,js,P,e,src,ch,r
def fmt(x):return f'{x:,}'.replace(',',' ')
def build():
    meta=js(src/'stack/local/merged.resources.json')
    base=js(e/'parent.resources.json')
    parent=js(e/'parent.json')
    check=js(e/'prescreen.json')
    assert parent['sha256']==base['sha256'] and check['circuit_sha256']==meta['sha256']
    trials=[]
    for p in (src/'stack/local/merged.resources.json', *sorted(ch.glob('*.resources.json'))):
        info=js(p);name=p.name.split('.')[0]
        if name=='merged':name='paired'
        row=js(e/(name+'.json'))
        assert row['circuit_sha256']==info['sha256'] and info['Q']==row['num_qubits']
        assert row['inputs_sha256']==js(e/'paired.json')['inputs_sha256'] and row['shots']==2048
        assert row['mean_toffoli']==sum(row['charged_shot_gates'].values())/2048
        assert row['value_errors']==row['phase_errors']==0
        trials.append(dict(policy=info.get('checkpoint','integrated'),Q=info['Q'],static_T=info['static_T'],
                           T_mean=row['mean_toffoli'],score_projection=row['mean_toffoli']*r*info['Q']**2,
                           shots=2048,value_errors=0,phase_errors=0,sha256=info['sha256'],file=p.with_suffix('').with_suffix('.kmb').relative_to(P).as_posix()))
    assert len(trials)==13
    trials.sort(key=lambda t:(t['Q'],t['T_mean']))
    best=min(trials,key=lambda t:t['score_projection'])
    for row in trials:
        row['pareto_Q_T']=int(not any(t['Q']<=row['Q'] and t['T_mean']<=row['T_mean'] and (t['Q']<row['Q'] or t['T_mean']<row['T_mean']) for t in trials))
    assert best['Q']==889 and best['sha256']==check['circuit_sha256']
    dump(e/'paired_widths.csv',trials[0].keys(),trials)
    chart=[dict(q=t['Q'],t=t['T_mean'],b=t['score_projection']/1e9,name=t['policy'],front=t['pareto_Q_T']) for t in trials]
    (e/'plot_data.json').write_text(json.dumps(chart,indent=2)+'\n')
    draws=[]
    for i,salt in enumerate(['','fusion-proof-A','fusion-proof-B']):
        file=e/f'official-{i}.json'
        if not file.exists():continue
        row=js(file)
        assert row['circuit_sha256']==check['circuit_sha256'] and row['verified_shots']==102400
        assert row['num_qubits']==meta['Q'] and row['max_toffoli_count']==meta['static_T']
        assert abs(row['score']-row['toffoli_count']*row['num_qubits']**2*row['repetition_factor'])<0.001
        log=(e/f'official-{i}.log').read_text(encoding='utf-8')
        ram=re.search(r'memory.peak=(\d+)',log)
        draws.append(dict(salt=salt or 'default',Q=row['num_qubits'],shots=row['verified_shots'],
                          value_errors=row['value_errors'],phase_errors=row['phase_errors'],T_mean=row['toffoli_count'],
                          R=row['repetition_factor'],score=row['score'],cgroup_peak_bytes=int(ram[1]) if ram else '',
                          receipt_sha256=sha(file)))
    if draws:dump(e/'official_draws.csv',draws[0].keys(),draws)
    print('paired scores',[(t['Q'],round(t['score_projection']/1e9,6)) for t in trials])
    print('official draws',draws)
    static=list(csv.DictReader((e/'stages.csv').open()))
    print('stage deltas',sum(float(row['delta_mean']) for row in static),sum(int(row['delta_static']) for row in static))
if __name__=='__main__':build()
