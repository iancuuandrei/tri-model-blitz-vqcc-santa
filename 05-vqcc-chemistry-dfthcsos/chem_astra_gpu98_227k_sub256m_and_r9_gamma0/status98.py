# SPDX-License-Identifier: Apache-2.0
import json,time,sys,datetime
from pathlib import Path
from working_set import limit_rss
limit_rss(1038)
def data(p):
    return json.loads(p.read_text(encoding='utf-8'))
def status():
    print(datetime.datetime.now().isoformat(timespec='seconds'))
    for t in ['depth','probe_k227','probe_k227reset','SHL1280_early','depth9','R9SHL320','SHL1280_other']:
        p=Path('runs')/t
        if not (p/'events.jsonl').exists():continue
        row=json.loads((p/'events.jsonl').read_text().splitlines()[-1])
        print(t,'done' if (p/'report.json').exists() else row['tag'],*(f'{k}={row[k]}' for k in ['steps','wave','locked','fit','fit_mHa','peak_sample_MiB','elapsed_s'] if k in row))
        print(' '.join(d.parent.name+'='+str(round(data(d)['e_c_mHa'],8)) for d in sorted(p.glob('k*/cpu.json'),key=lambda x:data(x)['steps'])) if t.startswith('depth') else (round(data(p/'cpu.json')['rows'][-1]['e2_mHa'],8) if (p/'cpu.json').exists() else ''))
    for f in [*sorted(Path('.').glob('arm_*.log')),*sorted(Path('.').glob('*_fit.log')),*sorted(Path('.').glob('*_steady.log')),*sorted(Path('.').glob('*_deep.log'))]:
        label=f.stem
        arm=label.split('_')[1]
        if len(sys.argv)>1 and not any(arm.startswith(s) for s in sys.argv[1:]):continue
        try:
            rows=f.read_text(errors='replace').splitlines()
            line=rows[-1]
            kind=label.split('_')[-1] if not label.startswith('arm_') else ''
            p=Path('arms')/arm/'result.cpu.json' if not kind else Path('extensions')/(arm+kind)/'best.json'
            if p.exists():
                v=data(p);m=v['official']
                print(label,'pass' if v['passes'] else 'miss',*(round(m[k]*1e3,5) for k in ('error_1','error_2')),round(m['lambda_eff'],6))
            else:print(label,line[:100])
        except Exception as e:print(e)
    for p in Path('arms').glob('*/proof.json'):
        v=data(p);print('proof',p.parent.name,v['ccx'],v['projected_score'])
if __name__=='__main__':status()
