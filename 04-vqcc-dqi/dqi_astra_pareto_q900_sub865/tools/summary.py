# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import math,json,csv,hashlib
P=Path(__file__).resolve().parents[1]
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(path,fields,rows):
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=fields)
        out.writeheader();out.writerows(rows)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
e=P/'evidence';src=P/'src';ch=src/'checkpoints'
r=math.log(2)/-math.log(.5+2*math.sqrt(-math.expm1(-128*math.log(2)/102400)))
def stages():
    pivot=js(e/'parent.resources.json')
    ref=js(e/'parent.json')
    assert ref['sha256']==pivot['sha256']
    rb=js(e/'baseline_wide.json')
    import re
    z={int(i):float(g) for i,g in re.findall(r'\[(\d+)\] ([\d.]+)',(e/'baseline_wide.log').read_text())}
    st={s['stage']:round(z.get(i,0)*rb['shots']) for i,s in enumerate(pivot['stages'],1)}
    assert abs(sum(st.values())/rb['shots']-rb['mean_toffoli'])<1e-6
    f=src/js(src/'stack/lowering.json')['selected']
    meta=js(f.with_suffix('.resources.json'))
    meter=js(e/'paired.json') if (e/'paired.json').exists() else None
    if meter:
        assert meter['circuit_sha256']==meta['sha256'] and meter['shots']==rb['shots']
        assert meter['inputs_sha256']==sha(P/'tmp/control.bin')
    rows=[]
    for a,b in zip(pivot['stages'],meta['stages'],strict=True):
        k=a['stage'];assert k==b['stage']
        old=st[k]/rb['shots']
        new=meter['charged_shot_gates'][k]/meter['shots'] if meter else None
        rows.append(dict(stage=k,old_static=a['static_T'],new_static=b['static_T'],delta_static=b['static_T']-a['static_T'],
                     paired_shots=rb['shots'] if meter else '',old_mean=old,new_mean=new,delta_mean=new-old if meter else ''))
    dump(e/'stages.csv',rows[0].keys(),rows)
def table():
    fields='variant Q static_T simulation shots value_errors phase_errors T_mean score_at_R_102400_zero SHA256'.split()
    parent=js(e/'parent.json')
    rows=[dict(variant='Neon control',Q=889,static_T=330565,simulation='archived engine, three draws',
               shots=parent['shots'],value_errors=0,phase_errors=0,T_mean=parent['mean_T'],
               score_at_R_102400_zero=parent['mean_cost'],SHA256=parent['sha256'])]
    if (src/'stack/lowering.json').exists():
        m=src/js(src/'stack/lowering.json')['selected']
        for k in [m,*sorted(ch.glob('*.resources.json'))]:
            p=k if k.suffix=='.json' else k.with_suffix('.resources.json')
            rec=js(p);tag='prescreen' if k==m else k.name.split('.')[0]
            rr=dict(variant=rec.get('checkpoint','integrated'),Q=rec['Q'],static_T=rec['static_T'],SHA256=rec['sha256'],simulation='unmeasured')
            if (e/(tag+'.json')).exists():
                s=js(e/(tag+'.json'))
                assert s['circuit_sha256']==rec['sha256']
                rr.update(simulation='native screen',shots=s['shots'],value_errors=s['value_errors'],phase_errors=s['phase_errors'],
                          T_mean=s['mean_toffoli'],score_at_R_102400_zero=s['zero_error_score_projection'] if s['phase_errors']+s['value_errors']==0 else '')
            rows.append(rr)
        if (e/'official.json').exists():
            o=js(e/'official.json')
            for n,t in enumerate(o['salts']):
                g=js(e/t['file'])
                rows.append(dict(variant='official '+(t['salt'] or 'default'),Q=g['num_qubits'],static_T=g['max_toffoli_count'],
                       simulation='official',shots=g['verified_shots'],value_errors=g['value_errors'],phase_errors=g['phase_errors'],
                       T_mean=g['toffoli_count'],score_at_R_102400_zero=g['score'] if g['value_errors']+g['phase_errors']==0 else '',SHA256=g['circuit_sha256']))
    dump(e/'pareto.csv',fields,sorted(rows,key=lambda a:a['Q']))
def kernels():
    rows=[]
    for f in ('tests','hold'):
        if not (ch/(f+'.json')).exists():continue
        for tag,item in js(ch/(f+'.json')).items():
            cond=(4/64 if tag in ('original','c6','c6f','n18','n24') else 27/4096 if tag in ('n11','n12') else 0)
            n=1 if f=='hold' else 33
            q=item['decoder_Q']
            rows.append(dict(variant=('keep'+tag if f=='hold' else tag),width_if_integrated=q,
                independent_kernel_test_shots=item['shots'],value_errors=item['value_errors'],phase_errors=item['phase_errors'],
                scratch_errors=item['scratch_errors'],sites=n,static_per_recovery=item['static'],
                expected_per_recovery=item['static']-cond,total_static_saving=n*(340-item['static']),
                expected_saving=n*(340-4/64-item['static']+cond),
                break_even_against_parent=329778.18921875*(1-889**2/q**2)))
    dump(e/'kernels.csv',rows[0].keys(),sorted(rows,key=lambda a:a['width_if_integrated']))
if __name__=='__main__':
    kernels()
    if (src/'stack/lowering.json').exists():stages()
    table()
