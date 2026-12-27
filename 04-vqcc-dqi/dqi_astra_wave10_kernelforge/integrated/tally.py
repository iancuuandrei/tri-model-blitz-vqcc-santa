# SPDX-License-Identifier: Apache-2.0
"""Reconcile both providers and the charged-stage control projection."""
import csv,hashlib,statistics,subprocess,sys,json
from pathlib import Path
from validate import SALTS
from provision import sha
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    loc=dict(selected='dqi.kmb',sha256=read(root/'dqi.resources.json')['sha256'])
    p=root/loc['selected'];key=loc['sha256']
    info=read(p.with_suffix('.resources.json'))
    assert sha(p)==info['sha256']==key
    r=root/'receipts'/key[:16]
    totals=dict(sha256=key,qubits=info['Q'],static_T=info['static_T'],num_ops=info['ops'])
    table=[]
    for kind,n in [('official',3),('engine',5)]:
        reports=[r/f'{kind}-{i}.json' for i in range(n)]
        data=[read(x) for x in reports]
        for j,d in enumerate(data):
            assert d['salt']==SALTS[j] and d['verified_shots']==102400 and d['workers']==2
            assert d['circuit_sha256']==key and d['num_qubits']==info['Q']
            assert d['max_toffoli_count']==info['static_T']
            assert d['verifier_sha256']=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
            assert d['kickmix_sha256']=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
            assert abs(d['score']-d['repetition_factor']*info['Q']**2*d['toffoli_count'])<0.001
            if kind=='engine' and j<3:
                other=read(r/f'official-{j}.json')
                for k in ('verified_shots','circuit_sha256','salt','toffoli_count','value_errors','phase_errors','num_qubits','max_toffoli_count','score','reaction_depth','num_ops'):
                    assert d[k]==other[k],(k,d[k],other[k])
            table.append(dict(implementation=kind,**{k:d[k] for k in ('salt','verified_shots','value_errors','phase_errors','toffoli_count','score','status','seconds')}))
        h={k:sum(d[k] for d in data) for k in ('verified_shots','value_errors','phase_errors')}
        h.update(passes=sum(d['status']=='PASS' for d in data),mean_T=statistics.mean(d['toffoli_count'] for d in data),mean_cost=statistics.mean(d['score'] for d in data))
        totals[kind]=h
        if (root/'tmp/guard_replay.exe').exists():
            out=r/f'{kind}_stages.csv'
            subprocess.run([sys.executable,'-B',str(root/'stage_charges.py'),str(root/'receipts/counts'),str(p.with_suffix('.resources.json')),str(out),*map(str,reports)],check=True)
            with out.open() as f:rows=list(csv.DictReader(f))
            with (root/'receipts/projected_guards.csv').open() as f:projections={row[0]:row[1:] for row in list(csv.reader(f))[1:]}
            for row in rows:
                if row['stage'] in ('total','chien'):continue
                for i in range(n):assert float(row[f'{kind}-{i}'])==float(projections[row['stage']][i]),row
            h['stage_means']={row['stage']:float(row['mean']) for row in rows}
    totals['unique_shots']=totals['engine']['verified_shots']
    totals['matched_salts']=3
    with (r/'draws.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=table[0]);writer.writeheader();writer.writerows(table)
    print(json.dumps(totals,indent=2))
    (r/'results.json').write_text(json.dumps(totals,indent=2)+'\n')
if __name__=='__main__':main()
