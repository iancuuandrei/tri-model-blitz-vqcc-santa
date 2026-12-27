# SPDX-License-Identifier: Apache-2.0
"""Reconcile local counts and public claims without inventing unpublished splits."""
import json, csv, hashlib
from pathlib import Path
from decimal import Decimal as D, getcontext
getcontext().prec=34
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads((ROOT/p).read_text())
def save(p,v):(ROOT/p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def out_csv(p,rows):
    with (ROOT/p).open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
def price(t,q):return t*q*q*R
def gates(s,q):return D(s)*10**9/(q*q*R)
R=D('1.1912604648115832')
ledger=ROOT.parents[2]/'00-alphaevolve-arena/research/kaggle_public_sota'
g=(('S1','Extraction and end node',['extract','terminal','terminal_return','extract_return'],D('122342')),
   ('S2','Polynomial synthesis',['synthesis','synthesis_return'],D('67361')),
   ('S3','Numerator conversion',['converter','converter_return'],D('82789')),
   ('S4','Chien scan',['chien'],D('44162.39')))
def main():
    a=read('receipts/parent/charged.json')
    s={r['stage']:D(sum(r['gate_shots'].values()))/a['shots'] for r in a['table']}
    st={r['stage']:r['static'] for r in a['table']}
    base=sum(s.values())
    pub=sum(row[-1] for row in g)
    stated=D('315398.49')
    assert abs(float(base)-a['total'])<1e-8
    costs=[('M28 projection',gates('304.542759',900)),('Aldemir hybrid v13',D('315665.06')),
           ('Aldemir f49a1192',D('315579.90')),('Lavrentev e00da566',stated)]
    comp=read('stack/local/first.resources.json')
    nc={r['stage']:r['static_T'] for r in comp['stages']}
    tables=[]
    for label,name,tags,n in g:
        x=sum(s[t] for t in tags)
        tables.append(dict(group=label,scope=name,local_static=sum(st[t] for t in tags),local_charged=str(x),m28_ledger=str(n),difference=str(x-n),basis='analogous groups only' if label!='S4' else 'charged scan count'))
    tables.append(dict(group='R',scope='Ledger subtotal to V23',local_static='',local_charged='',m28_ledger='',difference=str(pub-stated),basis='no stage attribution'))
    tables.append(dict(group='Total',scope='Parent minus V23',local_static=sum(st.values()),local_charged=str(base),m28_ledger='',difference=str(base-stated),basis='two default draws'))
    assert sum(D(t['difference']) for t in tables[:-1])==base-stated
    out_csv('stage_diff.csv',tables)
    details=[]
    for name,val in s.items():
        details.append(dict(stage=name,parent_static=st[name],parent_charged=str(val),combined_static=nc[name],static_saved=st[name]-nc[name]))
    out_csv('local_stages.csv',details)
    assert sum(row['static_saved'] for row in details)==1011
    pl=read('fusion/ablation/plan.json')['stats']
    c=read('receipts/ablation/smoke.json')
    assert c['num_qubits']==900 and c['verified_shots']==4096 and c['value_errors']==c['phase_errors']==0
    models=dict(zero_error_factor=float(R),parent_mean_T=str(base),v23_gap=str(base-stated),aggregate_gap_to_315398=str(base-D(315398)),
        m28_ledger_subtotal=str(pub),ledger_to_v23=str(pub-stated),ledger_to_m28_projection=str(pub-costs[0][1]),
        price_889=float(price(base,889)),width_increase_pct=float((D(900)**2/D(889)**2-1)*100),
        breakeven_total=float(base*(1-D(889)**2/D(900)**2)),breakeven_per_qubit=float(base*(1-D(889)**2/D(900)**2)/11),
        public=[dict(name=n,T=float(t),zero_error_price=float(price(t,900)))for n,t in costs],
        thresholds={str(q):{p:float(gates(p,q)) for p in ('313.315','304.51','300','295')} for q in (889,900)},
        ablation=dict(**pl,measured_smoke_T=c['toffoli_count'],zero_error_price_projection_only=float(price(D(str(c['toffoli_count'])),900))))
    save('gap.json',models)
    print(json.dumps(tables,indent=2))
if __name__=='__main__':main()

