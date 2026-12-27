# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import math,sys,hashlib,csv,re,json
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text())
def csvfile(name,data):
 with open(name,'w',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
def run():
 ledgers=[];stages=[];recipes={};rows=[]
 for path in sorted(Path('.').glob('*/build.json')):
    folder=path.parent;key=folder.name
    d=load(path);v=load(folder/'vqk.json');a=load(folder/'measurement_proof.json');b=load(folder/'rank.json')
    assert v['status']=='PASS' and v['verified_shots']==a['domain']==3133452 and v['failed_shots']==a['residual_signs']==0
    assert a['input_restored'] and a['scratch_clean'] and v['run']['threads']==2
    assert d['kmb_sha256']==v['circuit_sha256']==a['kmb_sha256']==sha(folder/'invsqrt.kmb')
    assert d['kmx_sha256']==a['kmx_sha256']==sha(folder/'invsqrt.kmx')
    assert d['lp']['margin']==v['min_margin_units']
    assert d['rotations']==v['rotation_count'] and d['direct_T']==v['t_count'] and v['num_qubits']==d['Q']==d['peak']
    assert sum(x[3]+x[4] for x in d['stages'])==d['products']
    assert abs(d['lp']['charge']-v['rotation_count']*v['rotation_t_each']/4)<0.00001
    assert abs(v['score']-d['analytical'])<5
    def peak(phase):
        t=(folder/(phase+'_time.txt')).read_text()
        assert 'Exit status: 0' in t
        return int(re.search(r'Maximum resident set size .kbytes.: (\d+)',t).group(1))
    e=dict(design=key,Q=d['Q'],R=d['rotations'],products=d['products'],direct_T=d['direct_T'],rotation_charge=d['lp']['charge'],
           analytical=d['analytical'],vqk_score=v['score'],domain=v['verified_shots'],failures=v['failed_shots'],minimum_ticks=v['min_margin_units'],
           HMR=a['measurements'],residual_signs=a['residual_signs'],divider_floor=b['rank_floor_products'],divider_budget=b['required_divider_below'],
           fixed_rest_score_floor=b['score_lower_bound'],vqk_kib=peak('verify'),proof_kib=peak('proof'),kmb_sha256=v['circuit_sha256'])
    ledgers.append(e)
    for stage,l,p,f,r in d['stages']:
        rr=[row for row in d['rows'] if row[0]==stage]
        def banks(i):return '|'.join(map(str,sorted(set(t[i] for t in rr)))) or 'n/a'
        stages.append(dict(design=key,Q=d['Q'],stage=stage,live_at_entry=l,clean_at_entry=d['Q']-l,peak_live=p,min_clean=d['Q']-p,
                           forward_adder_C=banks(4),inverse_adder_C=banks(5),forward=f,reverse=r,total=f+r))
    for j,(stage,tgt,src,cin,c1,c2,f,r) in enumerate(d['rows']):
        rows.append(dict(design=key,row=j,stage=stage,width=len(tgt),forward_C=c1,reverse_C=c2,before_affine_forward=f,before_affine_reverse=r))
    recipes[key]=d
 assert len(ledgers)==14
 ledgers.sort(key=lambda t:t['vqk_score'])
 csvfile('results.csv',ledgers);csvfile('stages.csv',stages);csvfile('adder_rows.csv',rows)
 Path('recipes.json').write_text(json.dumps(recipes,sort_keys=True,separators=(',',':'))+'\n')
 print('validated',len(ledgers),'best',ledgers[0],'max RSS kiB',max(z['vqk_kib'] for z in ledgers),max(z['proof_kib'] for z in ledgers))
if __name__=='__main__':run()

