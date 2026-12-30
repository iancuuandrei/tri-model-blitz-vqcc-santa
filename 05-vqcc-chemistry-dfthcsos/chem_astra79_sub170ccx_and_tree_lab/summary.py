from common import *
from grid import csvsave
from costing import pricing
from chains import shape
import csv
def rows(f):
    with open(f,encoding='utf8') as fp:return list(csv.DictReader(fp))
def dump():
    allrows=rows('results/constructive.csv');packed=rows('results/packed.csv')+rows('results/quad.csv')
    data=[]
    for A in [1219,1346,1473,1840]:
        for J in [5,6]:
            for m in range(14,31,2):
                def match(x):return (int(x['A']),int(x['J']),int(x['m']))==(A,J,m)
                a,b=[x for x in allrows if match(x)]
                assert (a['M'],b['M'])==('16','32') and b['evict']=='0'
                group=[x for x in packed if match(x)]
                sel=min([a,b]+group,key=lambda x:int(x['ccx']))
                k=13 if J==5 else 11
                rec=dict(A=A,J=J,active_bits=m,k=k,M16_source=int(a['ccx']),M32_source=int(b['ccx']),M16_ordered=min([int(z['ccx']) for z in group],default=''),
                    best_constructed=int(sel['ccx']),best_radix=int(sel['M']),ordered_low_checks=int(sel.get('peels',0)),
                    writes=int(sel['writes']),high_ccx=int(sel['high']),low_ccx=int(sel['low']),evictions=int(sel['evict']),qubits=int(sel['nq']),
                    hmr=int(sel['hmr']),edited_addresses=int(sel['dead_cells']),checked=int(sel['checked']),post_mixed_rank=int(sel['m_post']),
                    instance='projected',bound_type='achieved upper bound',gate_sha256=sel['gate_sha256'])
                assert rec['post_mixed_rank']==m and rec['checked']==A*2 and rec['qubits']<=128
                assert rec['best_constructed']==rec['writes']+rec['high_ccx']+rec['low_ccx']
                data.append(rec)
    assert len(data)==72;csvsave('ccx_frontier.csv',data)
    for i in range(0,len(data),9):
        z=data[i:i+9]
        print(z[0]['A'],z[0]['J'],[v['best_constructed'] for v in z])
    t=rows('results/chain_summary.csv');other=rows('results/chain_alt.csv')
    d=[]
    for a in t:
        n=int(a['A']);j=int(a['J']);m=int(a['active'])
        choices=[r for r in other if int(r['m'])==m] if n==1840 and j==5 else []
        if choices and sum(int(z['ccx']) for z in choices)<int(a['pass_ccx']):
            assert len(choices)==15
            a.update(radix=32,first=choices[0]['ccx'],last=choices[-1]['ccx'],pass_ccx=sum(int(z['ccx']) for z in choices),
                interior_min=min(int(z['ccx']) for z in choices[1:-1]),interior_max=max(int(z['ccx']) for z in choices[1:-1]),peak_q=max(int(z['nq']) for z in choices))
        a.update(pricing(shape(n),j,int(a['pass_ccx'])))
        d.append(a)
    out=[]
    for a in d:
        if int(a['J'])!=5:continue
        n=int(a['A']);m=int(a['active'])
        b=next(z for z in d if int(z['J'])==6 and int(z['A'])==n and int(z['active'])==m)
        rec=dict(A=n,active_bits=m,assumed_shape=a['shape'],Tnl=a['Tnl'],radix5=a['radix'],radix6=b['radix'],ccx5=a['pass_ccx'],ccx6=b['pass_ccx'],
            Q5=a['Q'],Q6=b['Q'],lambda_assumed=46.93,model5_M=a['model_M'],model6_M=b['model_M'],delta6_minus_5_M=b['model_M']-a['model_M'],
            budget5_195=a['budget_195'],budget6_195=b['budget_195'],budget5_220=a['budget_220'],budget6_220=b['budget_220'])
        out.append(rec)
    csvsave('pass_comparison.csv',sorted(out,key=lambda a:(a['A'],a['active_bits'])))
    assert len(out)==20
    print('J6 cheaper',sum(a['delta6_minus_5_M']<0 for a in out))
    for a in out:print(a['A'],a['active_bits'],a['ccx5'],a['ccx6'],round(a['model5_M'],3),round(a['model6_M'],3),round(a['delta6_minus_5_M'],3))
    uni=json.load(open('expectations.json'));sto=json.load(open('expectations_stochastic.json'))
    rows0=rows('chemistry.csv');trees=[]
    for c in ['R11B','B28','R11','R14']:
        st=json.load(open('results/'+c+'_trees.json'))
        by={a['tag']:a for a in rows0 if a['case']==c and int(a['r'])==0}
        for tag in ['balanced','skew','huffman','tree_min_q','tree_max_followers']:
            a=by[tag];pr=st[tag];p=c+'_'+tag
            assert abs(float(a['e2_mHa'])-pr['raw_mHa'])<1e-8
            trees.append(dict(case=c,tree=tag,ec=float(a['ec_mHa']),e1=float(a['e1_mHa']),e2=float(a['e2_mHa']),extra=float(a['extra_mHa']),
                delta_extra_balanced=float(a['extra_mHa'])-float(by['balanced']['extra_mHa']),
                delta_extra_skew=float(a['extra_mHa'])-float(by['skew']['extra_mHa']),
                safe_edges=pr['safe'],immune_transitions=a['safe_transitions'],depth=pr['depth'],leader_3_to_rest=pr['leader3_to_rest'],
                local_uniform_extra=pr['expected_local_mHa'],exact_uniform_extra=uni.get(p,{}).get('extra_rms_mHa',''),
                exact_stochastic_extra=sto.get(p,{}).get('extra_rms_mHa','')))
            if c in ['R11B','B28']:print(c,tag,*[round(float(trees[-1][k]),4) for k in ['e1','e2','extra','delta_extra_balanced','delta_extra_skew','leader_3_to_rest','exact_uniform_extra','exact_stochastic_extra']])
    csvsave('tree_metrics.csv',trees)
    receipts=dict(full_grid=len(allrows),grid_cases=sum(int(x['checked']) for x in allrows),
        ordered=len(packed),ordered_cases=sum(int(x['checked']) for x in packed),chem_records=len(rows0),
        passing_controls=sum(x['chem_pass']=='True' for x in rows0),chain_comparisons=len(out),J6_wins=sum(a['delta6_minus_5_M']<0 for a in out),
        chain_checks=sum(int(a['directional_cases']) for a in d),qubit_max=max(int(x['nq']) for x in allrows+packed))
    print(receipts)
    save('results/summary.json',receipts)
    check()
if __name__=='__main__':dump()
