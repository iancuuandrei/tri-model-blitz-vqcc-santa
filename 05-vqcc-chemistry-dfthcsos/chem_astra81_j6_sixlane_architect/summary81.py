"""Join the compiled KMB families with their chemistry and immutable costs."""
from recheck81 import *
import collections
LAM=46.93
def fixscore(t):
    return {k:float(t[k]) for k in ('error_1','error_2','Lambda','E_gap','lambda_eff','E_SOS')}|dict(gap_in_domain=t['gap_in_domain']=='True')
def physical(metrics,r):return float(ver.score_from_metrics(metrics,r))
def loadchem():
    chem={}
    for c,n in [('R11B',1473),('B28',1840)]:
        for t in readcsv('results/'+c+'_chem.csv'):
            assert sha(t['file'])==t['hash']
            if t['tag'] in ('j5','tree_max_followers_j6'):
                chem[n,int(t['J']),int(t['B'])]=fixscore(t)
    for t in readcsv('results/other_metrics.csv'):
        chem[int(t['A']),int(t['J']),int(t['B']) if t['B']!='control' else 'control']=fixscore(t)
    assert len(chem)==68
    return chem
def main():
    chem=loadchem()
    paired=[];controls=[];data=[];frontier=[];summary=[]
    for n,shape in SHAPES.items():
        grid=readcsv(f'results/grid_{n}.csv')
        assert len(grid)==99 and len({t['id'] for t in grid})==99
        assert all(int(x['nq'])<=128 and int(x['killed'])==12 for x in grid)
        frontier.extend(grid)
        for B in list(reversed(BUDGETS))+(['control'] if n in [1473,1840] else []):
            row=dict(A=n,shape='/'.join(map(str,shape)),B_active=B,lambda_model=LAM)
            for j in [5,6]:
                key=f'{n}_{j}_{B}'
                rec=json.load(open(f'results/contract_{key}.json'))
                res=rec['resources'];cc=rec['ccx'];T=int(res['toffoli']);Q=res['qubits']
                P=readcsv(f'results/pass_{key}.csv')
                data.extend(P)
                opt=[x for x in P if x['selected']=='1']
                assert len(P)==len(opt)*3
                assert sum(int(x['ccx']) for x in opt)==cc and T==res['heuristic_toffoli']+2*cc
                assert max(int(x['nq']) for x in opt)==res['angles_qubits']<=128
                assert all(int(x['killed'])==12 and int(x['checked'])==2*n for x in P)
                m=chem[n,j,B]
                score=physical(m,res)
                assert math.isfinite(score)==(B=='control')
                mnew=[int(x['new_bits']) for x in opt];mx=[int(x['m_xor']) for x in opt]
                if B!='control':
                    assert sum(mnew)==B and sum(mx)==B+(18 if j==6 else 0)
                    assert (j==5 or (mnew[-1]<=18 and all(x==y for x,y in zip(mx[:-1],mnew[:-1]))))
                d=dict(ccx=cc,Q=Q,T=T,prep_givens=res['heuristic_toffoli'],score_factor=Q*T,score_at_46_93=Q*T*LAM,
                       e1_mHa=1000*m['error_1'],e2_mHa=1000*m['error_2'],lambda_actual=m['lambda_eff'],score_from_metrics=score,
                       K=len(opt),peak_qubits=res['angles_qubits'],new_bits=sum(mnew),paid_rank=sum(mx),first=int(opt[0]['ccx']),last=int(opt[-1]['ccx']),
                       last_new=mnew[-1],last_xor=mx[-1],modes=' '.join(x['mode'] for x in opt),
                       by_k=' '.join(x['ccx'] for x in opt),m_by_k=' '.join(x['new_bits'] for x in opt),rank_by_k=' '.join(x['m_xor'] for x in opt),
                       table_sha=rec['table_hash'],dir='traces/'+key)
                row.update({f'J{j}_'+k:v for k,v in d.items()})
                summary.append(dict(A=n,B=B,J=j,**d))
            assert row['J6_Q']==row['J5_Q']+7
            row.update(delta_ccx=row['J6_ccx']-row['J5_ccx'],delta_score=row['J6_score_at_46_93']-row['J5_score_at_46_93'],
                delta_e2=row['J6_e2_mHa']-row['J5_e2_mHa'],lambda6_break_even=LAM*row['J5_score_factor']/row['J6_score_factor'],
                max_ccx6_strict=math.ceil((row['J5_score_factor']/row['J6_Q']-row['J6_prep_givens'])/2)-1)
            if B=='control':
                assert abs(row['delta_e2'])<1e-8
                controls.append(row)
            else:
                for j in (5,6):
                    base=chem[n,j,450]['error_2']*1e3
                    row[f'J{j}_e2_per_removed_bit_mHa']=(row[f'J{j}_e2_mHa']-base)/(450-B) if B<450 else ''
                paired.append(row)
    orders=readcsv('results/permuted_passes.csv')
    for row in paired:
        alt=[x for x in orders if int(x['A'])==row['A'] and int(x['B'])==row['B_active']]
        top=min([row['J6_ccx']]+[int(x['reordered']) for x in alt])
        score=(2*top+row['J6_prep_givens'])*row['J6_Q']*LAM
        row.update(extra_orders=len(alt),best_observed_J6_ccx=top,best_observed_J6_score_at_46_93=score,
                   best_observed_delta=score-row['J5_score_at_46_93'])
        assert row['best_observed_delta']>0
    csvsave('j6_compiler_frontier.csv',frontier);csvsave('j6_vs_j5_equal_bits.csv',paired)
    csvsave('results/control_comparison.csv',controls);csvsave('results/compiled_passes.csv',summary)
    csvsave('results/loader_candidates.csv',data)
    matches=[]
    for n in (1473,1840):
        items=[x for x in paired if x['A']==n]
        for x in items:
            for gate in ('e2','e1_and_e2'):
                for j in (5,6):
                    ok=[t for t in items if t[f'J{j}_e2_mHa']<=x['J5_e2_mHa']+1e-9 and (gate=='e2' or t[f'J{j}_e1_mHa']<=x['J5_e1_mHa']+1e-9)]
                    if not ok:
                        assert j==6 and gate=='e1_and_e2'
                        q.update(B6='',score6=math.inf,e2_6='');continue
                    t=min(ok,key=lambda t:t[f'J{j}_score_factor'])
                    if j==5:q=dict(A=n,gate=gate,B_cap=x['B_active'],e2_cap=x['J5_e2_mHa'],e1_cap=x['J5_e1_mHa'] if gate!='e2' else '')
                    q.update({f'B{j}':t['B_active'],f'score{j}':t[f'J{j}_score_at_46_93'],f'e2_{j}':t[f'J{j}_e2_mHa']})
                q['delta']=q['score6']-q['score5'];matches.append(q)
    csvsave('results/error_caps.csv',matches)
    save('receipts/summary.json',dict(peak_rss=check(),wins=sum(x['delta_score']<0 for x in paired),cases=len(paired),
         accuracy_wins=sum(m['delta']<0 for m in matches if m['gate']=='e2')))
    print('Equal B',[(x['A'],x['B_active'],x['delta_ccx'],round(x['delta_score']/1.e6,3)) for x in paired])
    print('Controls',[(x['A'],x['J5_score_from_metrics'],x['J6_score_from_metrics']) for x in controls])
if __name__=='__main__':main()


