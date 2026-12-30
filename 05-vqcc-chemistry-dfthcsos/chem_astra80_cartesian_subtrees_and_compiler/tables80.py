# SPDX-License-Identifier: Apache-2.0
from six80 import *
from cost80 import *
from measure import collect,passed
from cartesian import group_indices,masks
import csv
def js(f):return json.loads(Path(f).read_text())
def compiler_table():
    out=[]
    for n,j,m,t,ex,b,c in list(configs())+list(configurations36()):
        tag=f'{n}_{j}_m{m}_t{t}_e{int(ex)}_b{b}_c{c}'
        r=js('results/loader_'+tag+'.json')
        sp=js('results/sparse_'+tag+'.json') if b<6 else None
        best=min([r,sp],key=lambda z:z['ccx']) if sp else r
        row=dict(best,original_ccx=r['ccx'],sparse_ccx=sp['ccx'] if sp else '',full_width=int(m==6*j),mode='7-bit projected fixture')
        # For exempt profiles active_rows is the number of input equivalence classes on tied bits.
        if ex:assert row['active_rows']==76+len(np.unique(np.arange(76,n)&~((1<<t)-1)))
        assert (n,j,m)==(best['A'],best['J'],best['m16'])
        assert best['ccx']==best['low']+best['high']+best['writes']
        assert best['mutations']==best['killed'] and best['checked']==2*n and best['nq']<=128
        if c:assert best['L16']==15-c
        assert sha(row['trace'])==row['trace_sha256']
        out.append(row)
    assert len(out)==690
    csvwrite('bit_tied_compiler_frontier.csv',out)
    return out

def chemistry_table():
    rows=collect()
    for r in rows:
        stage=r['stage']
        r.update(lock='nearest_7bit_W_refit',chart='canonical_box' if stage>=4 else 'screen',additional_lock_iterations=0)
    for f in Path('results').glob('progressive_*.json'):
        info=js(f);v=info['quantized']
        r=next(k.copy() for k in rows if k['case']==info['case'] and k['topology']==info['tag'] and k['stage']==6)
        r.update(lock='progressive_7bit_W_refit',additional_lock_iterations=info['nit'],e1_7bit_mHa=1000*v['error_1'],
             e2_7bit_mHa=1000*v['error_2'],lambda_eff_7bit=v['lambda_eff'],gap_7bit=v['E_gap'],pass_7bit=passed(v),
             peak_bytes=max(info['peak'],r['peak_bytes']),locked=info['locked'],sha256=info['sha256'])
        rows.append(r)
    for r in rows:
        assert r['sha256']==sha(r['locked'])
        q=np.load(r['locked'])['angle_words'][76:]
        ms,b=masks(r['topology'])
        for col,mask in enumerate(ms):
            if not mask:continue
            groups=group_indices(len(q),mask)
            v=(q[:,col]&63)>>(6-b)
            assert np.array_equal(v,v[np.unique(groups,return_index=True)[1]][groups])
    assert len(rows)==68 and not any(r['pass_7bit'] for r in rows)
    csvwrite('chem_expressivity_76o.csv',rows)
    return rows

def extra():
    out=[];paths={1219:(9,127,45),1346:(10,127,43),1473:(11,127,37),1840:(28,63,24)}
    for f in sorted(Path('results').glob('chain_*json')):
        r=js(f)['summary'];sh=paths[r['A']];s=costs(sh,r['J'])
        out.append(dict(r,shape='/'.join(map(str,sh)),Q=s['Q'],T_nl=s['T_nl'],lambda_assumed=46.94,
            conditional_M=46.94*s['Q']*(2*r['ccx_pass']+s['T_nl'])/1e6,chemistry='untrained synthetic'))
    csvwrite('results/narrow_chains.csv',out)
    actual=[]
    for f in sorted(Path('results').glob('actual_*json')):
        r=js(f)['summary'];vv=js(f"results/{r['case']}_{r['topology']}_{r['stage']}.json")
        actual.append(dict(r,e1_mHa=vv['quantized']['error_1']*1000,e2_mHa=vv['quantized']['error_2']*1000,measured_lambda=vv['quantized']['lambda_eff']))
    csvwrite('results/actual_chains.csv',actual)
    return out,actual
def detail(rows):
    out=[]
    for r in rows:
        if r['family']!='fused':continue
        n=r['A'];j=r['J'];m=r['m'];L=r['L'];a=r['ccx']
        if j!=5:continue
        for shape in {1219:[(9,127,45)],1346:[(10,127,43)],1473:[(11,127,37),(11,127,42)],1840:[(28,63,24)]}[n]:
            # Four leaders charged at the actual strict11 cost. For other shapes this is a sensitivity only.
            s=costs(shape,j);cost=1112+11*a
            t=dict(shape='/'.join(map(str,shape)),J=j,m=m,L=L,follower=a,leader_allowance=1112,
                projected_ccx=cost,conditional_M=46.94*s['Q']*(2*cost+s['T_nl'])/1e6)
            for k in [270,243.73,243,195]:t['pass_budget_'+str(k)]=cost<=s['CCX_max_'+str(k)]
            out.append(t)
    csvwrite('results/depth.csv',out)
if __name__=='__main__':
    rows=compiler_table();detail(rows);chem=chemistry_table();out,act=extra()
    save('results/tables.json',dict(peak=check(),frontier=len(rows),chemistry=len(chem),narrow=len(out),actual=len(act)))
