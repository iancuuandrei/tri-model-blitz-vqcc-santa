# SPDX-License-Identifier: Apache-2.0
"""Regenerate the trial ledger from CPU receipts only. All scores here are counterfactual."""
import csv,math,sys,os,json
from working_set import limit_rss
limit_rss(400)
from costs90 import resource,cp,digest,HERE
from readback import PINS
import states
BASE=('87_16_5','60_16_8','22_63_30','22_63_26','28_47_28','14_95_31','15_95_29')
ADAPT=('93_15_5','22_63_24','24_63_26','30_47_24')
def budget(r,lam,target):
    q,t=r['Q'],r['T_nl']
    n=math.ceil((target/(q*lam)-t)/2)-1
    while lam*(2*n+t)*q>=target:n-=1
    while lam*(2*n+2+t)*q<target:n+=1
    assert lam*(t+2*n)*q<target<=lam*(t+2*n+2)*q
    return n
def projection(r,lam):
    q,t,h=r['Q'],r['T_nl'],r['H16']
    b=budget(r,lam,243000000)
    n=3817*h/93
    return dict(b243=b,b200=budget(r,lam,200000000),b243730=budget(r,lam,243730000),b243995920=budget(r,lam,243995920),
        b243_at_46_94=budget(r,46.94,243000000),b200_at_46_94=budget(r,46.94,200000000),
        projected_ccx_per_pass=n,headroom_b243=b-n,headroom_integer_b243=b-math.ceil(n),
        projected_score=lam*(t+2*n)*q,projected_score_3817=lam*(t+2*3817)*q)
def row(folder):
    f=folder/'cpu.json'
    v=json.loads(f.read_text())
    p=v['process']
    assert p['CUDA_VISIBLE_DEVICES']=='-1' and not p['torch_imported'] and p['peak_host_bytes']<1.3*1024**3
    assert v['input_sha256']==PINS and digest(folder/'state.json')==v['state_sha256']
    assert digest(folder/'corrected'/'state.json')==v['corrected_sha256']
    assert folder.relative_to(HERE).as_posix()==v['source']
    s=v['shape']
    res=resource(*s)
    assert res==v['resource']
    g=v['official']
    assert g['gap_in_domain'] and 1000*g['error_2']==v['e_c_mHa'] and g['lambda_eff']==v['lambda_eff']
    r,b,c=s
    model=cp.SpinFreeData_V1(R=r,B=b,C=c,N=76,chi=10,beta=7)
    k2=model.find_qroam_size_to_minimize_global_temp_ancilla((b-1).bit_length()+11)
    return dict(shape='/'.join(map(str,s)),R=r,B=b,C=c,RC=r*c,A=res['A'],H16=res['H16'],qubit_k2=k2,
        toffoli_k2=min(k2,b.bit_length()-1),Q=res['Q'],T_nl=res['T_nl'],outer=res['outer'],inner=res['inner'],givens=res['givens'],
        stage='continuous',signed_steps=v['steps'],psd_steps=600,warm_steps=7600,
        raw_e_c_mHa=v['raw']['error_2']*1000,e_c_mHa=v['e_c_mHa'],e1_mHa=g['error_1']*1000,e2_mHa=g['error_2']*1000,
        E_gap=g['E_gap'],Lambda=g['Lambda'],lambda_eff=g['lambda_eff'],gap_in_domain=g['gap_in_domain'],
        physics='VERIFIED_CONTINUOUS',score_status='PROJECTED',**projection(res,g['lambda_eff']),
        path=v['source'],state_sha256=v['state_sha256'],corrected_sha256=v['corrected_sha256'],
        receipt=f.relative_to(HERE).as_posix(),receipt_sha256=digest(f),cpu_pid=p['pid'],torch_imported=p['torch_imported'],
        CUDA_VISIBLE_DEVICES=p['CUDA_VISIBLE_DEVICES'],cpu_peak_bytes=p['peak_host_bytes'])
def collect(strict=True):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and 'torch' not in sys.modules
    allrows=[]
    byshape={}
    summaries={}
    for folder in sorted((HERE/'runs').iterdir(),key=lambda x:x.stat().st_ctime_ns):
        if folder.name not in BASE+ADAPT: continue
        rows=[row(f.parent) for f in sorted(folder.glob('s*/cpu.json'))]
        allrows.extend(rows)
        if not (folder/'report.json').exists():continue
        report=json.loads((folder/'report.json').read_text())
        assert rows[-1]['e_c_mHa']==report['e_c_mHa']
        assert [x['path'] for x in rows]==report['checkpoints']
        assert rows[-1]['shape']==folder.name.replace('_','/')
        short=rows[0]['B']<=16 and rows[2]['e_c_mHa']>35 and rows[1]['e_c_mHa']-rows[2]['e_c_mHa']<1
        assert [x['signed_steps'] for x in rows]==[5000,10000,15000]+([] if short else [30000])
        assert report['stop']==('15k_flat_above_35' if short else '30k')
        assert report['sampled_peak_MiB']<=2560 and report['peak_host_bytes']<1.3*1024**3
        byshape[folder.name]=rows
        summaries[folder.name]=dict(**report,diagnostic_h100=folder.name=='24_63_26',endpoint=rows[-1])
    if strict:
        assert set(BASE)<=set(byshape)
        def end(key): return byshape[key][-1]['e_c_mHa']
        active=[min(end('87_16_5'),end('60_16_8'))<18,end('22_63_26')<=13,12.5<=end('22_63_30')<=14.5,end('28_47_28')<=14.5]
        assert set(byshape)==set(BASE)|{k for k,on in zip(ADAPT,active) if on}
    ranked=sorted((x['endpoint'] for x in summaries.values() if x['endpoint']['e_c_mHa']<=13),
                   key=lambda r:(r['projected_score'],-r['headroom_b243']))
    return allrows,summaries,ranked
def write_csv(rows):
    assert rows
    with (HERE/'trials.csv').open('w',newline='',encoding='utf-8') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
if __name__=='__main__':
    rows,summary,ranked=collect('--partial' not in sys.argv)
    if rows:write_csv(rows)
    print('Checkpoints',len(rows),'finished shapes',len(summary),'admitted',[r['shape'] for r in ranked])
    for key,v in summary.items():
        r=v['endpoint']
        print(key,r['e_c_mHa'],r['lambda_eff'],r['projected_score'],r['headroom_b243'])
