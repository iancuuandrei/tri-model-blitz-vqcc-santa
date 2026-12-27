# SPDX-License-Identifier: Apache-2.0
"""Independent continuous readback on the unmodified official vector evaluator."""
import sys,os,math
from working_set import limit_rss,peak_rss
limit_rss(540)
from readback import np,json,load,PINS,dm,ref,digest,HERE,N
import states

def audit(name,inputs):
    data,fixed=inputs
    s=dm.symmetric_from_lower(fixed['Hsym_lower'],N).astype(float)
    beta=float(fixed['H1_I'].item())-np.trace(s)/2
    prev=HERE/'runs'/name/'continuous'
    report=json.loads((prev/'report.json').read_text())
    events=list(map(json.loads,(prev/'events.jsonl').read_text().splitlines()))
    assert next(e for e in events if e['tag']=='inputs')['hashes']==PINS
    assert next(e for e in events if e['tag']=='initial')['seed']==42
    assert digest(prev/report['state']/'state.json')==report['sha256']
    stages=[]
    for state in [report['state'],'gap_corrected']:
        a=states.read(prev/state)
        r,b,c=a['w'].shape
        assert np.array_equal(a['tie'],np.arange(r*b).reshape(r,b)) and N+r*b<=1473
        w=a['w'];u=a['u']
        # Offsets do not enter e2. A zero offset for the uncorrected tensor
        # isolates its raw error without fitting a new numerical state.
        o=a.get('o',np.zeros((r,c)))
        x=dm.reconstruct_x(u.reshape(r,b,N),w)
        h=dm.build_h1_prime(data['h1_thc'],s,beta,data['electrons'],o,x)
        v=np.vstack((np.linalg.eigh(h)[1].T,u))
        val=dm.evaluate_dfthc_vectors(v,w,o,s,beta,data,energy_upper=ref.UPPER_ENERGY)
        target=report if state!='gap_corrected' else report['gap_corrected']
        assert abs(val['error_2']*1000-target['e_c_mHa'])<1.e-7
        out=dict(state=state,sha256=digest(prev/state/'state.json'),e_c_mHa=val['error_2']*1000)
        if state=='gap_corrected':
            assert abs(val['lambda_eff']-target['lambda_eff'])<1.e-8 and val['gap_in_domain']
            out.update(lambda_eff=val['lambda_eff'],E_gap=val['E_gap'],gap_in_domain=bool(val['gap_in_domain']))
        stages.append(out)
    assert 'torch' not in sys.modules
    result=dict(name=name,shape=report['shape'],steps=report['accepted'],stages=stages,
        extra_allowance_mHa=math.sqrt(max(0.,19.95**2-stages[0]['e_c_mHa']**2)),
        checker='dfthc_math.evaluate_dfthc_vectors',hashes=PINS,peak_host_bytes=peak_rss(),
        pid=os.getpid(),torch_imported=False)
    (prev/'official_vectors.json').write_text(json.dumps(result,indent=2,default=lambda v:v.item())+'\n')
    print(name,stages,result['extra_allowance_mHa'],peak_rss(),flush=True)
if __name__=='__main__':
    data=load()
    for name in sys.argv[1:]:
        assert name.isalnum()
        audit(name,data)
