"""Cross-audit the immutable verifier receipts and reproduce the four circuits."""
from checkpoints import build_minimal,build_exact,build_compact,build_wide
from network import ROOT,complete,K,impl,chosen,N
from binary import encode
from audit_cost import count
from pathlib import Path
import math,json,hashlib,struct,sys

def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def one(name,fn,quick=False):
    p=ROOT/name
    cost=read(p/'cost.json')
    kmb=(p/'invsqrt.kmb').read_bytes()
    text=(p/'invsqrt.kmx').read_text(encoding='ascii')
    q=struct.unpack_from('<I',kmb,20)[0]
    assert q==cost['q']==cost['peak']
    assert encode(text)==kmb
    assert count(p/'invsqrt.kmx')==cost['audit']
    rt=read(ROOT/'roundtrip.json')[name]
    digest=sha(p/'invsqrt.kmb')
    assert digest==cost['sha256']==rt['sha256']
    v,g=read(p/'vqk.log'),read(p/'google1.json')
    for h in [v,g]:
        assert h['circuit_sha256']==digest and h['status']=='PASS'
        assert h['num_qubits']==q and h['num_ops']==rt['ops']==cost['operations']
        assert h['verified_shots']==N and h['worst_error_over_tolerance']<1
        assert h['rotation_count']==33 and h['t_count']==1
        assert abs(h['score']-h['toffoli_equivalent']*q)<1e-6
    m=v['min_margin_units']
    assert m==cost['margin']==chosen['sol']['min_slack']==25992321
    price=33/4*(.56*math.log2(2**64*33/(math.pi*m))+5.3)+.25
    A=cost['audit']['expected']
    assert abs(price-cost['phase'])<1e-9 and abs((A+price)*q-cost['expected_score'])<1e-7
    assert sum(a+b for _,_,_,a,b in cost['stages'])==A
    assert cost['outside']==987 and cost['nonlinear_division']==A-987
    stages=cost['stages'][1:]
    stages=stages[:next(i for i,s in enumerate(stages) if s[0]=='DIV2_LINEAR')]
    def group(pred):
        ss=[s for s in stages if pred(s[0])]
        return sum(s[3]+s[4] for s in ss)
    groups=dict(curved=group(lambda k:k.startswith('H')),slope=group(lambda k:'SLOPE' in k),
        tail=group(lambda k:k=='TAIL'),recovery=group(lambda k:k in ['SEVEN','CLEAR_BC','INITIAL_VOTES','LOW_RETURN','LOW_VOTES','LOW_BASE']))
    assert sum(groups.values())==A-987
    if not quick:
        c,data=complete(fn)
        assert c.cap==q and c.toffolis_exp()==A
        assert json.loads(json.dumps(data['stages']))==cost['stages']
        regenerated=K.kmx_text(c,impl.W.X)
        normalized='\n'.join(line for line in regenerated.splitlines() if not (line.startswith('Z_POW') and line.endswith(' 0.0')))+'\n'
        assert normalized==text and encode(normalized)==kmb
    print(name,digest,cost['expected_score'],flush=True)
    return dict(width=q,forward=sum(s[3] for s in stages),reverse=sum(s[4] for s in stages),division=A-987,
        parts=groups,other=987,charge=price,products=A,expected=(A+price)*q,google=g['score'],vqk=v['score'],sha256=digest)

def main(quick=False):
    cases={'q36':build_minimal,'q43':lambda:build_compact(43),'seven43':build_exact,'wide':lambda:build_wide(146)}
    results={name:one(name,fn,quick) for name,fn in cases.items()}
    cp=read(ROOT/'checkpoints.json')
    for name in cases:
        row=cp[name]
        assert row['entries']==(N if name!='wide' else 32768)
        assert row['handoffs']==15 and row['curved_states']==7
        assert row['feature_bits']==(7 if name in ('wide','seven43') else 0)
        assert row['dirty_scratch']==row['return_mismatches']==row['phase_mismatches']==row['quotient_mismatches']==0
    assert cp['same_forward_prefix_seven43_q43']
    ref=read(ROOT.parent/'chair/fusion36/output/stages.json')
    assert ref['kmb_sha256']==sha(ROOT.parent/'chair/fusion36/output/invsqrt.kmb')
    assert abs(36*(ref['expected_toffolis']+ref['rotation_equivalents']+0.25)-ref['expected_score'])<1e-7
    previous=read(ROOT.parent/'direct/results.json')
    cut=read(ROOT/'cut.json')
    assert cut['base']['lower']==392 and cut['with_features']['lower']==396
    assert cut['column_ranks']==cut['row_ranks']
    assert abs(cut['budget']-previous['strict_budget_36'])<1e-7
    partial=read(ROOT/'slope_cut.json')
    assert partial[-1]['seven_cut']==396 and partial[4]['seven_cut']==384
    report=dict(circuits=results,inputs=N,shots_per_input=1,control=ref['expected_score'],
        difference_vs_previous_36=results['q36']['expected']-previous['circuits'][0]['expected'],
        difference_vs_previous_43=results['q43']['expected']-previous['circuits'][1]['expected'],
        verifier_sha256=previous['verifier_sha256'])
    path=ROOT/'results.json'
    if path.exists():assert read(path)==report
    else:path.write_text(json.dumps(report,indent=2)+'\n')
    print('All checks passed.')

if __name__=='__main__':main('--quick' in sys.argv)

