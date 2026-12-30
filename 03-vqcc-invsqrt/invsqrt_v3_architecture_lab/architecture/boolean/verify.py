"""Recreate and price the five complete circuits and audit verifier receipts."""
import sys,struct,hashlib
import joint_dag
from recycle import *
from binary import encode
from audit_cost import count

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def reproduce(name):
    if name=='best':return build_last()
    if name=='reuse':return physical(44)
    if name=='direct287':
        with selected():return assemble.build(287,True,lambda q:joint_dag.direct(q,True))
    q=int(name[1:])
    with final_rule():return assemble.build(q,q>=39,candidate,fitted_inverse)

def receipt(name,quick=False):
    p=HOME/name
    spec=read(p/'cost.json')
    v,g=read(p/'vqk.log'),read(p/'google1.json')
    txt=(p/'invsqrt.kmx').read_text(encoding='ascii')
    raw=(p/'invsqrt.kmb').read_bytes()
    rt=read(HOME/'roundtrip.json')[name]
    assert encode(txt)==raw and count(p/'invsqrt.kmx')==spec['audit']
    digest=sha(p/'invsqrt.kmb')
    q=struct.unpack_from('<I',raw,20)[0]
    assert spec['sha256']==rt['sha256']==digest and q==spec['q']==spec['width']
    for head in [v,g]:
        assert head['status']=='PASS' and head['circuit_sha256']==digest
        assert head['num_qubits']==q and head['verified_shots']==N
        assert head['num_ops']==rt['ops']==spec['operations']
        assert head['rotation_count']==33 and head['t_count']==1
        assert abs(head['score']-head['toffoli_equivalent']*q)<1e-6
        assert head['worst_error_over_tolerance']<1
    assert v['failed_shots']==0
    m=v['min_margin_units']
    angles='last_angles.json' if name in ('best','reuse') else 'selected_phase.json' if name=='direct287' else 'angles.json'
    assert m==spec['margin']==read(HOME/angles)['min_slack']
    charge=33/4*(.56*math.log2(2**64*33/(math.pi*m))+5.3)+.25
    A=spec['audit']['expected']
    assert abs(charge-spec['phase'])<1e-9 and abs((A+charge)*q-spec['expected_score'])<1e-7
    stage={k:(x,y) for k,x,y in spec['stages']}
    assert sum(x+y for _,_,_,x,y in spec['transfer'])==sum(stage['transfer'])
    assert sum(x for _,_,_,x in spec['decoder'])==sum(stage['residue'])
    assert sum(stage['transfer']+stage['residue'])==spec['synthesis']
    assert sum(sum(x)for x in stage.values())==spec['measured_first']
    assert sum(x+y for _,_,_,x,y in spec['outside_ledger'])==spec['outside']
    assert spec['outside']+spec['measured_first']==A
    if not quick:
        c,generated=reproduce(name)
        assert price(c)==A
        assert all(json.loads(json.dumps(value))==spec[key] for key,value in generated.items())
        text=K.kmx_text(c,list(range(22)))
        lines=[l for l in text.splitlines() if not (l.startswith('Z_POW') and l.endswith(' 0.0'))]
        assert '\n'.join(lines)+'\n'==txt
    print(name,q,round((A+charge)*q,3),digest[:12],flush=True)
    return dict(width=q,transfer_forward=stage['transfer'][0],transfer_reverse=stage['transfer'][1],
                decoder=sum(stage['residue']),synthesized=spec['synthesis'],first=spec['measured_first'],
                other=spec['outside'],charge=charge,products=A,expected=(A+charge)*q,
                google=g['score'],vqk=v['score'],sha256=digest)

def main(quick=False):
    ref=read(ARCH/'chair/fusion36/output/stages.json')
    assert ref['kmb_sha256']==sha(ARCH/'chair/fusion36/output/invsqrt.kmb')
    rows={key:receipt(key,quick)for key in ('q36','q43','direct287','best','reuse')}
    wires=read(HOME/'widths.json')
    assert min(wires,key=lambda q:q['expected'])['width']==44
    assert abs(rows['reuse']['expected']-min(x['expected']for x in wires))<1e-6
    checks=read(HOME/'checks.json')
    for t in checks['transfer']:
        assert t['inputs']==N and not any(t[n]for n in ('forward_errors','reverse_errors','dirty_scratch','sign_errors'))
        assert t['forward']==rows[t['name']]['transfer_forward']
        assert t['reverse']==rows[t['name']]['transfer_reverse']
    assert checks['decoder']['price']==rows['q36']['decoder'] and checks['decoder']['inputs']==N
    assert not any(v for k,v in checks['decoder'].items() if k.endswith('errors') or k=='dirty_scratch')
    for r,case in zip(read(HOME/'checks83.json'),('best','reuse'),strict=True):
        assert r['inputs']==N and r['width']==rows[case]['width']
        assert r['forward']==rows[case]['transfer_forward'] and r['reverse']==rows[case]['transfer_reverse']
        assert not any(r[k] for k in ('forward_errors','reverse_errors','dirty_scratch','sign_errors'))
    assert read(HOME/'selected.json')==choice()
    assert verify_law()==513
    bounds=read(HOME/'bounds.json')
    assert bounds['two_pass_minimum']==2*min(bounds['leaf_minima'].values())-62
    assert bounds['two_pass_minimum']>bounds['strict_budget']
    report=dict(circuits=rows,inputs=N,shots_per_input=1,control=ref['expected_score'],
        previous43=read(ARCH/'direct/results.json')['circuits'][1]['expected'],
        verifier_sha256='ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a')
    if (HOME/'results.json').exists():assert read(HOME/'results.json')==report
    else:save('results.json',report)
    print('KMB, expected costs and receipts match.')
if __name__=='__main__':main('--quick' in sys.argv)

