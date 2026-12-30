"""Recheck the shipped KMB bytes and measured costs without rerunning the simulator."""
from pathlib import Path
import sys,json,hashlib,math,struct
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'chair/fusion36'))
from audit_cost import count
from binary import encode
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def verify(name):
    p=root/name
    d=read(p/'cost.json');w=d['q']
    measured=read(p/'google1.json')
    vqk=read(p/'vqk.log')
    rt=read(root/'roundtrip.json')[str(w)]
    digest=sha(p/'invsqrt.kmb')
    assert digest==d['sha256']==rt['sha256'] and rt['ops']==d['operations']
    assert encode((p/'invsqrt.kmx').read_text())==(p/'invsqrt.kmb').read_bytes()
    assert struct.unpack_from('<I',(p/'invsqrt.kmb').read_bytes(),20)[0]==w==d['peak']
    assert d['audit']==count(p/'invsqrt.kmx')
    for test in (measured,vqk):
        assert test['status']=='PASS' and test['circuit_sha256']==digest and test['num_qubits']==w
        assert test['verified_shots']==3133452 and test['t_count']==1 and test['rotation_count']==33
        assert abs(test['score']-test['toffoli_equivalent']*w)<1e-6
    m=vqk['min_margin_units']
    assert m==d['margin']==63973028
    R=33/4*(.56*math.log2(2**64*33/(math.pi*m))+5.3)+.25
    A=d['audit']['expected']
    assert abs(R-d['phase'])<1e-9 and abs((A+R)*w-d['expected_score'])<1e-7
    assert sum(a+b for _,_,_,a,b in d['stages'])==A
    co=d['correction']
    assert co['total']==A-1286==co['fwd']+co['reverse']
    blk=read(p/'block.json')
    assert blk['codes']==524288 and all(v==0 for k,v in blk.items() if k.endswith('_errors'))
    return dict(width=w,op_count=rt['ops'],pair0=co['pair0'],pair2=co['pair2'],
                both=co['selected_pair_subtotal'],correction=co['total'],
                correction_fwd=co['fwd'],correction_rev=co['reverse'],arithmetic=A,
                phase=R,expected=d['expected_score'],google1=measured['score'],vqk1=vqk['score'],sha256=digest)
if __name__=='__main__':
    rows=[verify(n) for n in ('q36','q54','q71','q76')]
    bound=read(root/'bounds.json')
    assert bound['minimum']==2*bound['combined_rank']-bound['input_rank']-bound['output_rank']==91
    assert bound['minimum']>bound['strict_budget']
    results=dict(verified=rows,google_verifier_sha256='ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a',google_shots_per_x=1,vqk_shots_per_x=1,best_width=min(rows,key=lambda a:a['expected'])['width'])
    (root/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    print('Byte, score, domain, and gate-count checks passed for',len(rows),'circuits')

