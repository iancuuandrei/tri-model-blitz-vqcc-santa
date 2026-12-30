"""Audit serialized artifacts, whole-circuit budget and the 12/8 map.
All cost estimates are read from the emitted KMX, never from a proxy table.
"""
from pathlib import Path
import hashlib,json,math,sys,struct
import numpy as np
ROOT=Path(__file__).resolve().parent
arch=ROOT.parent
base=arch/'chair/fusion36'
sys.path.insert(0,str(base))
from audit_cost import count
from binary import encode
def js(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
M=3133452
def row(name):
    folder=ROOT/name
    d=js(folder/'cost.json')
    g=js(folder/'google1.json');v=js(folder/'vqk.json')
    text=folder/'invsqrt.kmx';binary=folder/'invsqrt.kmb'
    assert sha(text)==d['kmx_sha256'] and sha(binary)==d['sha256']
    assert encode(text.read_text())==binary.read_bytes()
    assert struct.unpack_from('<I',binary.read_bytes(),20)[0]==36
    audit=count(text)
    assert audit==d['audit'] and d['qubits']==36
    n=sum(1 for line in text.open())-23
    assert n==d['operations']
    assert audit['phases']['arbitrary']==33 and audit['phases']['direct_t']==1
    assert sum(a+b for _,_,_,a,b in d['stages'])==audit['expected']
    assert max(x[2]for x in d['stages'])==36
    for m in g,v:
        assert m['status']=='PASS' and m['num_qubits']==36 and m['num_ops']==n
        assert m['circuit_sha256']==d['sha256'] and m['verified_shots']==M
        assert m['rotation_count']==33 and m['t_count']==1
        assert m['worst_error_over_tolerance']<1 and abs(m['score']-36*m['toffoli_equivalent'])<1e-6
    assert v['min_margin_units']==d['margin']==31116963
    phase=33/4*(.56*math.log2(2**64*33/(math.pi*d['margin']))+5.3)+.25
    assert abs(d['phase']-phase)<1e-9
    score=36*(audit['expected']+phase)
    assert abs(d['expected_score']-score)<1e-7
    if name.startswith('packed'):
        a=js(folder/'native.json')
        assert a['status']=='PASS' and a['shots']==M and a['phase_mismatches']==a['dirty']==0
        assert a['operations']==n and a['static']==audit['static'] and a['margin']==d['margin']
    amount=audit['expected']-1283-14.5
    assert d['over_existing']==amount
    return dict(variant=name,hash=d['sha256'],operations=n,extra=amount,
                conversion_including_increment=amount+14.5,total_arithmetic=audit['expected'],
                phase=phase,expected_score=score,google=g['score'],vqk=v['score'],
                verified_shots=M,margin=d['margin'])
def check_projection():
    path=arch/'rethink_rate/W12.npy'
    assert sha(path)=='7417673ad8d1abb86c39d3a6d0e32cda232df9c2d4b9b57c91e2de4c39fa8698'
    tab=np.load(path).astype(np.int64)
    base=tab.reshape(256,32).min(1)
    p=np.arange(-262144,262144,dtype=np.int64)
    l=p&63;t=p>>6;h=(p>>11)+128
    e=tab[t+4096]-base[h]
    assert np.array_equal(e,(e&15)+16*(((t&8191)==4096)|((t&8191)==4128)))
    local=2*l+3*e
    z=local&127;sig=local>>7
    s=((p>>6)&31)+sig
    j=s&31
    d=128*s+z+3*base[h]
    u=2*p+3*tab[t+4096]
    assert np.array_equal(d+(h-128)*4096,u)
    assert (d>=0).all() and (d<8192).all()
    # Both preimages of the increment share one threshold function.
    X=(h<<12)|(d&4095);Y=u&1048575
    assert np.count_nonzero(np.bincount(X))==np.count_nonzero(np.bincount(Y))==len(p)
    r=tab[h*32+j]-base[h]
    recovered=(z>>1)<(r+(r>>1)+32*((z^r)&1))
    assert np.array_equal(recovered,sig)
    assert np.array_equal((s>>5),sig&(j==0))
    reached=js(arch/'rethink_rate/bridge12.json')['check']['reached_P']
    return dict(codes=len(p),reachable=reached,collisions=0,local_carry_mismatch=0,
                max_delta=int(e.max()),table=sha(path))
def verify():
    allrows=[row(name) for name in ['integrated','after_div2','packed7','packed8','packed_late']]
    m=js(ROOT/'placements.json')
    for test,r in zip(m['points'][-3:],allrows[-3:]):
        assert test['extra']==r['extra']
    j,k=allrows[-2:];budget=58000/36-1283-14.5-j['phase']
    assert min(t['extra'] for t in m['points'][:-1])==j['extra']
    a=m['packed8_attribution']
    assert sum(a.values())==j['extra']
    control=js(base/'output/stages.json')
    assert sha(base/'output/invsqrt.kmb')==control['kmb_sha256']==js(base/'official_default.json')['circuit_sha256']
    assert js(base/'official_default.json')['status']=='PASS'
    assert abs(control['expected_score']-59791.83993347414)<1e-7
    return dict(control=control['expected_score'],control_sha256=control['kmb_sha256'],
                best_integrated=j['variant'],strict_remaining_budget=budget,additional_products=j['extra'],
                additional_vs_late=j['extra']-k['extra'],score_delta_vs_late=36*(j['extra']-k['extra']),
                factor_over_budget=j['extra']/budget,table_percent=100*a['table_operations']/j['extra'],
                attribution=a,projection=check_projection(),runs=allrows,
                verifier_sha256='ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a',
                kickmix_sha256='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e')
if __name__=='__main__':
    data=verify()
    print({k:v for k,v in data.items() if k not in ('projection','runs')},flush=True)
    (ROOT/'results.json').write_text(json.dumps(data,indent=2)+'\n')
