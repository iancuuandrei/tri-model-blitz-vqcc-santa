# SPDX-License-Identifier: Apache-2.0
"""Cost controls for the J=15 premise and the uncompressed 28/63/24 first batch."""
from full92 import *
from receipt92 import sources
from codes92 import gauge,om
def main():
    c2=HERE.parent/'chem_v4_council/council_02/c2_cleansheet_loader_fable'
    prior=json.loads((c2/'receipt.json').read_text())
    out=dict(reference=digest(c2/'receipt.json'),solver=digest(c2/'check.py'),A1={})
    for k,data in prior['gate_level'].items():
        if not k.startswith('A1_J15_'):continue
        L=int(k.split('_')[2][1:])
        assert data['num_qubits']<=128 and data['static_ccx_per_circuit']==[205 if L==7 else 332]*5
        out['A1'][str(2**L)]=dict(source=k,imported=True,standalone_replay=data,resource=prior['cost_model'][k])
    assert len(out['A1'])==2
    path=sources()[24][1]
    with np.load(path) as z:
        q=om.replant(z['angle_words'],z['tree_edges'],gauge(1840))
    x=np.zeros_like(q[:,:5]);y=q[:,:5]
    ops,r=general(x,y)
    f=HERE/'B0_28_general.json.gz'
    f.write_bytes(gzip.compress(json.dumps(dict(k=0,ops=ops),separators=(',',':')).encode(),mtime=0))
    assert n26.replay(json.loads(gzip.decompress(f.read_bytes()))['ops'],n26.fixture(pack(x),pack(y)))[0]=='ok'
    r.update(archive=digest(path),trace_sha256=digest(f),scope='B0 on #60 in M16 gauge, feasible construction only')
    out.update(leader28=r,process=cpu_info())
    savejson(HERE/'control26.json',out)
    print(r['ccx'],r['nq'],cpu_info())
if __name__=='__main__':main()
