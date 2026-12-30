# SPDX-License-Identifier: Apache-2.0
"""Astra 101. Authenticate both cold starts. Seed only from the solver arrays."""
from receipt92 import *
from evaluate95 import evaluate
from import101 import A,B,index
SEEDS={10:'20ea17dec5cb50d8a8042a05e1dd90b448f95474e0f738ea46c5d5ddfcf1970d',9:'c83435f23a0f2e16ce5e11d71b9d1c79b2606736e900b066fd0569e5710eab28'}
TREE='4fe044f07892fb057d0e0cb56d32e12b60e1d8aa72189f561ae180967bc1aa00'
SCHEMA='d6535ed06ebc822938a92122c7aa9f9b9497d32f3acbba012529545144f8bcc6'
def main():
    checkenv()
    assert digest(HERE.parent/'chem_v4_council/DISCOVERY_ARCHIVE/SCHEMA.json')==SCHEMA
    dest=HERE/'runs';dest.mkdir(exist_ok=True)
    for r,c,d,path,report,n,err in [(10,43,A,'runs/B/continuous/phase5','runs/B/continuous/report.json',62000,12.930814939489956),(9,48,B,'runs/depth9/k137','runs/depth9/k137/cpu.json',137000,12.961047867727984)]:
        idx=index(d)
        src=d/path
        assert digest(d/report)==idx[report]
        meta=json.loads((d/report).read_text())
        assert digest(src/'state.json')==idx[path+'/state.json']==SEEDS[r]==meta.get('state_sha256',meta.get('sha256'))
        assert abs(meta.get('gap_corrected',meta)['e_c_mHa']-err)<1e-10
        z=states.read(src)
        assert set(z)=={'u','w','edges','tie'} and z['w'].shape==(r,127,c)
        for k in z:assert digest(src/(k+'.npy'))==idx[path+'/'+k+'.npy']
        p=dest/('start'+str(r))
        if not p.exists(): assert states.save(p,**z)==SEEDS[r]
        assert digest(p/'state.json')==SEEDS[r] and all(np.array_equal(v,states.read(p)[k]) for k,v in z.items())
        savejson(p/'run.json',dict(folder=p.name,source=str(src.relative_to(HERE.parent)),report_sha256=idx[report],steps=n,state_sha256=SEEDS[r],shape=list(z['w'].shape),seed=42,beta='source',expected_mHa=err))
        print(r,SEEDS[r],flush=True)
    name='runs/B/endgame_cureR/candidates/augmented4/candidate.npz'
    assert digest(A/name)==TREE==index(A)[name]
    with np.load(A/name,allow_pickle=False) as z:e=z['tree_edges'].copy()
    assert np.array_equal(e,states.read(A/'runs/B/alignrefined/output')['edges'])
    np.save(dest/'archived10.npy',e,allow_pickle=False)
    assert digest(dest/'archived10.npy')==index(A)['runs/B/alignrefined/output/edges.npy']==index(A)['runs/B/cureR/tree_edges.npy']
    assert not (HERE/'fci_cache').exists()
    inputs=load()[0]
    raw=Raw();raw.dual()
    for r in (10,9):
        p=dest/('start'+str(r))
        evaluate(p,raw,inputs)
        rec=json.loads((p/'cpu.json').read_text())
        assert abs(rec['expected_mHa']-rec['e_c_mHa'])<1e-7
        assert (rec['resources']['Q'],rec['resources']['T_nl'])==(405,{10:6641,9:6658}[r])
    savejson(HERE/'preflight.json',dict(pins=PINS,states=SEEDS,tree_file=TREE,tree_edges=digest(dest/'archived10.npy'),schema=SCHEMA,cache=digest(HERE/'fci_cache/receipt.json'),process=cpu_info()))
if __name__=='__main__':main()

