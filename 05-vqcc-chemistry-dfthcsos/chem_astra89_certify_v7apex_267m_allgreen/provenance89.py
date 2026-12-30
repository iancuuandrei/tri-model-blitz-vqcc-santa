# SPDX-License-Identifier: Apache-2.0
"""Pin the external read-only source material separately from the build kit."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
s=root.parent
a=s/'chem_astra_v7apex_rtx5050_allgreen'
b=s/'chem_astra84_compiler_gap_cracker'
c=s/'chem_astra86_certify_f10_274m_allgreen'
d=s/'chem_astra88_physics_shape_tree_lab'
v=s.parent/'data/official/verifiers/dfthcsos'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def recorded(folder,items):return {n:sha(folder/n) for n in items}
def capture():
    rec={'origins':{k:str(v) for k,v in zip(['Astra83','Astra84','Astra86','Astra88','Google'],[a,b,c,d,v])}}
    tables={'A':'submission_best_v7','B':'runs/D/sweep8/candidates/c0x1/candidate'}
    for k,path in tables.items():
        tab=rec[k]=dict(path=path,sha256=recorded(a,[path+e for e in ['.npz','.official.json','.widths.json','.emitted_ccx.json']]))
        for ext in ['.npz','.official.json','.widths.json']:
            assert sha(root/'inputs'/(k+ext))==tab['sha256'][path+ext]
        chk=load(a/(path+'.official.json')); orig=load(a/(path+'.emitted_ccx.json'))
        assert chk['archive_sha256']==orig['archive_sha256']==sha(a/(path+'.npz'))
        assert chk['post_sha256']==orig['post_sha256'] and chk['gate'] and chk['mixed_at_M16']==[0]*5
        tab.update(post_sign_sha256=chk['post_sha256'],chemistry=chk['post_sign'],raw_ccx=orig['ccx_pass'],
                   prior_modeled_score=orig['model_score'],prior_loader_ccx=[e['ccx'] for e in orig['loaders']])
    rec['Astra83']=recorded(a,['NOTICE','LICENSE','REPRODUCE.md','orientation.py','assemble83.py','source.zip'])
    rec['Astra84']=recorded(b,['join84.py','delay84.py','banks84.py','rank84.cpp','COMPILER_GAP_DOSSIER.md'])
    rec['Astra86']=recorded(c,['release/best.zip','source.zip','verify_logs/summary.json','src/LICENSE']+
        ['src/'+n for n in ('leader.cpp','leader.py','planes.cpp','kmb77.py','table.py','follower.py','build.py','emit.py','clean_rebuild.py','run_wsl_certify86.sh','audit_zip86.py','runtime86.py')])
    rec['Astra88']=recorded(d,['copy88.py','lambda88.py'])
    rec['Google']=recorded(v,['verify.py','__init__.py','FeMoCo76o113e.fixed_shifts.npz','FeMoCo76o113e.fcidump']+
        [p.relative_to(v).as_posix() for p in (v/'scoreinfra').glob('*.py')])
    assert rec['Google']['verify.py']=='0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'
    for k in ('A','B'):
        chk=load(root/'inputs'/(k+'.official.json'))['input_sha256']
        for field,n in (('FCIDUMP','FeMoCo76o113e.fcidump'),('shifts','FeMoCo76o113e.fixed_shifts.npz'),('checker','scoreinfra/dfthc_math.py'),('reference','scoreinfra/reference.py')):
            assert chk[field]==rec['Google'][n]
    prior=load(c/'verify_logs/summary.json')
    assert prior['status']=='PASS' and prior['official_passes']==3 and prior['score']==274279553.9219718
    assert prior['sha256']['best']==rec['Astra86']['release/best.zip']
    rec['reference_score']=prior['score']
    rec['license']=sha(root/'src/LICENSE')
    assert rec['license']==rec['Astra86']['src/LICENSE']=='cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30'
    return rec
if __name__=="__main__":
    rec=capture()
    out=root/'verify_logs/provenance.json'
    if out.exists():assert load(out)==rec
    else:out.write_text(json.dumps(rec,indent=2,sort_keys=True)+'\n','utf8',newline='\n')
    print('Origins verified',rec['A']['raw_ccx'],rec['B']['raw_ccx'],rec['reference_score'])

