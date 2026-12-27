"""Record only of allowed source files. Not used in numerical training."""
from pathlib import Path
import hashlib,json,os,zipfile
def sha(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
here=Path(__file__).parent.resolve()
site=here.parent
official=Path(os.environ['DFTHCSOS'])
a=site/'chem_astra_fadeshrink_sa10_sub225m'
b=site/'chem_astra_gl11_dontcare_fullxor'
c=site/'chem_wave6_opus55_sos_physics'
out=dict(numerical={p.name:sha(p) for p in (official/'FeMoCo76o113e.fcidump',official/'FeMoCo76o113e.fixed_shifts.npz')},
         verifier={f:sha(official/f) for f in ('verify.py','scoreinfra/reference.py','scoreinfra/dfthc_math.py','scoreinfra/costs_prepare.py')},
         documentation={f.parent.name+'/'+f.name:sha(f) for f in (a/'METHOD.md',c/'PHYSICS_ANALYSIS.md',b/'METHOD.md',b/'README.md')},
         train_source={f:sha(a/f) for f in 'angles.py density.py dual.py evaluate.py finishfit.py fit.py fresh.py gate.py initialize.py one.cc onebody.py partition_bound.py qat.py quantize.py rank.py regular.py shrink.py raw.py'.split()},
         loader_source_archive_sha256=sha(b/'source.zip'))
with zipfile.ZipFile(b/'source.zip') as archive:
    out['loader_source']={p.name:hashlib.sha256(archive.read(p.name)).hexdigest() for p in (here/'loader').iterdir() if p.name in archive.namelist() and p.suffix in ('.cc','.inc','.py','.sh','.sha256')}
out['external_numerical_inputs']=list(out['numerical'])
out['external_plans']=[]
out['external_checkpoints']=[]
(here/'inputs.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
print(out['numerical'],out['verifier'],flush=True)
