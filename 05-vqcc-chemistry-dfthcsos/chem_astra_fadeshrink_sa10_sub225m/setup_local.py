# SPDX-License-Identifier: Apache-2.0
"""Import benchmark code only, with local-only IO. No released fitted factors or circuits."""
from pathlib import Path
import shutil,re,zipfile,hashlib
n=Path('../chem_neon_fullxor_cotrain')
a=Path('../chem_astra_blitz_gpu_newbasin')
for f in ['fade_shrink_gpu.py','fade_shrink_turbo.py','boost_c48_gpu.py','polish_9_127_45.py','angle_lbfgs_round.py','shrink_branches.py','fullxor_compiler.py','fast_gf16.cpp','cotrain_femoco_sota.py']:
    t=(n/f).read_text('utf8')
    t=re.sub('STRIKE_DIR = .*','STRIKE_DIR = Path(__file__).resolve().parent',t)
    t=re.sub('if Path\\("/mnt/d/tri-model-blitz/.*?VERIFIERS_ROOT = .*?\\n','BASE_DIR = Path(__file__).resolve().parents[2]\nVERIFIERS_ROOT = Path(os.environ.get("DFTHCSOS", BASE_DIR/"data/official/verifiers/dfthcsos")).resolve().parent\n',t,flags=re.S)
    if f=='cotrain_femoco_sota.py':
        t=t[:t.index('SAMPLE_NPZ =')] + t[t.index('STRIKE_DIR ='):]
        t=t[:t.index('def load_femoco_ctx()')] + '''def load_femoco_ctx():
    from clean import context
    return context()


''' + t[t.index('def exact_error2'):]
    t=t.replace('os.environ[_k] = "3"','os.environ[_k] = "2"').replace('torch.set_num_threads(3)','torch.set_num_threads(2)')
    Path(f).write_text(t,'utf8')
for f in ['raw.py','one.cc','onebody.py','angles.py','evaluate.py','dual.py','LICENSE','NOTICE']:
    shutil.copyfile(a/f,f)
for folder,path,files in [('strict','../chem_astra_break_251m_fullxor/strict-source.zip',['solve143.py','solve38.py','emit.py','README.md']),('qrom','../chem_neon_qromplan_sub243m/source.zip',['src/fast_meet.cc','src/cuts_fast.cc'])]:
    with zipfile.ZipFile(path) as z:
        for name in files: z.extract(name,folder)
print('setup finished')
