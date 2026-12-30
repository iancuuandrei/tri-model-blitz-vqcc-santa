# SPDX-License-Identifier: Apache-2.0
"""Build a readable single-file Linux/Windows driver from the exact tested solver."""
import ast,json,re
from pathlib import Path
def read(p):return Path(p).read_text(encoding='utf-8-sig')
def extract(p,names,methods=None):
    raw=read(p+'.py')
    out=['\n# Adapted from '+p+'.py, Apache-2.0']
    for node in ast.parse(raw).body:
        if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in names.split():
            if methods and node.name in methods:
                stop=max(f.end_lineno for f in node.body if isinstance(f,ast.FunctionDef) and f.name in methods[node.name].split())
                out.append('\n'.join(raw.splitlines()[node.lineno-1:stop]))
            else:out.append(ast.get_source_segment(raw,node))
    return '\n'.join(out)+'\n'
head=read('portable_start.txt').replace("cli.add_argument('--seeds'","cli.add_argument('--matrix-dir',type=Path,help='Override read-only matrix and context folder')\ncli.add_argument('--seeds'").replace('DATA=KIT','DATA=args.matrix_dir.resolve() if args.matrix_dir else KIT')
text=head+extract('common','save log full pack density fixed')+extract('device','sample guard')
text+=extract('chemistry','normalized tr align tensor rotate Chemistry covariance')
text=text[:text.index("        pins=json.loads")]+'''        with np.load(DATA/'context.npz') as z:
'''+text[text.index('            self.base,self.d'):]
a=read('native.py')
a=a[a.index('# Copyright'):].replace('self.rtc=ct.CDLL("libnvrtc.so.12")','''major=t.version.cuda.split('.')[0]
            paths=[f'libnvrtc.so.{major}','libnvrtc.so']
            for root in (lib.parent.parent/'nvidia/cuda_nvrtc/lib',lib.parent.parent/'nvidia/cu13/lib',Path('/usr/local/cuda/lib64')):
                paths.extend(map(str,root.glob('libnvrtc.so*')))
            for path in paths:
                try:
                    self.rtc=ct.CDLL(path)
                    break
                except OSError:pass
            else:raise RuntimeError('Missing NVRTC')''')
text+=a+'\n'+read('kernels.py').split("ptr=ct.c_void_p")[0]+'''
class Kernels:
    def __init__(self):
        self.launch=Native(code,['diff','adj'])
    def __call__(self,name,u,x,index,out):
        grid,block=((12,u.numel()//76),(256,1)) if name=='diff' else ((10,u.numel()//76),(32,8))
        self.launch(name,grid,block,u.contiguous(),x.contiguous(),index.contiguous(),out)
        return out
'''
text+=extract('lm_engine','gpu cpu unit tangent stats flush Problem LM',{'Problem':'error','LM':'state'}).replace("ROOT.parent/'chem_v9_106_gpu_v9_locking_strike'/'M.npy'","DATA/'M.npy'").replace('self.checkpoint.mkdir(exist_ok=True)','self.checkpoint.mkdir(exist_ok=True,parents=True)')
text+=extract('continuation','History')+extract('shared_residue','validate chart')+extract('schur_fast','schur_torch')+extract('topology','angles basis stiffness')
text+=extract('v9_lock','Chart StageLM Lock')
text+=extract('ranks','gf2 audit').replace('def audit(','def rank_audit(')
text+='\n# Copyright 2026 V2-APEX contributors. Adapted from coupled.py.\n'
def rename(s):
    return re.sub(r'\b(unpack|unit|summary|matched|gap_retract|chart_gradient|decode|splitmass|polish_one|store)\(',r'co_\1(',s)
text+=rename(extract('coupled','unpack unit summary matched gap_retract chart_gradient decode splitmass polish_one store')).replace('>=AIM:', '>=3.91491205:').replace('(AIM-rest)','(3.91491205-rest)').replace('z/SC','z/SCALE')
s=extract('absorb','cols decode snap words locked hamiltonian fit_one source init dense relax audit persist load wave')
s=s[:s.index('    file=ROOT')]+'''    file,u,w,o=read_seed(SEED)
    e=np.array('''+str(json.loads(read('inputs/tree24_0.tree.json'))['edges'])+''')
'''+s[s.index('    H=hamiltonian(p,u,w,o)'):]
s=s.replace('co.','co_').replace('sr.','').replace('ranks.audit','rank_audit').replace('        import projection\n','').replace('projection.project','project')
s=s.replace('relax(p,job,32,128)','relax(p,job,2,8) if args.smoke else relax(p,job,32,128)')
s=s.replace('job.solve(100 if steps==32 else 30)','job.solve(2 if args.smoke else 100 if steps==32 else 30)').replace('job.solve(64 if steps==32 else 24)','job.solve(2 if args.smoke else 64 if steps==32 else 24)')
text+=s
text+="\nPROJECTION_CUDA=r'''\n"+read('project.cu')+"'''\n"
text+=extract('trellis','compiled i32 rngs kernel lane solve eliminate quads terminal close_even').replace("Path('project.cu').read_text(encoding='utf-8-sig')","PROJECTION_CUDA")
text+=extract('projection','draw costs project').replace('ranks.gf2','gf2').replace('co.','co_')
text+=extract('deeper','anchor').replace('co.','co_').replace('5,n,78','5,n,4 if args.smoke else 78').replace('job.solve(48)','job.solve(2 if args.smoke else 48)').replace('relax(p,job,26,144)','relax(p,job,2,8) if args.smoke else relax(p,job,26,144)')
text+=extract('guard126','build_Y_flat validate_tree decode_words pack_sym unpack_sym pack_proj rotate_copies_cpu')
text+=extract('exp3_h2i_onebody_snap','solve_2const_qp H2ISnapProblem',{'H2ISnapProblem':'jacobian_and_grads'})
text+=extract('exp3b_exact_manifold_h2i','project_onto_gap_manifold optimize_on_gap_manifold')
text+=extract('endgame','finish_chain').replace('co.','co_')
text+=read('portable_end.txt')
out=Path('job_04_followers_first_a100.py')
compile(text,str(out),'exec')
out.write_text(text,encoding='utf8')
print(len(text),len(text.splitlines()))

