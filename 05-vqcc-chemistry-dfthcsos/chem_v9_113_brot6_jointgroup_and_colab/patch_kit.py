# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
w=Path('colab_v9_sub200m')
def edit(name,old,new):
    p=w/(name+'.py')
    z=p.read_text()
    if old not in z:assert new in z;return
    p.write_text(z.replace(old,new),newline='\n')
edit('discrete',"""            signed=(trial+64).remainder(128)-64
            old=(self.q+64).remainder(128)-64
            trial=t.where(self.forbid[:,None],old[:,None],signed.clamp(-32,31))""","""            mid=getattr(self,'mid',t.zeros_like(self.q))[:,None]
            signed=(trial-mid+64).remainder(128)-64
            trial=t.where(self.forbid[:,None],self.q[:,None],mid+signed.clamp(-32,31))""")
edit('coupled','illegal=(q[j,col].astype(int)+turn+64)%128-64',"""mid=64*(((q[j,col]>>5)^(q[j,col]>>6))&1).astype(int)
                illegal=(q[j,col].astype(int)+turn-mid+64)%128-64""")
edit('coupled','                trial=(trial%128).astype("u1")','''                trial=(trial%128).astype("u1")
                if protected is not None:
                    if not np.array_equal(trial[protected],q[j,protected]):continue
                    if np.any((((trial>>5)^(trial>>6)^(q[j]>>5)^(q[j]>>6))&1)):continue''')
edit('turbo','    if a.edges:e=tree(a.edges)','''    if a.edges:e=tree(a.edges)''')
edit('turbo',"""    # #105's rank-one tilt""","""    cached=prefix/'tree.npy'
    if cached.exists():
        e=tree(cached)
    else:
        tmp=prefix/'tree.partial.npy'
        np.save(tmp,e);tmp.replace(cached)
    # #105's rank-one tilt""")
edit('turbo',"""    if a.edges:e=tree(a.edges)
    else:_,_,e=choose""","""    if (prefix/'tree.npy').exists():e=tree(prefix/'tree.npy')
    elif a.edges:e=tree(a.edges)
    else:_,_,e=choose""")
edit('turbo',"""    if (prefix/'metrics.json').exists():""","""    if (prefix/'metrics.json').exists() and (prefix/('continuous.npz' if a.mode=='continuous' else 'candidate.npz')).exists():""")
edit('lm_engine',"    t.backends.cuda.matmul.allow_tf32=os.getenv('TITAN_TF32','0')=='1'","""    t.backends.cuda.matmul.allow_tf32=os.getenv('TITAN_TF32','0')=='1'""")
edit('common',"""    with np.load(ROOT/'checkpoints/100.npz') as z:
        f={k:z[k] for k in ('Hsym_lower','H1_I')}""","""    f=ref.load_fixed_shifts()""")
edit('fine4','        theta=model.theta.cpu().numpy().reshape(-1,k)','        theta=model.theta.detach().cpu().numpy().reshape(-1,k)')
edit('fine4','        weights=model.w.cpu().numpy()','        weights=model.w.detach().cpu().numpy()')
edit('fine4','    return words,model.u.cpu().numpy(),model.w.cpu().numpy(),history','    return words,model.u.detach().cpu().numpy(),model.w.detach().cpu().numpy(),history')
for p in w.glob('*.py'):
    compile(p.read_text(),str(p),'exec')

