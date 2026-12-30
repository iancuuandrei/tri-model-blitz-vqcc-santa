# SPDX-License-Identifier: Apache-2.0
"""Independent closed control rebuild and proof check on published x subsets."""
from experiment import SRC,D,HERE,QHDL,sha,expected
from pathlib import Path
import tempfile,shutil,subprocess,sys,json,itertools
import numpy as np
sys.path.insert(0,str(QHDL))
import qhdl_bitsim as B
out=D/'output'
kmx=out/'invsqrt.kmx'
doc=json.loads((HERE/'cuts.json').read_text())
cubic=json.loads((HERE/'degree3.json').read_text())
cost=json.loads((out/'cost_proof.json').read_text())
assert sha(kmx)==doc['kmx_sha256']==cubic['kmx_sha256']==cost['kmx_sha256']
assert sha(out/'invsqrt.kmb')==cost['kmb_sha256']
with tempfile.TemporaryDirectory(dir=HERE) as tmp:
    path=Path(tmp)
    for f in [*SRC.glob('*.py'),*SRC.glob('vendor/*.py')]:
        copy=path/f.relative_to(SRC);copy.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,copy)
    (path/'tmp').mkdir()
    for check in ('build.py','ledger.py'):
        subprocess.run([sys.executable,'-B',check],cwd=path,check=True,stdout=subprocess.DEVNULL)
    assert sha(path/'output/invsqrt.kmb')==expected and sha(path/'output/invsqrt.kmx')==sha(SRC/'output/invsqrt.kmx')
    baseline=json.loads((path/'output/stages.json').read_text())
new=json.loads((out/'stages.json').read_text())
assert new['expected_score']==cost['analytical_score']
assert baseline['expected_score']-new['expected_score']==36
diff={a['stage']:[b['forward']-a['forward'],b['reverse']-a['reverse']] for a,b in zip(baseline['stages'],new['stages']) if a['expected']!=b['expected']}
assert diff=={'FOLD_K':[-1,0]}
ops,_,xq=B.parse_kmx(kmx)
# Replay only the x values in the parity certificates. Use a separate parity
# calculation on each truth-set mask, independent of the interpolation search.
checks=[]
for name,ys in doc['tests'].items():
    for label,info in ys.items():
        for deg in (1,2):
            c=info.get('no_degree_'+str(deg))
            if c:checks.append((name,label,deg,c))
for name,c in cubic['no_cubic'].items():
    for label in ('R','J'):checks.append((name,label,3,c[label]))
xs=np.array(sorted({x for _,_,_,rows in checks for x in rows}|set(range(1,64))),dtype=np.int64)
assert 1<=xs.min() and xs.max()<=3133452
s=B.BitSim(ops,rows=xs,num_qubits=36,x_qubits=xq,outcome='zero')
counts={str(d):0 for d in (1,2,3)}
qtypes={'R':lambda x:x<=15,'J':lambda x:4<=x<=15}
def snap(i,s):
    for name,label,d,rows in checks:
        if doc['cuts'][name]!=i:continue
        assert sum(qtypes[label](r) for r in rows)%2==1 and len(rows)%2==0
        mask=B.pack_bits(np.isin(xs,rows))
        skip={35} if name in ('ROOT_in','CENTRE_in','DIV1_in','FOLD_in') else set()
        cols=[int.from_bytes((w&mask).tobytes(),'little') for j,w in enumerate(s.q) if j not in skip]
        for j,w in enumerate(cols):
            assert not w.bit_count()%2
            if d>1:
                for k,v in enumerate(cols[:j]):
                    assert not (w&v).bit_count()%2
                    if d>2: assert all(not (w&v&t).bit_count()%2 for t in cols[:k])
        counts[str(d)]+=1
    if i==doc['cuts']['FOLD_in']:
        c=doc['tests']['FOLD_in']['R']['one_product_if_x_le_63']
        def form(m):
            ans=s.valid.copy() if m&1 else np.zeros_like(s.valid)
            for k,q in enumerate(s.q):
                if k!=35 and m>>(1+k)&1:ans^=q
            return ans
        r=s.q[29]&(form(c['l'])^(form(c['a'])&form(c['b'])))
        assert np.array_equal(r,B.pack_bits(xs<=15))
s.run(snaps=sorted(set(doc['cuts'][name] for name,_,_,_ in checks)),on_snap=snap)
assert s.x_restored() and s.scratch_clean() and sum(counts.values())==len(checks)
r=dict(rebuilt_key13=expected,candidate=cost['kmb_sha256'],baseline=baseline['expected_score'],candidate_score=new['expected_score'],product_changes_forward_reverse=diff,verified_parities_by_degree=counts,witness_rows=len(xs),fold_R_two_products=True)
print(r)
(HERE/'control.json').write_text(json.dumps(r,indent=2)+'\n')
