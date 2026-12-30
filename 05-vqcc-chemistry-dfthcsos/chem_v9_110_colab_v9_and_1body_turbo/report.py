# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import json,sys,numpy as np
from common import sha
from lambda_floor_polish import context,read,pack,factors,ROOT
from tighten import score
from guard import peak
def get(path):return json.loads(Path(path).read_text())
official=get('official.json');tangent=get('tangent.json')
one=get('one.json');neg=get('negative.json');bounds=get('tight.json')
deep={p.stem:get(p)['replay'] for p in Path('deep').glob('*.json')}
shapes={'100':'11/127/37','60':'28/63/24','15_95_29':'15/95/29','24_63_24':'24/63/24'}
names=list(shapes)
pr={'100':'#100','60':'#60','15_95_29':'15/95/29','24_63_24':'24/63/24'}
A='colab_v9_turbo.tar.gz';B='FeMoCo_V9_TITAN_Colab.ipynb'
archive={s.split()[1]:s.split()[0] for s in Path('SHA256SUMS.txt').read_text().splitlines()}
for path,digest in archive.items():assert sha(path)==digest
assert archive[A] in Path(B).read_text()
assert len(deep)==6
for key,r in deep.items():assert sha('deep/'+key+'.npz')==r['sha256']
base,g0=context()
floor={}
wins=0
for name in shapes:
    fn=name+'.npz'
    _,u,w,o,_=read(ROOT/'checkpoints'/fn)
    d=np.load('polish/'+name+'_scale.npy')
    b=score(factors(u,w),pack(base),g0,d,bounds[name]['k'])
    assert abs(b['lambda_lower']-bounds[name]['lambda_lower'])<1e-10
    bounds[name]['witness']='polish/'+name+'_scale.npy'
    bounds[name]['witness_sha256']=sha(bounds[name]['witness'])
    rec=official[name]
    assert sha(ROOT/'checkpoints'/fn)==rec['before']['sha256']
    assert sha('polish/'+fn)==rec['after']['sha256']
    best=tangent.get(name,rec['after'])
    loc=('tangent/' if name in tangent else 'polish/')+fn
    assert sha(loc)==best['sha256']
    assert abs(rec['before']['error_2']-best['error_2'])<1e-10
    assert best['lambda_eff']>=b['lambda_lower'] and best['lambda_eff']<rec['before']['lambda_eff']
    floor[name]=dict(before=rec['before'],after=best,intermediate=rec['after'],decrease=rec['before']['lambda_eff']-best['lambda_eff'],
                     best_path=loc,gram_delta=get('polish/'+name+'.json')['max_gram_delta'])
    m=one[name]['matched']
    assert len(m)==24
    for key,row in m.items():
        assert sha('sweep/'+name+'_'+key+'.npz')==row['sha256']
        assert row['nonzero_masked_xor']==row['carrier_errors']==0 and row['relations']==int(key.split('_')[-1])
        if key.startswith('joint'):
            assert row['rotated_pairs']>0
            wins+=int(row['e1_mHa']<m[key.replace('joint','fixed')]['e1_mHa'])
    assert sha('sweep/negative_'+fn)==neg[name]['sha256']
rss=max([int(z.split()[0]) for z in Path('rss.log').read_text().splitlines()]+[peak()])
data=dict(license='Apache-2.0',shapes=shapes,peak_process_bytes=rss,cuda_visible_devices='',omp_threads=1,
    chemistry_replay='Unmodified dfthc_math.py using #105 unpacked integrals, not a fresh FCIDUMP parse',
    official_sha256='ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8',
    floor=floor,fixed_covariance_lower=bounds,one_body=one,joint_wins_of_48=wins,
    deep_one_body=deep,negative_full_snaps=neg,archive=archive,tests=get('test_cpu.json'),
    verified_cuda=False,verified_linux_build=False,submission=False,uploads=0)
Path('results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
lines=[]
add=lines.append
add("""<!-- SPDX-License-Identifier: Apache-2.0 -->
# V9-TITAN #110 · FeMoCo76o113e

**No 40–60 relation pass.** The strongest 40-relation trial reached 23.286108 mHa on #60, above 19.5. At 20 relations #100 reached 18.850405 mHa mod 2 and #60 reached 18.917054 mHa mixed. Neither met the 46.88 normalization target. New physical tables obtained by direct two-body snapping all failed. No new score or loader certification follows.

**The proposed 46.83–46.86 range falls below all four numerical lower bounds when directions and per-group covariance are held fixed.** For #60 and the two #105 inputs even 46.88 is below the bound. A search at that target must change the two-body fit on those three. The bound leaves 46.88 open on #100.

## FP64 floor polish

Each row uses the unmodified official angle or vector evaluator. The endpoint files preserve the original angle words on #100 and #60. The other two inputs retain their continuous directions and use the exact one-body eigenvectors at replay. The intermediate column precedes optional active-gap descent. e₁ and e₂ are in mHa.

| Input | λ_eff before | Intermediate | λ_eff after | Reduction | e₁ after | e₂ after | Lower bound |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for name in names:
    f=floor[name];z=f['after']
    add(f"| [{pr[name]}]({f['best_path']}) | {f['before']['lambda_eff']:.12f} | {f['intermediate']['lambda_eff']:.12f} | {z['lambda_eff']:.12f} | {f['decrease']:.12f} | {1000*z['error_1']:.9f} | {1000*z['error_2']:.9f} | {bounds[name]['lambda_lower']:.9f} |")
add("""
#60 spends one-body slack from 12.805340 to 19.452243 mHa. #100 started at 19.961023 and ends at 19.955515, still above the stricter 19.5 research target. The two #105 endpoints use native offsets. For physical tables the stored H2_I equals the native offset plus the weight sum over B. Do not mix these conventions.

The standalone tool uses independent orthogonal Cayley updates in each copy space. It smooths absolute values only during search and retains lower exact block costs. FP64 L-BFGS-B then varies each native offset within ±0.035 of its phase origin. A rematched trial must preserve the gap and one-body guard. For the physical tables, a final optional projected descent follows the active gap surface. The two-body error is invariant to rounding precision because the per-group W W-transpose is invariant.

### Numerical witness for the normalization limit

Write Y for the stack of packed two-body factors, o for native offsets, H = base − unpack(Yᵀo), g₀ = −559.1324731485038, f = 3.914898 and g = E_gap ≥ f. Each column's sum of absolute weights plus the absolute shifted identity coefficient is at least |o| by the triangle inequality. Hence Λ₂ ≥ ‖o‖²/4. The official gap identity implies

    λ_eff² ≥ g (−g₀ + 2 Tr H₊).

For any k in (0, −g₀/(2f)] choose a symmetric witness D with spectrum in [−1/k, 2]. The positive and negative spectral parts give Tr H₊ + 2k Tr H₋ ≥ −k ⟨D,H⟩, where H₋ is the positive part of −H. Completing the square in the offsets gives

    Tr H₊ + k(g − f) ≥ L = k (g₀ − f − ⟨D,base⟩ − ‖Y pack(D)‖²/2).

Since Tr H₊ ≥ max(0,L−k(g−f)), the lower envelope for λ_eff² is concave up to g = f + L/k and increasing thereafter for L positive. The stated range of k makes the endpoint at f the smaller one. Thus λ_eff ≥ √[f (−g₀ + 2 max(0,L))]. The bound holds across orthogonal copy rotations because they leave the squared norm in L unchanged. It does not assume a converged optimizer. FP64 witnesses in polish/*_scale.npy were checked against the original inputs by tighten.score. This is floating-point evidence with spectral margins around 1e−10, without interval arithmetic. The argument does not constrain a new fit with altered covariance or directions.

## Joint search and matched controls

Each cell pair reports e₁ in mHa and λ_eff on fixed two-body directions. The matched control follows #104's one-body suffix reordering on the supplied topology. For the two continuous checkpoints there is no archived #104 result, so the control uses #100's topology. Both arms use the same polished intermediate factors, 38 annealing rounds per temperature, the same address carriers, the same rematched packed offset descent and paired seeds. The joint arm changes both topology and near-degenerate initialization. Its results cannot isolate the two effects.

Reverse merges use one-body energy, a lane residue cost and a weighted two-body incoming-amplitude approximation. Candidate orders include a legal topological suffix ordering. The comparison uses normalized proxy weight α = 0.22 on two-body loss. Disjoint same-sign eigenpairs within 0.012 Ha receive rotations on a 31-point grid, followed by exact overlap rematching. The full negative controls use Schur pricing. Each profile is right-aligned in groups of five. Pure mod 2 uses k/5 one-bit transitions. Mixed uses floor(k/20) two-bit transitions and fills the remaining bit budget with one-bit transitions. The 70 mixed profile therefore has eight one-bit and three two-bit transitions.
""")
add(f"The joint arm lowered e₁ in {wins} of 48 matched trials. No matched trial met both targets. The more expensive runs below are kept separate.")
for name in names:
    add(f"\n### {pr[name]} · {shapes[name]}\n\n| Relations | Profile | Fixed e₁ | Fixed λ_eff | Joint e₁ | Joint λ_eff |\n|---:|---|---:|---:|---:|---:|")
    m=one[name]['matched']
    for k in range(20,71,10):
        for p in ['mod2','mixed']:
            f=m[f'fixed_{p}_{k}'];j=m[f'joint_{p}_{k}']
            add(f"| {k} | {p} | {f['e1_mHa']:.9f} | {f['lambda_eff']:.9f} | {j['e1_mHa']:.9f} | {j['lambda_eff']:.9f} |")
add("""
## Longer joint runs and direct historical comparison

These reruns use 240 annealing rounds per temperature on the same joint trees. Archived #104 controls used 195, earlier-stage warm starts, their original factors and the original offset solver. A dash means no identical archived profile. The historical 70 trial was pure mod 4, distinct from both new 70 profiles.

| Input | Relations | Profile | #104 e₁ | #104 λ_eff | Joint e₁ | Joint λ_eff |
|---|---:|---|---:|---:|---:|---:|""")
for key,r in sorted(deep.items()):
    name,_,p,k=key.split('_')
    old=one[name]['historical'].get(k) if p=='mod2' else None
    cmp=f"{old['e1_mHa']:.9f} | {old['lambda_eff']:.9f}" if old else '— | —'
    add(f"| [{pr[name]}](deep/{key}.npz) | {k} | {p} | {cmp} | {r['e1_mHa']:.9f} | {r['lambda_eff']:.9f} |")
for name in ['100','60']:
    old=one[name]['historical']['70']
    add(f"| {pr[name]} | 70 | mod4 | {old['e1_mHa']:.9f} | {old['lambda_eff']:.9f} | — | — |")
add("""
## Full physical negative controls

The matched joint mod-2 40 trees were used on every row. Exact Schur diagonals priced a direct two-body snap. No subsequent LM or weight refit was performed. All masked XORs and carrier checks passed. The unmodified angle evaluator found the following chemistry failures.

| Input | e₁ mHa | e₂ mHa | λ_eff |
|---|---:|---:|---:|""")
for name in names:
    n=neg[name]
    add(f"| {pr[name]} | {1000*n['error_1']:.6f} | {1000*n['error_2']:.6f} | {n['lambda_eff']:.9f} |")
add(f"""
## Validation and release

* The official [math source](../../data/official/verifiers/dfthcsos/scoreinfra/dfthc_math.py) was read unchanged. Its SHA-256 is `{data['official_sha256']}`. The replay reconstructs reference arrays by reversing #105's packing and shift and rebuilding the one-body contraction from context. It uses 113 electrons and upper energy −22140.27335. This is a replay from the pinned numeric inputs, without a fresh FCIDUMP parse. The one-body sweeps use official reconstruction, assignment, λ₂ and Decimal effective normalization functions. The endpoint and negative-control replays use the full official evaluator.
* Peak measured Python process working set was **{rss:,} bytes** including resident mapped pages, below 280,000,000. The local process guard applies a 159,000,000-byte working-set maximum with page rounding. One thread, CUDA hidden. No WSL, Kaggle or Drive operations. The large scratch TEI mapping is regenerable.
* [CPU checks](test_cpu.json) cover six- and seven-bit native moves, actual Schur B values 63, 95, 127, the portable projector adjoint, StageLM, masked L-BFGS, four miniature stages and restart. Maximum relative Schur difference is {max(data['tests']['torch']['schur_relative'].values()):.3g}. The Windows native build was exercised. The Linux g++ recipe was shell-checked. No A100/H100 run, Linux shared-library execution, throughput claim or full-scale lock result is available.
* [Archive]({A}) · [Notebook]({B}) · [Checksums](SHA256SUMS.txt) · [Instructions](colab_v9_turbo/README.md) · [Full data](results.json). All 31 archive members were streamed back and hash-checked. Python source and notebook code cells were parsed. Archive SHA-256 is `{archive[A]}`.
* Run the notebook with its archive on a CUDA runtime or use the Linux commands in the README. To add a future checkpoint locally, run `python -B guard.py pack.py 15_95_29_new.npz=PATH_TO_NPZ`. The packager regenerates hashes and the notebook without network access. No future checkpoint has been included.

## Reproduction on the local Windows host

Run from the assigned directory. Keep the #104 and #105 inputs and the official math source at their existing paths. The current directory includes the local MinGW DLL for the CPU sweeps. The archive excludes that DLL. Use a Python environment containing NumPy and SciPy, plus PyTorch for the last CPU tests.

```powershell
python -B guard.py colab_v9_turbo/lambda_floor_polish.py colab_v9_turbo/checkpoints/60.npz colab_v9_turbo/checkpoints/100.npz colab_v9_turbo/checkpoints/15_95_29.npz colab_v9_turbo/checkpoints/24_63_24.npz --out polish --iters 180
python -B guard.py sweep.py joint,fixed 38
python -B guard.py dual.py
python -B guard.py tighten.py
python -B guard.py replay.py one official negative
python -B guard.py tangent.py
python -B guard.py deep.py
$env:TEST_LOG='test_cpu.json'
python -B guard.py colab_v9_turbo/test_cpu.py
python -B guard.py pack.py
python -B guard.py report.py
```

The sweep and deep scripts resume existing outputs. For new measurements use a fresh copy without their saved trial files. Exact comparisons in [results.json](results.json) retain the original unrounded values, hashes, transition levels and row checks.
""")
Path('REPORT.md').write_text('\n'.join(lines),encoding='utf8')
print('verified',wins,rss,[(k,f['decrease']) for k,f in floor.items()])
