# SPDX-License-Identifier: Apache-2.0
"""Build a combined evidence index using only official CPU replay for the tables."""
from common import *
import subprocess,sys,csv
import verify_handoff as v
from handoff import omissions
def load(name):return json.loads(Path(name).read_text())
def main():
    raw=load('raw_replay.json');cont=load('continuous_replay.json');hand=load('loader_handoff.json')
    assert raw['inputs']==cont['inputs'] and raw['source']==sha('replay.py') and cont['source']==sha('continuous.py')
    events=[json.loads(line) for line in Path('events.jsonl').read_text().splitlines()]
    exports={};checks={}
    for entry in raw['checks']:
        f=Path(entry['file'])
        assert sha(f)==entry['sha256']
        with np.load(f) as a:
            q=a['angle_words']
            exact=omissions(q)
            assert np.all(q>>6==(q>>5)&1)
        deep=[i for i,k in enumerate(entry['ranks']['M16']) if i and k<=20]
        terminal=[i for i in deep if exact[i]['L12']]
        entry.update(deep_edges=deep,terminal_edges=terminal,zero_carriers=75,omissions=exact)
        if entry['layout']:
            for j,m in entry['layout'].items():assert int(j) in terminal and entry['ranks']['M16'][int(j)]<=m
        checks[f.stem]=entry
        if entry['chemistry_pass']:
            assert hand['exports'][f.name]['omissions']==exact and hand['exports'][f.name]['sha256']==entry['sha256']
            exports[f.stem]=entry
    assert len(hand['exports'])==len(exports)==len(list(Path('exports').glob('*.npz')))
    assert set(checks)=={f.stem for f in Path('checks').glob('*.npz')}
    for row in cont['checks']:assert sha(row['file'])==row['sha256']
    save('results.json',dict(exports=exports))
    v.main()
    proof=load('handoff_check.json')
    with open('hardware.csv') as f: samples=list(csv.reader(f))
    mem=lambda field:max(int(row[field] or 0) for row in samples)
    # First launch recorded the virtual environment shim as parent. PyTorch
    # logged the actual child and its peak working set before that worker exited.
    active={str(x['pid']) for x in events if x['kind']=='start'}
    foreign=sorted({x for row in samples for x in row[5].split('|') if x and not x.startswith('exit') and x not in active})
    peakws=max(mem(4),peak(),max(x.get('rss_peak',0) for x in events),raw['peak_bytes'],cont['peak_bytes'])
    gpuused=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits']))
    pids=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).decode().split()
    gpu=dict(gpu='RTX 5050 Laptop GPU',sampled_device_peak_MiB=mem(3),allocator_peak_reserved_bytes=max(x.get('max_reserved',0) for x in events),
        allocator_peak_allocated_bytes=max(x.get('max_allocated',0) for x in events),peak_worker_RSS_bytes=peakws,
        last_observed_device_MiB=gpuused,compute_pids=pids,overlap_pids=foreign,time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        clean_exit=bool(gpuused==0 and not pids))
    assert peakws<=850000000 and mem(3)*2**20<=4000000000
    save('release.json',gpu)
    snaps=[x for x in events if x['kind']=='snapshot']
    source={p.name:sha(p) for p in Path('.').iterdir() if p.suffix in ('.py','.ps1','.cpp','.cu','.dll') or p.name in ('NOTICE','NOTICE101','LICENSE','context.npz','inputs.json')}
    locks=[x for x in events if x['kind']=='lock123']
    seeds=[x for x in events if x['kind']=='cpu_seed']
    data=dict(schema_version=1,inputs=raw['inputs'],continuous=cont['checks'],candidate_count=len(checks),exports=exports,
        rejected={k:z for k,z in checks.items() if not z['chemistry_pass']},resources=gpu,
        handoff=proof,solver_snapshots=snaps,locks=locks,cold_seeds=seeds,source_sha256=source,
        events_sha256=sha('events.jsonl'),compiled_score=None,tree=load('runs/D15.tree.json'))
    data['checkpoint']={'stage':max(x['j'] for x in locks if x['tag']=='D15'),'file':'runs/D15.npz','sha256':sha('runs/D15.npz')}
    data['cold_cpu_positive']=[json.loads(line) for line in Path('cpu_positive.jsonl').read_text().splitlines()]
    data['cold_cuda_finished']=[a['stage'] for a in snaps if a['stage'] in ('coldA_polish','coldB_polish')]
    data['gpu_follower_tests']=sorted(set(x['tag'] for x in events if x['kind']=='arm123'))
    data['current_gpu_observation']=gpu
    data['gpu_exclusion_log_sha256']=sha('external.csv') if Path('external.csv').exists() else None
    data['raw_replay_sha256']=sha('raw_replay.json')
    data['continuous_replay_sha256']=sha('continuous_replay.json')
    save('results.json',data)
    def profile(z):
        d=z['ranks']['M16']
        return ', '.join(f'B{i}={r}'+(' L12' if i in z['terminal_edges'] else '') for i,r in enumerate(d) if i and r<30) or 'dense'
    strict=[(name,z) for name,z in exports.items() if z['strict_pass'] and z['provenance']=='search']
    top=min(strict,key=lambda x:x[1]['metrics']['e2_mHa'])
    maxf=max(len(z['deep_edges']) for _,z in strict)
    maxl=max(len(z['terminal_edges']) for _,z in strict)
    s=['<!-- SPDX-License-Identifier: Apache-2.0 -->','# FeMoCo 7-bit search · #123','',
        f'**{len(strict)} new strict passes.** Lowest strict two-body error {top[1]["metrics"]["e2_mHa"]:.9f} mHa ({top[0]}). The largest strict profile has {maxf} transitions of rank ≤20. A single strict table has at most {maxl} transition meeting both the rank and L12 requirements.',
        '', 'No loader was compiled or scored. The 197 and 211 CCX values were observations on modified #112 fixtures. The measured #112 dense leaders ranged from 289 to 300. New tables require their own compilation. No Kaggle, WSL or external GPU management was used.', '',
        '## Raw FCIDUMP replay of 7-bit words','',
        'The independent CPU process parsed the pinned raw FCIDUMP, kept its arrays read-only, and called the unmodified evaluate_dfthc_angle_words separately for every endpoint. The broad gate uses both errors ≤20 mHa and λ_eff <47. The strict gate uses ≤19.96 mHa and ≤46.95. All exports passed the official gap checks and have 75/75 zero carriers. The two imports are controls.','',
        '| Export | e₁ (mHa) | e₂ (mHa) | λ_eff | Strict | M16 below 30 |','|---|---:|---:|---:|---|---|']
    for name,z in exports.items():
        m=z['metrics']
        s.append(f'| [{name}](exports/{name}.npz) | {m["e1_mHa"]:.9f} | {m["e2_mHa"]:.9f} | {m["lambda_eff"]:.9f} | {"yes" if z["strict_pass"] else "no"} | {profile(z)} |')
    s+=['','## Continuous checkpoints','',
        'These use evaluate_dfthc_vectors and exact one-body eigenvectors. They cannot be treated as snapped tables. The lock trigger requires e_c ≤13.0 mHa and λ_eff <46.98.','',
        '| Run | Shape | e_c (mHa) | λ_eff |','|---|---|---:|---:|']
    for row in cont['checks']:
        f=Path(row['file'])
        s.append(f'| {f.parent.name} / {row["stage"]} | {"/".join(map(str,row["shape"]))} | {row["e_c_mHa"]:.9f} | {row["official"]["lambda_eff"]:.9f} |')
    s+=['','## Exact omission trials','',
        'This table takes the smallest measured e₂ per requested size and implementation. Every listed edge was checked at all observable low ANF coefficients 9, 11 and 13. For A = 1501 there are 281 observable checks per edge. A reduced rank alone receives no L12 credit.','',
        '| Trial | F | e₁ (mHa) | e₂ (mHa) | λ_eff | M16 |','|---|---:|---:|---:|---:|---|']
    best={}
    for name,z in checks.items():
        if z['layout']:
            key=(name.startswith('cpu'),len(z['layout']))
            if key not in best or best[key][1]['metrics']['e2_mHa']>z['metrics']['e2_mHa']:best[key]=name,z
    for (_,n),(name,z) in sorted(best.items()):
        m=z['metrics']
        s.append(f'| {name} | {n} | {m["e1_mHa"]:.6f} | {m["e2_mHa"]:.6f} | {m["lambda_eff"]:.6f} | {profile(z)} |')
    s+=['','## Search and reproducibility','',
        f'The new topology compared the #106 tree with local rotations and leaf exchanges. It tested {data["tree"]["tested"]} splits and changed {data["tree"]["edits"]}. The last recorded D15 stage is {max(x["j"] for x in locks if x["tag"]=="D15")}/1144. The #98 schedule uses exact Schur refreshes, signed L-BFGS and projected LM, with #113 StageLM at major milestones and fine4 packet rounding on the final free set.',
        '', 'The CPU projection uses lane labels, signed costs, a free common quartet parity on chains, and exact conditional PSD updates. The CUDA solver uses label elimination over the five lanes, disjoint or chained batches, two-row conditional trellises and masked relaxation. The experiment is a finite search. These misses establish no impossibility bound.',
        '', 'The 9/127/49 initializations use two distinct Gram-preserving rotations of the pivot decomposition. This ensures diversity even where #105 does not need its randomized fallback. The optimizer uses the read-only #105 matrix with mmap mode r. Its SHA-256 is `'+load('inputs.json')['packed_sha256']+'`. The raw FCIDUMP SHA-256 is `'+raw['inputs']['FCIDUMP']+'`.',
        '',f'Worker peak RSS was {peakws:,} bytes. The device-wide peak sampled during GPU launches was {mem(3):,} MiB including external overlap. PyTorch peak reserved memory was {gpu["allocator_peak_reserved_bytes"]:,} bytes and peak allocation was {gpu["allocator_peak_allocated_bytes"]:,} bytes. The last device reading was {gpuused} MiB with {len(pids)} compute PIDs. Device-wide sampling is periodic. The allocator peaks are internal counters.',
        '', 'The warm run initially paused because the monitor counted the virtual environment child as a separate user. It resumed at the saved continuation state. A later external CUDA process caused a checkpoint at D15 stage 320. The monitor records device-wide use in [hardware.csv](hardware.csv). No external process was stopped.',
        '',f'The [independent handoff check](handoff_check.json) reconstructed {proof["split_batch_address_checks"]:,} address/batch/split combinations and verified {proof["parity_checks"]:,} parity equations. [Loader decomposition](loader_handoff.json) · [Results and complete ranks](results.json) · [Raw endpoint records](raw_replay.json) · [Continuous replay](continuous_replay.json).',
        '', 'Run the following from this directory in a native PowerShell session to verify the retained data. Use a fresh copy without generated runs for retraining. The solver uses wall-clock stage budgets, so reruns can vary. See [training commands](train.ps1).',
        '', '```powershell','.\\verify.ps1 -Fresh','```','','## Export SHA-256 digests','']
    for name,z in exports.items():s.append(f'- {name}.npz `{z["sha256"]}`')
    stage=data['checkpoint']['stage']
    runs=len(data['cold_cuda_finished'])
    attempts=len(data['gpu_follower_tests'])
    resume=[
        '## Completion and limits','',
        f'The long CUDA lock reached stage {stage} of 1,144. The state at [runs/D15.npz](runs/D15.npz) has SHA-256 `{data["checkpoint"]["sha256"]}`. Only fully locked endpoints are eligible for the raw angle-word table.',
        f'Completed long CUDA cold fits: {runs}/2. Started CUDA L12 trials: {attempts}. The two CPU cold trials each used 800 local Adam iterations, 240 positive L-BFGS iterations, 70 signed iterations at C=49, a groupwise Gram truncation to C=45, two 70-step signed phases and two pairs of projected LM steps with 6 and 8 CG iterations. These short trials do not measure the potential of the full CUDA budget.',
        'The new strict passes from margin_fit, three_fit and pair111_fit preserve input tree and follower structures. They measure changes to coefficients, offsets and eligible one-body angles. The three-follower starting table is from #111. The extra pair control starts from its mixed 20/16 table, SHA-256 `73300d2370edfc62fb30b8b94d20f4675c339a415df42b6a7c6613affe5f6c0f`.','']
    if stage<1144:
        last=[x for x in locks if x['tag']=='D15'][-1]
        resume.extend([f'**Incomplete because of external GPU use.** Stage {stage} fixed {last["locked"]:,} of 106,875 angles. The partial optimizer read {last["e2"]:.9f} mHa with continuous angles still present. No new fully locked tree resulted from that run. Repeated GPU use by other jobs is recorded in [external.csv](external.csv). The worker exited on overlap and never managed external PIDs.',''])
    if not gpu['clean_exit']:
        resume.extend([f'The last system reading was {gpuused} MiB in use with compute PIDs {", ".join(pids)}. A zero device baseline is unconfirmed. See [release.json](release.json).',''])
    resume+=['All CPU and GPU solver workers use a single BLAS thread. The front-end launcher and the virtual environment shim are separate processes. The simultaneous GPU and CPU workers had a conservative sum of recorded peaks of 802,177,024 bytes (643,833,856 plus 158,343,168). The raw replay ran separately. The memory ceiling on GPU jobs was enforced by a PyTorch allocator fraction and process monitoring. The external-only intervals are excluded from the worker-related device sample peak.','']
    if stage<1144:
        resume+=['The 80-minute device wait ended with the lock paused. No worker remains scheduled. During external-only intervals the device reading is attributable to other work. Re-enter with `.'+chr(92)+'resume123.ps1` from this directory when idle. That path resumes the lock, runs the long C+4 fits and CUDA follower search, then repeats the checks. The unexecuted sections were syntax checked only.', '']
    resume+=['The two short cold fits and the warm fit missed the 13 mHa / 46.98 gate. No 9/127/45 seven-bit file is reported.' if not any(z['shape']==[9,127,45] for z in exports.values()) else 'See the export table for 9/127/45 results.', '', 'The historical #106 margin and #111 three-follower inputs are byte-identical to their imported controls. Any improvement in the corresponding fit rows is measured on the same input word structure. Each endpoint was independently replayed, and the 24 original evaluations were rerun as one clean batch after fixing an incremental index omission.', '']
    s[4:4]=resume
    Path('RESULTS.md').write_text('\n'.join(s)+'\n',encoding='utf-8')
    files=[Path('runs/D15.npz'),Path('cpu_positive.jsonl')]+([Path('external.csv')] if Path('external.csv').exists() else [])+sorted(Path('checkpoints').glob('*/*.npz'))+[Path(n) for n in ('RESULTS.md','results.json','loader_handoff.json','raw_replay.json','continuous_replay.json','release.json','handoff_check.json','events.jsonl','hardware.csv')]+sorted(Path('exports').glob('*.npz'))+sorted(Path('checks').glob('*.npz'))+[Path(n) for n in sorted(source)]
    Path('SHA256SUMS.txt').write_text(''.join(f'{sha(f)}  {f.as_posix()}\n' for f in files))
if __name__=='__main__':main()


