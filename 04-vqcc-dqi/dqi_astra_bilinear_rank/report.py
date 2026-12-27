"""Assemble a local receipt from completed runs. Fail on missing evidence."""
import json
import hashlib
from pathlib import Path
from collections import Counter


def load(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    names=['a1','a2','a3','a4','ag1','ag3','ag4','dot2','dot4','dot8']
    counts=['moves','flips','plus','splits','pair_merges','linear_reductions','restarts','tensor_audits']
    logs={name:load('results/'+name+'.json') for name in names}
    for name,r in logs.items():
        assert r['moves']==sum(r[k] for k in counts[1:6])
        assert r['moves']>=r['budget'] and r['tensor_audits']>0
        assert r['restarts']==sum(r['starts'].values())
        assert all(j>0 for j in r['starts'].values())
    totals={k:sum(r[k] for r in logs.values()) for k in counts}
    verified=load('results/verified_tensors.json')
    for path,info in verified.items():
        assert info['tensor']=='PASS' and info['source_sha256']==digest(path)
    retained={p.as_posix() for folder in ('seeds','results') for p in Path(folder).glob('*.txt')}
    assert retained==set(verified)
    csv=Path('results/all_pairs.csv').read_text().splitlines()[1:]
    paired=set()
    for line in csv:
        name,terms,count,failures=line.split(',')
        assert verified[name]['kind']=='mul12' and verified[name]['binary_terms']==int(terms)
        assert int(count)==1<<24 and failures=='0'
        paired.add(name)
    assert paired=={p for p in verified if verified[p]['kind']=='mul12'}
    manifest=load('primitives/manifest.json')
    replay=load('results/kickmix.json')
    assert set(manifest['circuits'])==set(replay)
    for name,c in manifest['circuits'].items():
        assert c['ancillas']==0 and c['exact_tensor'] and c['exact_serialized_anf'] and c['roundtrip']
        for suffix,sha in c['sha256'].items():
            assert sha==digest('primitives/'+name+'.'+suffix)
        record=replay[name]
        assert record['sha256']==c['sha256']['kmb'] and record['mismatches']==0
        assert record['inputs_preserved'] and record['random_initial_accumulators']
        if record['exhaustive_input_pairs']:
            assert record['inputs']==1<<24
    summary={'main_search':totals,
        'methods':{name:{k:r[k] for k in ('moves','best_rank','initial_rank','seconds','tensor_audits')}
                   for name,r in logs.items()},
        'files_verified':dict(Counter(v['kind'] for v in verified.values())),
        'exhaustive_mul12_files':len(paired),'exhaustive_pairs_each':1<<24,
        'verified_primitives':{name:{'ccx':c['ccx'],'cx':c['cx'],'qubits':c['qubits'],
              'kickmix_inputs':replay[name]['inputs'],'operation':c['operation']}
              for name,c in manifest['circuits'].items()},
        'graph_improvements':[name for name,r in logs.items() if r['best_rank']<r['initial_rank']],
        'controls':load('results/controls.json'),
        'proof_files':{p.name:digest(p) for p in sorted(Path('results').glob('cyclic*.json'))},
        'leaf_obstruction_sha256':digest('results/leaf_obstruction.json'),
        'whole_decoder_scored':False,'uploaded':False}
    Path('results/summary.json').write_text(json.dumps(summary,indent=2))
    print(totals,summary['files_verified'],summary['graph_improvements'])


if __name__=='__main__':
    run()
