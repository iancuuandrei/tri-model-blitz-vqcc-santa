"""Reconcile traces, proof outputs, resource caps and patch fingerprints."""
import safety,csv,json,hashlib,sys,re
from pathlib import Path
from collections import Counter
from itertools import chain
w=Path(__file__).resolve().parent
def sha(f):
    with Path(f).open('rb') as g:return hashlib.file_digest(g,'sha256').hexdigest()
def load(n):return json.loads(Path(n).read_text(encoding='utf-8-sig'))
def table(f):
    with open(f,encoding='utf8',newline='')as h:yield from csv.DictReader(h)
def main():
    source=w.parent/'dqi_astra_council5_build55_q889/source.zip'
    assert sha(source)=='78150f52e86e1bb5cb3a18d8fab667d700d7fc1b48694cce0aff39761c69f387'
    baseline=load('clean/expected.json')['variants']['Clean']
    ledger=load('ledger.json');audit=load('audit.json');sites=list(table('sites.csv'))
    assert baseline['raw_T']==ledger['static']==audit['source_T']==326536
    assert len(sites)==4499 and len(list(table('other.csv')))>0
    assert sum(int(x['T_end'])-int(x['T_begin'])for x in sites)+sum(int(x['T'])for x in table('other.csv'))==326536
    assert ledger['Q']==baseline['Q']==889 and max(ledger['B'],baseline['num_bits'])-1<699050
    assert all(ledger['stage'][s]==n for s,n in audit['raw_stages'].items())
    assert len(list(table('rectangles.csv')))==sum(o['rectangles']for o in audit['graph'].values())
    full=Counter();width=Counter()
    for r in sites:
        if r['kernel']=='aligned':width[int(r['Q_free'])]+=1
    assert width=={24:147,25:213}
    for r in table('rectangles.csv'):
        ids=list(map(int,r['site_ids'].split()))
        sub=[sites[i] for i in ids]
        if r['field']=='GF16':
            assert all(i['Q_free']=='0'for i in sub)
            assert len(set.union(*(set(i['targets'].split())for i in sub)))==24
            full['GF16_temp_reused']+=1
        elif r['field']=='GF8':
            if ids==[613,614,615,616]:full['GF8_terminal_lowered']+=1
            elif ids==[3746,3747,3814,3815]:full['GF8_terminal_return_serial']+=1
            else:
                assert set(i['stage']for i in sub)=={'converter','converter_return'}
                full['GF8_across_scan']+=1
    assert full=={'GF16_temp_reused':55,'GF8_terminal_lowered':7,'GF8_terminal_return_serial':1,'GF8_across_scan':1071}
    audit['groups_by_barrier']=full
    audit['aligned_clean_helpers']=width
    for g in audit['graph'].values():g.pop('examples',None)
    block=load('blocks.json')
    rare=load('rare.json');assert len(rare)==4
    count=block['counts'];events=sum(v for k,v in count.items() if 'R_gap' in k)
    assert sum(x['count']for x in rare)==count['2R_gap11_undecided']==16
    assert events==645120
    aligned=load('aligned_check.json')
    assert aligned['total']==18535680 and aligned['mismatches']==0
    known=[19,560,4720];catalogs=[]
    for i,n in enumerate(known):
        file=Path(f'solutions{i}.txt')
        assert len(file.read_text().splitlines())==n and sha(file)==sha(f'spaces{i}.txt')
        text=Path(f'restrict{i}.log').read_text(encoding='utf-8-sig')
        assert ' short=0 'in text and f' solutions={n} 'in text
        catalogs.append(dict(size=n,sha256=sha(file),kind=i))
    text=Path('lift7.log').read_text(encoding='utf-8-sig')
    assert '7var total first=2667 orbits=11 second=3162 suffix_trials=5869857 candidates=2894 wins=0'in text
    assert 'independent direct closure candidates=2894 pairs=2635176756'in text and Path('lift7.sol').stat().st_size==0
    assert load('sections8.json')['identity_checks']==65280 and load('two.json')['mul16_pairs']==256
    assert load('two.json')['leaf_checks']==100905
    sat=load('dag_search.json');pos,neg,*trials=sat
    assert pos['name']=='selftest' and pos['status'].startswith('sample_match') and neg['status'].startswith('UNSAT')
    assert len(trials)==20 and set(t['status'] for t in trials)<={'conflict_budget','clause_budget','sample_cap'}
    native=load('native_checks.json');hmr=load('hmr_checks.json')
    assert sha('kernel68.py')==sha('patched/kernel68.py')==native['source']
    assert native['hmr']['T']==6 and native['hmr']['scratch_errors']==0 and native['hmr']['B']==1
    assert hmr['cases']==8192 and hmr['negative_phase_errors']==2304
    assert hmr['value_errors']==hmr['phase_errors']==hmr['scratch_errors']==0
    outer=load('patch_checks.json')
    for test,row in zip(native['results'],outer,strict=True):
        assert test['Q']==889 and test['B']==0
        assert test['source_errors']==test['value_errors']==test['phase_errors']==row['value_errors']==row['phase_errors']==0
        assert test['inputs']==row['inputs'] and test['T']==row['CCX']
    assert sum(t['inputs'] for t in outer)==17895424
    assert all(t['peak']<450000000 for t in sat)
    assert not any(p.suffix.lower() in {'.kmb','.kmx'}for p in w.rglob('*') if p.is_file())
    out=dict(task=68,decision='No qualified replacement. Retain #55-Clean.',source_sha256=sha(source),
        baseline=dict(**baseline,official_mean_T=325943.067581,official_mean_B=306.868280121,official_shots=307200,
            official_value_errors=0,native_shots=512000,native_value_errors=1,authority='archived #55 results'),
        active_change=False,patch_sha256=sha('kernel_patch.diff'),module_sha256=sha('kernel68.py'),
        net_verified_savings_mean_T=0,threshold=800,new_score=None,emitted=False,official_verifier_run=False,uploads=0,
        aligned=dict(reference=aligned,local_save8_exclusions=events,rare_resolved_occurrences=16,diagonal_pair_save1_exclusions=23040,
            unrestricted_target_158='open',scope='One listed diagonal group from each 62-term copy, plus one or two of seven cross groups. All other terms fixed outside.'),
        gf16=dict(model='Affine XOR and arbitrary-depth AND circuits, unbounded width',minimum=9,proof='truth-table enumeration',
            catalogs=catalogs,orbits=11,suffix_trials=5869857,terminal_spaces=2894,solutions=0,second_closure_pairs=2635176756,full_hyperplanes=255),
        gf64=dict(minimum_with_at_most_two_internal_ANDs=15,unrestricted_target_14='open'),
        search=dict(cegar_runs=len(trials),outcomes=Counter(t['status'] for t in trials),peak_RSS=max(t['peak']for t in sat),
            conclusions='GF64, mul12, paired, ext99 and larger aligned windows remain open',receipt='dag_search.json'),
        allocation_audit=audit,component_checks=native,hmr_exhaustive=hmr,
        limitations=['Source arithmetic replay, prior postpass records and symbolic subspace matching. No binary readback.',
        'Classical source meter reports 97514. Released binary count 97541 used for headroom.',
        'Fusion screening is limited to recognizable operand subspaces in the current schedule.',
        'No active deployment. No claim of universal decoder correctness.'])
    Path('RESULTS.json').write_text(json.dumps(out,indent=2)+'\n')
    print('reconciled',events,len(sites),sum(t['inputs'] for t in outer),out['patch_sha256'])
if __name__=='__main__':main()
