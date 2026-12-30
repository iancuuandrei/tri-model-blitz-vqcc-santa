"""Audit every retained loader and option, sign theorem, trellis budget and peak receipts."""
from summary81 import *
import heapq
from design import certify
from sweep81 import fixture
def bounds():
    rec={}
    for c in ('R11B','B28'):
        u,w,*_=loadcase(c)
        mass=stiffness(u,w)@(u*u)
        vals=mass.tolist();heapq.heapify(vals)
        total=0.
        while len(vals)>13:
            z=heapq.heappop(vals)+heapq.heappop(vals)
            total+=z;heapq.heappush(vals,z)
        e=np.load('trees/'+c+'_tree_stiff_prefix_j6.npy')
        s=support(e)[:, :]
        coeff=mass@s[12:].T
        a=s[12:].sum(0)
        fixed_min=float(np.dot(np.sort(a),np.sort(mass)[::-1]))
        feasible=float(coeff.sum())
        assert total-1e-8<=fixed_min<=feasible+1e-8
        rec[c]=dict(unrestricted_13_root_huffman_lower=total,fixed_topology_optimum=fixed_min,observed=feasible,
            excess_fraction=feasible/total-1,leader_stiffness=float(np.sum(s[:12]@mass)),counts=np.bincount(a.astype(int)).tolist())
    return rec
def audit():
    src=json.load(open('source_hashes.json'))|json.load(open('method_sources.json'))
    for f,h in src.items():assert sha(f)==h,f
    assert len(list(Path('traces').glob('*/angle_k_*.kmb')))==952
    for name in ['max_followers','min_q','stiff_prefix']:
        f='tree_'+name+'_j6.npy'
        assert sha(f)==sha('trees/R11B_'+f)
        for c in ('R11B','B28'):assert certify(np.load('trees/'+c+'_'+f))==3
    rows=readcsv('j6_compiler_frontier.csv')
    raw=readcsv('results/loader_candidates.csv')
    assert len(rows)==396 and len(raw)==2856
    sel=[x for x in raw if x['selected']=='1']
    assert len(sel)==952 and len({x['trace'] for x in rows+sel})==1348
    for x in rows+sel:assert sha(x['trace'])==x['sha256']
    for x in rows:
        rec={k:int(x[k]) for k in ('A','nq','J','hmr','ops','ccx')}
        p,q,G,md,k=fixture(rec['A'],int(x['m6']),x['role'],int(x['low_checks']),x['mode'])
        chk=inspect_raw(Path(x['trace']).read_bytes(),p,q,rec)
        assert chk['sha256']==x['sha256'] and chk['mutations']==x['mutations']
        if x['low_checks']=='3':
            nu=payload(p)^payload(q);M=int(x['M'])
            for i in (3,7,11):
                for h in range(0,len(nu)-i-3,M):
                    assert not np.bitwise_xor.reduce(nu[h+i:h+i+4])
    assert len(readcsv('j6_vs_j5_equal_bits.csv'))==32
    assert len(readcsv('results/error_caps.csv'))==32
    iso=readcsv('results/permutation.csv')
    extra=readcsv('results/permuted_loader_options.csv')
    winners=[x for x in extra if x['selected']=='1']
    assert len(iso)==12 and len(extra)==208 and len(winners)==52
    for x in iso+winners:assert sha(x['trace'])==x['sha256']
    for x in iso:assert sha(x['order'])==x['order_sha']
    for x in raw+rows+iso+extra:
        assert int(x['mutation_count'])==int(x['killed'])==12
        assert int(x['nq'])<=128
        assert int(x['ccx'])==int(x['high'])+int(x['low'])+int(x['writes'])
        if x['mode']=='56' and x['free_g']==x['J']:assert x['evict']=='0'
    def stats(r):
        return dict(loader_instances=len(r),distinct_kmb=len({x['sha256'] for x in r}),
            bidirectional_address_cases=sum(int(x['checked']) for x in r),CCX_total=sum(int(x['ccx']) for x in r),
            symbolic_HMR_coefficients=sum(int(x['phase_coeffs']) for x in r),peak_qubits=max(int(x['nq']) for x in r),
            mutations=sum(int(x['mutation_count']) for x in r),killed=sum(int(x['killed']) for x in r),
            mutation_results=dict(collections.Counter(x['mutations'] for x in r)))
    peaks={f.name:json.load(open(f))['peak_rss'] for f in Path('receipts').glob('*.json') if 'peak_rss' in json.load(open(f))}
    lb=bounds()
    sign=json.load(open('receipts/certificate.json'))['trees']
    assert len(sign)==6 and all(q['sign_assignments']==64 and not q['payload_changes'] and not q['transition_changes'] and q['max_vec_err']<=1.e-15 for q in sign.values())
    deliverables=['J6_VERDICT.md','tree_max_followers_j6.npy','tree_min_q_j6.npy','tree_stiff_prefix_j6.npy','j6_compiler_frontier.csv','j6_vs_j5_equal_bits.csv',
        'results/control_comparison.csv','results/error_caps.csv','results/compiled_passes.csv','results/loader_candidates.csv','results/B28_chem.csv',
        'results/R11B_chem.csv','results/other_metrics.csv','source_hashes.json','bridge.json','view.html','RUN.md','NOTICE','LICENSE','results/permutation.csv','results/permuted_passes.csv','results/permuted_loader_options.csv','method_sources.json']
    deliverables+=sorted(p.as_posix() for p in Path('trees').glob('*_tree_*_j6.npy'))
    deliverables+=sorted(p.as_posix() for ext in ('*.py','*.cpp','*.ps1') for p in Path('.').glob(ext))
    hashes={p:sha(p) for p in deliverables}
    peaks['inspect81.py']=check()
    assert max(peaks.values())<=450_000_000
    r=dict(scope='CPU only. No official Kickmix run, no salts, no submission.',official_sources_verified=len(src),
           chemistry=dict(checkpoint_pairs=16,truncated_pairs=16,passing_new_tables=0,passing_released_controls=4,
           unmodified_evaluator=sha(dm.__file__),per_bit='cumulative actual e2 minus uncompressed e2, divided by deleted bits'),
           sign=sign,stiffness=lb,grid=stats(rows),three_engine_search=stats(raw),selected_passes=stats(sel),
           summary=stats(rows+raw),reordered=stats(iso+extra),all_measured=stats(rows+raw+iso+extra),retained_kmb=stats(rows+sel+iso+winners),selected_full_families=68,permutation_families=4,
           independent_replay='all 68 selected families passed unmodified Python circuits.recover_words_from_circuits with a local symbolic Windows backend. Cannot certify arbitrary 7-bit input, Kickmix or salts.',
           mutation_suite='both directions: append X on selection, first data, first scratch, append Z if HMR0, omit first CCX, omit last CZ. No claim for untested faults.',
           process=dict(CUDA_VISIBLE_DEVICES='',single_thread_numeric=True,max_concurrent_cpp_workers=2,working_set_limit_bytes=340*2**20,production_peaks=peaks,
                peak_production_bytes=max(peaks.values()),initial_probe_observed_bytes=463532032,initial_probe_observed_MiB=463532032/2**20,
                entire_session_under_decimal_450_MB=False,whole_session_peak_certified=False,
                note='An exploratory memoized search before the working set cap was stopped after a peak sample above 450 decimal MB. No results use that search. Every production Python worker was capped. No peak claim for unsampled processes.'),
           sha256=hashes)
    save('audit.json',r)
    Path('SHA256SUMS.txt').write_text(''.join(f'{sha(f)}  {f}\n' for f in sorted(list(hashes)+['audit.json'])),encoding='utf8')
    print(lb,r['summary'],sha('audit.json'),flush=True)
if __name__=='__main__':audit()

