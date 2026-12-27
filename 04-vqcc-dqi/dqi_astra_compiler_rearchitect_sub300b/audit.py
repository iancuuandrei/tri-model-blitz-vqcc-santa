# SPDX-License-Identifier: Apache-2.0
"""Combine independently checked structural, usage, replay and arithmetic records."""
import bisect,csv,hashlib,itertools,json,math,statistics
from pathlib import Path
from collections import Counter,defaultdict
from bind import dump
from prepare import digest
def J(x):return json.loads(Path(x+'.json').read_text())
def C(x):
    with open(x+'.csv',newline='')as f:yield from csv.DictReader(f)
def add(a):
    t=0
    for v in a:t+=v
    return t
def count(a):return dict(sorted(Counter(a).items()))
def budget(s):
    # All rows have unit benefit; site-specific width increment measured against 889.
    return {'gross_static':sum(r['wide_saving']for r in s),'fits':sum(r['wide_Q']<=889 for r in s)}
def main():
    q=889;d='evidence/release/draws/'
    data=J(d+'results');a=data['official'];total=a['mean_T'];factor=a['mean_cost']/total
    salts=[J(d+'official-'+str(i)) for i in range(3)]
    inputs=J('inputs')
    assert all(r['circuit_sha256']==inputs['dqi.kmb'] and r['num_qubits']==889 and r['max_toffoli_count']==327469 for r in salts)
    assert abs(q*q*salts[0]['repetition_factor']-factor)<1e-6
    stages={r['stage']:float(r['mean'])for r in C(d+'official_stages')}
    usage={int(r['id']):r for r in C('usage')}
    st=list(C('stage_live'));sigs={r['stage']:r for r in st};hist=defaultdict(Counter)
    assert len(usage)==1792 and len(st)==13
    high=[];t=0;k=0;exact=0;nrle=0
    for r in C('live'):
        i,j,l,c,w=map(int,r.values());assert i==t and i<j and l+c==889 and 0<=w<=l
        if w==l:exact+=j-i
        if w==889:high.append((i,j))
        if i==int(st[k]['stop']):k+=1
        assert j<=int(st[k]['stop'])
        h=hist[st[k]['stage']];h['ops']+=j-i;h['full']+=(j-i)*(w==889);h['unresolved']+=(j-i)*(w!=l)
        t=j;nrle+=1
    assert t==67835041 and exact==J('scan_stats')['witness_equal']
    def barrier(a,b):
        # Pre-operation states at positions a..b inclusive.
        k=bisect.bisect_right(high,(a,10**9))
        if k and high[k-1][1]>a:return a
        if k<len(high)and high[k][0]<=b:return high[k][0]
        return -1
    for r in st:
        assert r['entry']==r['witness_entry'] and r['exit']==r['witness_exit'] and r['max_L']==r['witness_peak']
        r.update(hist[r['stage']])
        for x,y in list(r.items()):
            if x not in ('stage','dirty_idle_ids','clean_entry_ids','live_unwitnessed_entry','live_unwitnessed_exit'):r[x]=int(y)
    dump('stage_audit.csv',st)
    sites=[];sites_by=defaultdict(list)
    for r in C('sites'):
        i=int(r['id']);kind=r['kind'];cost=int(r['original_T']);entry=int(r['old_L']);u,v=usage[i],usage[i+200]
        assert u['mx']==u['wmax'] and v['mx']==v['wmax'] and u['live0']==u['witness0'] and v['live0']==v['witness0']
        assert r['inv_L']==r['inv_witness_L']==v['live0']
        credit=dict(gf24=14,phase=15,inv12=7,npclose=29,stream=45,reverse_pair=106)[kind]
        # Stream's z word already has 12 allocated at the first charged operation.
        floor=entry-(12 if kind=='stream' else 0)
        need=dict(gf24=37 if cost==189 else 36,phase=17,inv12=22,npclose=36,stream=36,reverse_pair=36)[kind]
        r.update(macro_peak=int(u['mx']),inv_peak=int(v['mx']),inv_slack=889-int(v['mx']),through_slack=889-int(u['mx']),peak_at=int(u['peak']),
             dirty_idle=int(u['untouched_dirty']),clean_idle=int(u['untouched_clean']),wide_base=floor,wide_need=need,wide_Q=need+floor,wide_saving=credit)
        sites.append(r);sites_by[kind].append(r)
    assert len(sites)==185 and budget(sites)==dict(gross_static=4547,fits=0)
    dump('wide.csv',sites)
    # Every interval, even the smallest interval between the two blocking instructions.
    moves={int(r['id']):r for r in C('moves')}
    groups=defaultdict(list);proof=[]
    for r in C('repeats'):
        i=int(r['id']);a1=usage[i];m=moves[i]
        l,rgt=int(r['op0']),int(r['op1'])
        assert a1['wmax']=='889' and not int(a1['untouched_clean'])
        assert m['postpone']==m['advance']=='0'
        cut1,cut2=int(m['at']),int(m['at2'])
        assert l<cut1<=cut2<rgt
        mid=barrier(cut1+1,cut2)
        assert mid>=0
        if r['kind']=='legacy915':assert r['L0']==r['w0'] and r['L1']==r['w1']
        r.update(dirty_idle=int(a1['untouched_dirty']),fixed_host=0,max_L=889,
                 postpone_stop=cut1,advance_stop=cut2,witness_889_even_after_retiming=mid,
                 stop_left=m['gate_blocking_postpone'],stop_right=m['gate_blocking_advance'])
        proof.append(r);groups[r['kind']].append(r)
    dump('placement.csv',proof)
    assert len(proof)==1422 and len(groups['legacy915'])==915
    def stats(rr):
        return dict(n=len(rr),both6=sum(min(int(r['C0']),int(r['C1']))>=6 for r in rr),
           both12=sum(min(int(r['C0']),int(r['C1']))>=12 for r in rr),continuous1=0,even_retimed1=0,
           dirty_min=min(r['dirty_idle']for r in rr),dirty_max=max(r['dirty_idle']for r in rr))
    rr=groups['legacy915']
    repeats={s:stats([r for r in rr if r['stage']==s])for s in ('converter_return','synthesis_return','terminal_return')}
    # Exact two-toggle dirty primitive and counterexample to discarding the pad.
    dirty_bad=0
    for x,y,d0,p0,p1 in itertools.product((0,1),repeat=5):
        d=d0;v=p0^d;d^=x&y;v^=d;w=p1^d;d^=x&y;w^=d
        assert (v,w,d)==(p0^(x&y),p1^(x&y),d0)
        dirty_bad+=int((d0^(x&y))!=(x&y))
    # Stage costs and exact cross-boundary capacity certificates.
    budgets={};B=[];mid=int(sigs['chien']['peak_op'])
    for s in ('extract','terminal','synthesis','converter'):
        u=s+'_return'
        assert int(sigs[s]['stop'])<=mid<int(sigs[u]['start'])
        budgets[s]=dict(forward=stages[s],reverse=stages[u],extra=stages[u]-stages[s],crossing_Q=0,witness=mid)
    for k in range(33):
        a0=34-k
        B.append(dict(return_slot=k,forward=42*(a0+2),reverse=42*a0+338,excess=254,whole_checkpoint_qubits=24,
          six_bit_copy_qubits=6,copy_recompute_credit=15,copy_peak_Q=895,retained_across_scan=0))
    assert sum(r['forward']for r in B)==27720 and sum(r['reverse']for r in B)==36102
    dump('checkpoint.csv',B)
    # Compare exact old charged paths for the changed centre. Extract only Q-T gates charged on the matched three draws.
    centre=[v for v in C('evidence/release/detail/charged-paths')if v['stage']=='converter_return'and 'centre_outer154' in v['path']and '/scalar >' in v['path']]
    charged=[sum(int(r[label+'_gate_shots'])for r in centre)for label in ('default','A','B')]
    assert charged==[146*102400]*3 and sum(int(x['static']) for x in centre)==235
    cross=list(C('cross'));assert len(cross)==17
    assert [(int(r['first']),int(r['last']),int(r['output_scale']))for r in cross if r['ordered']=='False']==[(1915,1934,2055),(2765,2784,2055)]
    # Check all changed T ranges are disjoint, and the 8-step leaf still has the expected cost.
    assert 111138-109009==225+1904 and 204354-202131==319+1904
    core=J('centre');assert core['frame_T_each_way']==1904 and core['proposed_T']==4200 and J('leaf')['failures']==0
    credits=[dict(change='earlier f31 retirement and lift64',static=2,paired=2,origin='council49',peak=889),
             dict(change='virtual centre denominator forward',static=225-190,paired=225-190,origin='new',peak=889),
             dict(change='virtual centre denominator reverse',static=319-202,paired=84+146-202,origin='new',peak=889),
             dict(change='suffix encoding in both frame loops',static=0,paired=0,origin='new',peak=865)]
    saving=sum(r['paired']for r in credits);static=sum(r['static']for r in credits)
    assert (saving,static)==(65,154)
    raw=327814-static
    # Structural DAG cover checks.
    nodes=edges=T=nops=0
    for x,y in zip(C('nodes'),C('dependencies'),strict=True):
        assert int(x['node'])==int(y['node'])==nodes and int(x['start'])==nops
        parents=list(map(int,y['inputs'].split()));assert all(0<=j<nodes for j in parents)
        assert sum(int(y[z]) for z in ('CCX','CCZ','CSWAP'))==int(x['T_stop'])-int(x['T_first'])
        assert sum(int(v)for k,v in y.items()if k not in ('node','inputs'))==int(x['stop'])-nops
        T+=int(x['T_stop'])-int(x['T_first']);nops=int(x['stop']);edges+=len(parents);nodes+=1
    assert T==327469 and nops==t and J('proof')['failed']==0
    h=J('chien');assert h['capacities'][0]['checks']==255 and h['tested']['indicator_checks']==60390
    width_groups={s:dict(n=len(v),wide_Q=count(r['wide_Q']for r in v),available_after_peak=count(r['through_slack']for r in v),
                 inv_entry_clean=count(int(r['inv_C'])for r in v),dirty_range=[min(r['dirty_idle']for r in v),max(r['dirty_idle']for r in v)],**budget(v))for s,v in sites_by.items()}
    dst=dict(status='isolated source prototypes, archived input trace only, no candidate build or score',inputs=inputs,
        baseline=dict(Q=q,static_T=T,ops=t,official_mean_T=total,official_B=a['mean_cost']/1e9,price_per_gate=factor,known_selected_failure='weight 31 in #47 RESULTS.md'),
        charged_projection=dict(credits=credits,total_static=static,new_static=152,total_paired=saving,new_paired=63,conditional_on_unchanged_lowering_and_charges=True,old_centre_return_scalar_gate_shots=charged,
          projected_raw_T=raw,projected_lowered_T=raw-345,projected_mean_T=total-saving,projected_B=(total-saving)*factor/1e9,
          needed={str(x):math.floor(total-x*1e9/factor)+1 for x in (304.332,300,299)},remaining={str(x):math.floor(total-x*1e9/factor)+1-saving for x in (304.332,300,299)},full_release_delta_measured=None),
        live=dict(model='all-branch zero certificates plus nonzero witnesses, phase-only contracts on 121 return scopes',RLE=nrle,proved_states=exact,unresolved_ops=t-exact,
          scan=J('scan_stats'),stages=st,sites=width_groups,wide_total=budget(sites),interval_max_exact=True,all_legacy_endpoints_exact=True,
          inv_entries_clean=count(int(r['inv_C'])for r in sites),peak_slack=count(r['through_slack']for r in sites),legacy=stats(rr),by_stage=repeats,
          all_repeats=count(r['kind'] for r in proof),postpone_or_advance_successes=0,dirty=dict(two_toggle_cases=32,missing_pad_failures=dirty_bad,gain=0)),
        chien=h,ir=dict(nodes=nodes,edges=edges,T=T,ops=nops,proof=J('proof'),stars=J('stars'),fanout=J('fanout'),ordered_duplicates=15,
           proportional_pairs=[x for x in cross if x['ordered']=='False'],centre=core,leaf=J('leaf'),retime=J('retime')),
        checkpoints=dict(stages=budgets,total_return_extra=sum(v['extra']for v in budgets.values()),max_new_persistent_bits_across_Chien=0,
           copy_only_npclose_gross=495,copy_only_peak=895,static_gain_through_scan=0),
        patch={p:digest(p)for p in ('combined.diff','leaf.diff','early_flag.diff')})
    Path('RESULTS.json').write_text(json.dumps(dst,indent=2)+'\n')
    print(dst['charged_projection']);print(dst['checkpoints']);print(width_groups)
if __name__=='__main__':main()
