# SPDX-License-Identifier: Apache-2.0
"""Independent audit of both historical programs. No import from Santa Lab or #73.
Works in reverse time: each producer inherits its unique successor's region.
All counts are derived from raw programs and official puzzle numbers first.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent

from budget import PROJECT, check_rss,sha
import csv,math,hashlib,itertools,json,statistics,collections
from collections import Counter,defaultdict
from fractions import Fraction
P=PROJECT
S=P/'sota_strike/santa_astra73_shared_dag_sub122k'
F=S/'family.json';DATA=P/'data/official/puzzles.csv'
IN={'A':S/'submission_best_frontier.csv','B':S/'submission_from_scratch.csv'}
LAB=ROOT/'lab';REPLAY=ROOT/'replay'
LIMIT=131072
def get(path):
    with open(path,encoding='utf-8-sig',newline='')as f:
        csv.field_size_limit(2*LIMIT)
        return list(csv.DictReader(f))
def keyed(path):
    lst=get(path);d={r['id']:r for r in lst};assert len(d)==len(lst)
    return d
def write_csv(name,rows):
    with open(ROOT/name,'w',encoding='utf-8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def graph(p,body):
    assert isinstance(body,str) and len(body.encode('utf-8'))<=LIMIT
    cap=int(p['registers']);lim=int(p['value_limit']);assert cap==48
    start=json.loads(p['starting_values']);goals=set(json.loads(p['targets']));need=goals-set(start)
    registers={i:(a,-i-1) for i,a in enumerate(start)}
    ops=json.loads(body);assert type(ops)==list and len(ops)<=4096
    edges=[];out=[[] for _ in ops];pins=set();values=[];hist=defaultdict(list)
    for i,op in enumerate(ops):
        assert type(op)==list and len(op)==4
        o,l,r,d=op;assert o in ('+','-','*','/') and all(type(z)==int and 0<=z<cap for z in [l,r,d])
        a,u=registers[l];b,v=registers[r]
        if o=='+':h=a+b
        elif o=='-':h=a-b
        elif o=='*':h=a*b
        else:h,rem=divmod(a,b);assert rem==0
        assert type(h)==int and 1<=h<=lim
        if h in need:pins.add(i);need.remove(h)
        values.append(h);hist[h].append(i)
        edges.append((u,v))
        if u>=0:out[u].append(i)
        if v>=0:out[v].append(i)
        registers[d]=(h,i)
    assert not need
    return [op[0] for op in ops],edges,out,pins,values,lim,hist
def zones(g,protected=False,multiple=False):
    op,parents,uses,pins,values,lim,hist=g
    roots=[None]*len(op);depth=[0]*len(op);steps=[0]*len(op)
    groups=defaultdict(list)
    for i in reversed(range(len(op))):
        readers=uses[i] if multiple else set(uses[i])
        if len(readers)!=1 or (protected and i in pins):
            roots[i]=i;depth[i]=int(op[i]=='*');steps[i]=1
        else:
            z=next(iter(readers));roots[i]=roots[z];depth[i]=depth[z]+int(op[i]=='*');steps[i]=steps[z]+1
        groups[roots[i]].append(i)
    out={}
    for i,c in groups.items():
        name='pin' if protected and i in pins else ('shared' if uses[i] else 'sink')
        shape='fork' if any(len({z for z in parents[u] if z>=0 and roots[z]==i})>1 for u in c) else 'chain'
        height=max(steps[u]for u in c)
        assert (shape=='chain')==(height==len(c))
        m=[a for a in c if op[a]=='*']
        pair=sum(y in m for a in m for y in set(parents[a]))
        out[i]=(name,shape,len(c),height,len(m),pair,max(depth[u] for u in c))
    assert sum(t[2] for t in out.values())==len(op)
    return out,groups
def metrics(g,z,groups):
    op,parents,uses,pins,values,lim,hist=g
    large={k:v for k,v in z.items() if v[2]>=6}
    deep={k:v for k,v in large.items() if v[-1]>=3}
    return dict(n=len(z),big=len(large),mass=sum(x[2] for x in large.values()),excess=sum(x[2]-5 for x in large.values()),
        m3=sum(x[4]>=3 for x in large.values()),m5=sum(x[4]>=5 for x in large.values()),
        deep=len(deep),d_mass=sum(x[2] for x in deep.values()),no_adjacent=sum(x[5]==0 for x in deep.values()),
        rows=int(bool(deep)),private_obligations=sum(z in pins and z!=i for i in deep for z in groups[i]),
        internal_targets=sum(any(z in pins and z!=i for z in groups[i]) for i in deep),
        multioutput=sum(z in pins and len(uses[z])>0 for z in deep))
def structural(g):
    op,parents,uses,pins,values,lim,hist=g
    groups=defaultdict(list);owners={};c=Counter();existing=defaultdict(set)
    for i in reversed(range(len(op))):
        if op[i]!='*':
            a,b=parents[i]
            if op[i] in ('+','-') and a!=b and min(a,b)>=0 and op[a]==op[b]=='*' and set(parents[a]).intersection(parents[b]):
                c['shared_factor']+=1;c['both_single_consumer']+=int(len(set(uses[a]))==len(set(uses[b]))==1)
            continue
        top=owners[uses[i][0]] if len(set(uses[i]))==1 and op[uses[i][0]]=='*' else i
        groups[top].append(i);owners[i]=top;existing[tuple(sorted(parents[i]))].add(i)
    pairs=Counter()
    for root,sub in groups.items():
        if len(sub)<2:continue
        if any(len(uses[z])>1 for z in sub if z!=root):
            c['excluded_internal_repetitions']+=1;continue
        c['groups']+=1
        leaves=sorted([u for z in sub for u in parents[z] if u not in sub])
        combos=set(itertools.combinations(leaves,2))
        c['groups_matching_existing_pair']+=int(any(existing.get(t,set())-set(sub) for t in combos))
        pairs.update(t for t in combos if t not in existing)
    c['novel_pairs_found_in_multiple_groups']=sum(n>1 for n in pairs.values())
    return c
def census(g):
    op,pa,uses,pins,val,L,h=g
    # Propagate the target region above, but drop paths reaching non-target roots.
    regions,groups=zones(g,True,True)
    pvt=sum(len(groups[p]) for p in pins)
    return dict(L=len(op),m=len(pins),private=pvt,upperhalf2=sum(
        a*a>=L and len(set(uses[i]))>=2 and i not in pins for i,a in enumerate(val)),
        mul=op.count('*'),target_consumed=sum(len(uses[i])>0 for i in pins),
        target_consumed_single=sum(len(set(uses[i]))==1 for i in pins),
        multi_production=sum(len(h[val[i]])>1 for i in pins),sinks=sum(not a for a in uses))
def matched(C):
    result=[]
    for d in (2,3,4):
        H={}
        for tr in 'AB':
            vals=defaultdict(list)
            for i,z in C[tr].items():
                for typ,shape,n,height,m,adj,dpt in z.values():
                    if 6<=n<=10:vals[(i,n,typ,shape)[:d]].append(int(dpt>=3))
            H[tr]=vals
        keys=H['A'].keys()&H['B'].keys();weights={k:min(len(H[t][k])for t in 'AB')for k in keys}
        tot=sum(weights.values());avg={t:sum(Fraction(sum(v[k])*weights[k],len(v[k])) for k in keys)/tot for t,v in H.items()}
        result.append(dict(group_keys=d,overlap_rows=len({k[0] for k in keys}),weight=tot,cells=len(keys),
            A_pct=100*float(avg['A']),B_pct=100*float(avg['B']),A_exact=str(avg['A']),B_exact=str(avg['B'])))
    return result
def exact_match(files,data):
    seen=0
    for uid,z in data.items():
        assert files[uid]==z,(uid,files[uid],z)
        seen+=len(z)
    return seen
def main():
    fam=json.loads(F.read_text(encoding='utf-8-sig'));puz=keyed(DATA)
    assert set(fam)==set(puz) and len(puz)==1000
    cohort={i for i in fam if fam[i] in ('independent','mixed')}
    totals=defaultdict(Counter);raw={'A':{},'B':{}};pin={'A':{},'B':{}};details=defaultdict(dict)
    controls=Counter();audit={};case={};cases=[];singles=[]
    for tag in 'BA':
        disk=keyed(IN[tag]);assert set(disk)==set(puz)
        for i in sorted(puz):
            g=graph(puz[i],disk[i]['program']);a,ag=zones(g);b,bg=zones(g,True);e,eg=zones(g,False,True)
            f=census(g);t=details[i];t['id']=i;t['family']=fam[i];t.update({tag+'_'+k:z for k,z in f.items()})
            totals[tag+'_'+fam[i]].update(f);totals[tag+'_all'].update(f)
            if i not in cohort:continue
            raw[tag][i]=a;pin[tag][i]=b
            for typ,q,r in [('raw',a,ag),('pinned',b,bg),('edges',e,eg)]:
                m=metrics(g,q,r);totals[tag+'_'+typ].update(m)
                t.update({tag+'_'+typ+'_'+k:z for k,z in m.items()})
            totals[tag+'_cohort'].update(f)
            if tag=='B':
                controls.update(structural(g))
                for u,v in a.items():
                    typ,shape,n,ht,m,adj,d=v
                    if n>=6 and d>=3:
                        markers=sorted(set(ag[u])&g[3]-{u})
                        q=b[u];assert q[2]<=n
                        cases.append(dict(id=i,root_pc=u,raw_size=n,raw_depth=d,protected_count=len(markers),
                            internal_pins=' '.join(map(str,markers)),pinned_size=q[2],pinned_depth=q[6],
                            retains_signal=int(q[2]>=6 and q[6]>=3),terminal=int(not g[2][u]),root_is_target=int(u in g[3])))
                if i=='scored_0744':
                    op,par,uses,pins,z,L,h=g
                    u=150;v=z[22]+z[41]*z[129];hv=z[22]*z[20];m=hv*v
                    assert z[u]==z[89]*(m-z[2])
                    case=dict(id=i,ops=f['L'],writes_terminal=f['sinks'],noninitial_targets=f['m'],
                        targets_consumed=f['target_consumed'],target_pcs=sorted(pins),node_150=z[u],node_150_is_target=u in pins,
                        cone=sorted(ag[u]),internal_targets=sorted(set(ag[u])&pins-{u}),h=hv,h_writes=h.get(hv,[]),
                        x=v,intermediate=m,value_limit=L,arithmetic_in_range=max(hv,m)<=L,
                        region=a[u],pinned_region=b[u])
    assert len(cohort)==492
    # Only now read the provided reports. Cross-compare every cone and each
    # numeric metric used in the paper rather than checking just total lengths.
    refs=keyed(P/'sota_strike/santa_astra_ultra_research_118k/results/anatomy.csv')
    assert set(refs)==set(puz)
    mismatch=Counter();tested=0
    for i,row in details.items():
        for tag in 'AB':
            for key in ('L','m','mul','private','upperhalf2'):
                col=tag+'_'+key;tested+=1
                if row[col]!=int(refs[i][col]):mismatch[col]+=1
    audit['anatomy_cells_checked']=tested;audit['anatomy_discrepancies']=dict(mismatch)
    for tag in 'AB':
        for name,c in [('raw',raw),('pinned',pin)]:
            disk=defaultdict(dict)
            for r in get(REPLAY/(('' if name=='raw' else 'pinned_')+'cones_'+tag+'.csv')):
                if r['id'] not in cohort:continue
                idx=int(r['root_pc']);assert idx not in disk[r['id']]
                disk[r['id']][idx]=(r['root_type'],r['shape'],*(int(r[z]) for z in ['size','height','multiplications','direct_private_mul_edges','mul_depth']))
            audit[name+'_'+tag+'_cones_identical']=exact_match(disk,c[tag])
    t=[details[i] for i in sorted(cohort)]
    masks=[]
    for label in ('raw','pinned'):
        selected=[r for r in t if r['B_'+label+'_deep']]
        masks.append(set(z['id']for z in selected))
        audit[label+'_subgroup']=dict(count=len(selected),B_more_private=sum(r['B_private']>r['A_private']for r in selected),
             delta_L=sum(r['B_L']-r['A_L']for r in selected),delta_private=sum(r['B_private']-r['A_private']for r in selected))
    audit['longer_rows']=sum(r['B_L']>r['A_L']for r in t)
    audit['longer_but_no_more_mass']=sum(r['B_L']>r['A_L'] and r['B_raw_mass']<=r['A_raw_mass']for r in t)
    audit['lost_signal_ids']=sorted(masks[0]-masks[1]);audit['new_signal_ids']=sorted(masks[1]-masks[0])
    pilot=get(LAB/'pilot_B.csv')
    assert {r['id']for r in pilot}==cohort and len(pilot)==len(cohort)
    group=defaultdict(Counter);control_pairs=[];debug=[]
    for j,r in enumerate(pilot):
        i=r['id'];d=details[i]
        rr=sorted([(t[2],k)for k,t in raw['B'][i].items() if t[2]>=6 and t[6]>=3],reverse=True)
        assert r['candidate_root_pc']==' '.join(str(k) for _,k in rr) and int(r['count'])==len(rr)
        assert int(r['ops'])==d['B_L'] and int(r['deep_ops'])==sum(n for n,k in rr) and r['family']==fam[i]
        b=d['B_pinned_deep']
        group[r['split']+'_'+r['role']].update(dict(rows=1,retained_rows=int(bool(b)),ops=d['B_L'],pinned_mass=d['B_pinned_d_mass'],raw_mass=int(r['deep_ops']),raw_count=len(rr),pinned_count=b))
        if r['split']=='debug':debug.append({k:d[k] for k in ('id','B_L','B_raw_deep','B_pinned_deep','B_raw_d_mass','B_pinned_d_mass','B_raw_internal_targets')})
        if r['role']=='control' and r['split']!='reserve':
            z=pilot[j-1];assert r['family']==z['family'] and z['role']=='depth3'
            control_pairs.append(dict(phase=r['split'],signal=z['id'],control=i,difference=int(z['ops'])-int(r['ops'])))
    dr=[abs(x['difference'])for x in control_pairs]
    audit['pairing']=dict(count=len(dr),mean_abs=statistics.mean(dr),median_abs=statistics.median(dr),max_abs=max(dr),same_length=dr.count(0),abs_over_10=sum(i>10 for i in dr))
    audit['matched_raw']=matched(raw);audit['matched_pinned']=matched(pin)
    audit['root_continuity']=dict(count=len(cases),unchanged=sum(r['raw_size']==r['pinned_size'] for r in cases),
          still_deep=sum(r['retains_signal']for r in cases),lost=sum(1-r['retains_signal'] for r in cases),
          majority_output=sum(r['root_is_target']for r in cases),root_terminal=sum(r['terminal']for r in cases))
    rec=dict(tracks={k:sha(p) for k,p in IN.items()},data=sha(DATA),families=sha(F),official_domain=len(puz),
       cohort=len(cohort),counters=dict(totals),structure=controls,comparison=audit,splits=dict(group),debug=debug,example=case,peak=check_rss())
    write_csv('individual_metrics.csv',t);write_csv('root_survival.csv',cases);write_csv('control_pairs.csv',control_pairs)
    (ROOT/'audit.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for k in ('A_cohort','B_cohort','A_raw','B_raw','A_pinned','B_pinned'):print(k,dict(totals[k]))
    print(audit['raw_subgroup'],audit['pinned_subgroup'],audit['root_continuity'],audit['pairing'],mismatch)
    print(case,check_rss())
if __name__=='__main__':main()
