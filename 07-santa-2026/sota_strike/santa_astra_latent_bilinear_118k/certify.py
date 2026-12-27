"""Create the submission from private sources first, and only then audit it.

The numeric oracle has no part in program generation, scheduling or selection.
"""
from campaign import *
from collections import defaultdict
def values(a,b):
    return len(a&b)/max(1,len(a|b))
def make(files,group):
    choices=[]
    for f in files:
        d=read(f)
        assert set(d)==set(P)
        choices.append((str(f),d))
    return {i:min(((source,d[i]) for source,d in choices),key=lambda x:len(x[1])) for i in P}
def audit(d,reference):
    result={}
    for name,pub in reference.items():
        union={v['sha256'] for v in pub.values()}
        same=[k for k,p in d.items() if digest(p)==pub[k]['sha256']]
        anymatch=[k for k,p in d.items() if digest(p) in union]
        result[name]=dict(same_id=len(same),any_id=len(anymatch),any_match_ids=anymatch)
    return result
def load_plan():
    ans={}
    with open('decisions.txt') as f:
        for i in P:
            line=f.readline().split();assert line[0]==i
            ans[i]=[f.readline().split() for t in P[i][1]]
    return ans
def product_hits(ops,plan,t):
    made=set()
    for j,item in enumerate(plan):
        typ=item[0]
        if typ not in ('M','H'):continue
        a,b,c,parent,s,d,q=map(int,item[1:])
        if ('*',min(a,b),max(a,b),a*b) not in ops:continue
        v=a*b
        if c:
            if ('*',min(v,c),max(v,c),v*c) not in ops:continue
            v*=c
        def found(a,d):
            if d==0:return True
            return ('+',min(a,d),max(a,d),a+d) in ops if d>0 else ('-',a,-d,a+d) in ops
        if not found(v,s):continue
        v+=s
        if q>1:
            if ('*',min(q,v),max(q,v),q*v) not in ops:continue
            v*=q
        if found(v,d) and v+d==t[j]:made.add(j)
    return len(made)
def measure(d,ref):
    dif={i:len(p)-ref[i]['length'] for i,p in d.items()}
    return dict(puzzles=len(d),score=total(d),beats=sum(v<0 for v in dif.values()),
                ties=sum(v==0 for v in dif.values()),losses=sum(v>0 for v in dif.values()),
                beating_ids=[i for i,v in dif.items() if v<0])
def hash_file(name):
    return hashlib.sha256(Path(name).read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--warm',nargs='+',default=['base2.csv'])
    parser.add_argument('--fresh',nargs='+',default=['fresh.csv'])
    args=parser.parse_args()
    w=read(wave);e=read(steiner);init=read('start.csv')
    plans=load_plan()
    warm=make(args.warm,'warm');fresh=make(args.fresh,'fresh')
    final={};raw={};products={};distinct={};log=[];sources=Counter()
    for k in P:
        pz=P[k]
        wp,fp=warm[k][1],fresh[k][1]
        wo,ws=replay(pz,wp)
        fo,fs=replay(pz,fp)
        base_ops,base_seq=replay(pz,w[k])
        alt_ops,alt_seq=replay(pz,e[k])
        # Normalize commutative operands. Register reuse cannot hide overlap.
        dag=max(values(fo,base_ops),values(fo,alt_ops))
        starts=set(pz[0])|set(pz[1])
        mid=set(fs)-starts
        helpers=max(values(mid,set(base_seq)-starts),values(mid,set(alt_seq)-starts))
        low=dag<.5 and helpers<.5
        raw[k]=fp
        if low:distinct[k]=fp
        hits=product_hits(fo,plans[k],pz[1])
        if hits:products[k]=fp
        use_fresh=low and (len(fp)<len(wp) or (len(fp)==len(wp) and hits>0))
        file,p=fresh[k] if use_fresh else warm[k]
        assert len(p)<=len(init[k])
        if not use_fresh:
            if p==w[k]:file=wave.name
            elif p==e[k]:file=steiner.name
            else:
                for candidate in ('base1.csv','base2.csv',*args.warm):
                    if candidate not in history:history[candidate]=read(candidate)
                    if p==history[candidate][k]:
                        file=candidate;break
        sources[file]+=1
        final[k]=p
        log.append(dict(id=k,wave1=len(w[k]),steiner=len(e[k]),initial_min=len(init[k]),warm=len(wp),fresh=len(fp),selected=len(p),source=file,
                        selected_fresh=int(use_fresh),scratch_file=fresh[k][0],scratch_products=hits,dag_jaccard=f'{dag:.8f}',helper_jaccard=f'{helpers:.8f}',
                        scratch_under_half=int(low),scratch_sha256=digest(fp),selected_sha256=digest(p)))
    out='submission_latent_bilinear_cleanroom.csv';fr='from_scratch_latent.csv'
    write(out,final);write(fr,raw)
    assert read(out)==final and read(fr)==raw
    # Public data are only consulted after both CSVs have been frozen.
    reference=json.loads(Path('audit_reference.json').read_text());ref=reference['zikuanqi']
    assert all(set(r)==set(P) for r in reference.values())
    for r in log:r['public_length']=ref[r['id']]['length']
    with open('provenance.csv','w',newline='') as f:
        csvw=csv.DictWriter(f,fieldnames=log[0].keys());csvw.writeheader();csvw.writerows(log)
    h={k for k in P if len(init[k])>=150};hov={k for k in h if len(init[k])>ref[k]['length']}
    def diff(keys):
        return dict(n=len(keys),initial=sum(len(init[k]) for k in keys),score=sum(len(final[k]) for k in keys),public_length=sum(ref[k]['length'] for k in keys),fresh_score=sum(len(raw[k]) for k in keys))
    result=dict(final=measure(final,ref),fresh=measure(raw,ref),fresh_with_explicit_products=measure(products,ref),fresh_under_half=measure(distinct,ref),
                fresh_product_and_under_half=measure({k:v for k,v in products.items() if k in distinct},ref),
                final_overlap=audit(final,reference),fresh_overlap=audit(raw,reference),files={str(f):hash_file(f) for f in (inputs,wave,steiner,out,fr)},
                sources=dict(sources),initial=total(init),wave1=total(w),steiner=total(e),public_length=sum(row['length'] for row in ref.values()),
                better_than_wave1=sum(len(final[i])<len(w[i]) for i in P),better_than_initial=sum(len(final[i])<len(init[i]) for i in P),
                fresh_selected=sum(r['selected_fresh'] for r in log),fresh_better_than_initial=sum(len(raw[i])<len(init[i]) for i in P),
                fresh_scheduled_products=sum(r['scratch_products'] for r in log),at_least_150=diff(h),high_gap=diff(hov),initial_below_150=diff(set(P)-h),
                mean_dag_jaccard=sum(float(r['dag_jaccard']) for r in log)/len(log),mean_helpers_jaccard=sum(float(r['helper_jaccard']) for r in log)/len(log))
    for k in ['all.stats','cover','fresh_build']:
        rows=list(csv.DictReader(open(k+'.csv')))
        assert len(rows)==len(P)
        result[k]={key:sum(int(r[key]) for r in rows) for key in rows[0] if key not in ('id','seconds','mode','objective')}
        if k=='all.stats':
            for key,ids in [('long_structure',h),('short_structure',set(P)-h)]:
                result[key]={v:sum(int(r[v]) for r in rows if r['id'] in ids) for v in ['targets','by_pair','narrow','narrow_both_reused','both_reused','perturbed']}
    result['final_fresh_with_products']=[r['id'] for r in log if r['selected_fresh'] and r['scratch_products']]
    result['final_fresh_ids']=[r['id'] for r in log if r['selected_fresh']]
    result['final_fresh_strict_gain']=[r['id'] for r in log if r['selected_fresh'] and r['fresh']<r['warm']]
    result['warm_score']=sum(r['warm'] for r in log)
    result['fresh_gain_over_warm']=sum(r['warm']-r['selected'] for r in log)
    result['baseline_with_plan_products']=sum(product_hits(replay(P[k],init[k])[0],plans[k],P[k][1]) for k in P)
    result['selected_with_plan_products']=sum(product_hits(replay(P[k],final[k])[0],plans[k],P[k][1]) for k in P)
    Path('audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('files',)},indent=1))
    assert all(not d['any_id'] for d in result['final_overlap'].values())
    assert total(final)<138692
history={}
if __name__=='__main__':main()

