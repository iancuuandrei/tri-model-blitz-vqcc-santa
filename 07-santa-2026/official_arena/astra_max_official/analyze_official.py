"""Replay actual submissions and infer the missing scored labels from practice.
Standard library only. Run from this directory. Never modifies the inputs.
"""
import argparse, csv, hashlib, json, math, statistics as stats
from collections import Counter, defaultdict
from pathlib import Path
from itertools import combinations

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/official'
FUSED = ROOT / 'results/official/sub_official_fused_v1.csv'
csv.field_size_limit(1 << 21)

def read(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f, strict=True))

def write(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def structure(r):
    s, t, limit = json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit'])
    n=len(t)
    bits = [x.bit_length() for x in t]
    assert len(set(t))==n and t==sorted(t) and int(r['registers'])==48
    assert min(s+t)>=1 and max(s+t)<=limit<=10**18
    lb = len(set(t)-set(s))
    if 'lower_bound' in r:
        assert int(r['lower_bound']) == lb
    tier = 'easy' if limit <= 20 else 'hard' if n>=28 else 'medium'
    digits=Counter(len(str(x)) for x in t)
    # Concentration in decimal intervals from the labeled independent rows.
    bands=(12,15,18) if tier=='hard' else (6,9,12)
    concentration,band=max((digits[d],d) for d in bands)
    delta=Counter()
    close=affine=ratios=triples=gtrip=0
    common=Counter()
    T=set(t)
    for x,y in combinations(t,2):
        delta[y-x]+=1
        close+=y-x<=2048
        k=(y+x//2)//x
        affine+=2<=k<=2048 and abs(y-k*x)<=2048
        ratios+=y%x==0
        triples+=2*y-x in T
        gtrip+=y*y%x==0 and y*y//x in T
        g=math.gcd(x,y)
        if g>128: common[g]+=1
    # Finite differences on consecutive ordered samples, never extrapolated
    # across a large gap to infer a polynomial by unconstrained interpolation.
    dif=t[:]
    poly=0
    for degree in (1,2,3):
        dif=[b-a for a,b in zip(dif,dif[1:])]
        if len(dif)>=3 and len(set(dif))==1:
            poly=degree
            break
    recurrence=sum(x+y==z for x,y,z in zip(t,t[1:],t[2:]))
    smooth=0
    for v in t:
        for p in (2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97):
            while v%p==0:v//=p
        smooth+=v==1
    mod_hits,modulus=max((max(Counter(x%m for x in t).values()),m) for m in (7,11,13,17,19,23,29,31,37,43,53,64,97,127,256))
    in_band=[x for x in t if len(str(x))==band]
    distinct_clusters=len(in_band)-sum(y-x<=2048 for x,y in zip(in_band,in_band[1:]))
    bucket=next((str(b) for b in (1.01,1.1,1.5,2,3,4) if limit<=b*max(t)), 'above4')
    return dict(id=r['id'],tier=tier,design_tier=tier,label_source='practice' if 'family' in r else 'inferred',lower_bound=lb,n=n,starts=len(s),max_start=max(s),min_bits=bits[0],median_bits=stats.median(bits),max_bits=bits[-1],sum_bits=sum(bits),limit=limit,max_target=max(t),limit_ratio=round(limit/max(t),8),limit_ratio_upper=bucket,headroom=limit-max(t),decimal_band=band,band_count=concentration,band_clusters=distinct_clusters,close_pairs=close,small_affine_pairs=affine,exact_ratios=ratios,ap_triples=triples,gp_triples=gtrip,polynomial_degree=poly,fib_steps=recurrence,most_repeated_difference=max(delta.values(),default=0),common_gcd_pairs=sum(common.values()),smooth_97=smooth,modulus=modulus,mod_hits=mod_hits)

def distance(a,b):
    # Weighted Euclidean distance after domain scaling. Counts use rates to
    # avoid a target-count bias between medium practice and scored examples.
    z=sum(((a[k]-b[k])/scale)**2 for k,scale in (
        ('min_bits',4),('median_bits',5),('max_bits',9),('max_start',15),('starts',4)))
    for k,w in (('close_pairs',1.3),('smooth_97',1.2),('band_count',3.2),('exact_ratios',0.7),('common_gcd_pairs',0.4)):
        z+=((a[k]/a['n']-b[k]/b['n'])*w)**2
    return z

def infer(a,train):
    tier=a['tier']
    if tier=='easy':return 'tiny','bounded state space',''
    if a['band_count']==a['n'] and a['max_start']>(34 if tier=='hard' else 17):
        return 'independent','all targets in one decimal band and large seeds',''
    if tier=='hard' and a['band_count']==a['n']:
        return 'independent','all targets in one decimal band',''
    if tier=='hard' and a['band_count']>=a['n']//2:
        return 'mixed','dominant decimal band plus outliers',''
    if tier=='medium' and a['max_start']>17:
        return 'independent','large medium seeds',''
    if tier=='medium' and a['band_clusters']*2>=a['n'] and a['min_bits']>=14 and a['smooth_97']*2<a['n']:
        return 'mixed','dispersed decimal band plus outliers',''
    if tier=='medium' and a['min_bits']<=11 and a['median_bits']<=16:
        return 'multiplicative','small lower tail and median',''
    if tier=='medium' and a['close_pairs']>0:
        return 'shared','local offset pairs outside a dispersed band',''
    choices=('multiplicative','shared') if tier=='hard' else ('multiplicative','shared','mixed')
    neigh=sorted((distance(a,b),b['id'],b['family']) for b in train if a['id']!=b['id'] and b['tier']==tier and b['family'] in choices)
    votes=Counter()
    for d,_,f in neigh[:5]:votes[f]+=1/(d+0.12)
    label=max(votes,key=votes.get)
    return label,'weighted practice neighbors',' '.join(i for _,i,_ in neigh[:5])

def replay(puz, sub):
    rows=read(sub)
    assert list(rows[0])==['id','program']
    data={r['id']:r['program'] for r in rows}
    assert len(data)==len(rows)==len(puz) and set(data)=={r['id'] for r in puz}
    for r in puz:
        k=r['id']
        s=json.loads(r['starting_values']); t=set(json.loads(r['targets']));limit=int(r['value_limit'])
        reg=s+[None]*(48-len(s))
        raw=data[k]
        prog=json.loads(raw)
        assert type(prog)==list and len(prog)<=4096 and len(raw.encode())<=131072
        need=t-set(s); first=len(need);seen=set(s);ops=Counter();hi=len(s)-1; repeat=0; last=0
        for pc,inst in enumerate(prog,1):
            assert type(inst)==list and len(inst)==4
            op,a,b,c=inst
            assert op in ('+','-','*','/') and all(type(i)==int and 0<=i<48 for i in (a,b,c))
            x,y=reg[a],reg[b]
            assert x is not None and y is not None
            if op=='+':v=x+y
            elif op=='-':v=x-y
            elif op=='*':v=x*y
            else:
                assert x%y==0
                v=x//y
            assert 0<v<=limit,(k,pc,inst,v,limit)
            reg[c]=v;hi=max(hi,a,b,c);ops[op]+=1
            if v in need:last=pc
            need.discard(v)
            repeat+=v in seen;seen.add(v)
        assert not need,(k,need)
        yield dict(ops=len(prog),add=ops['+'],sub=ops['-'],mul=ops['*'],div=ops['/'],first_target_writes=first,overhead=len(prog)-first,repeated_values=repeat,trailing_ops=len(prog)-last,max_register=hi,cell_bytes=len(raw.encode()))

def aggregate(rows,keys):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    out=[]
    for group,g in sorted(groups.items()):
        row=dict(zip(keys,group));row['puzzles']=len(g)
        for k in ['n','lower_bound','ops','overhead','add','sub','mul','div','repeated_values','baseline_ops','saved']:
            if k in g[0]:row[k]=sum(r[k] for r in g)
        if 'ops' in g[0]:
            row['ops_per_puzzle']=round(row['ops']/len(g),3)
            row['bits_per_op']=round(sum(r['sum_bits'] for r in g)/max(1,row['ops']),3)
        out.append(row)
    return out

def publish(data,train,report):
    score=report['official']
    delta=report['baseline']-score
    labels=aggregate(data,['family'])
    combined=sum(r['ops'] for r in labels if r['family'] in ('independent','mixed'))
    body=[
        '# Santa 2026 calculator results',
        '',
        f"Local scored replay used **{score:,} instructions**. It saved {delta:,} ({delta/report['baseline']:.2%}) against the supplied fused submission, improving {report['improved_rows']} rows and regressing {report['regressed_rows']}.",
        '',
        f"The differences from the supplied 123,796 notebook and 118,811 leader are {score-123796:+,} and {score-118811:+,}. Lower wins. These comparison points came from the task. No Kaggle upload or live ranking is implied.",
        '',
        f"All 1,000 sample IDs matched. The largest program used {report['max_ops']:,} of 4,096 instructions and the largest decoded UTF-8 program used {report['max_cell_bytes']:,} of 131,072 bytes. The highest register index was {report['max_register']}. The replay checks every instruction, including any after full coverage.",
        '',
        '## Official instruction accounting',
        '',
        f"The 26,902 requested values include four already in initial registers. That leaves 26,898 mandatory first writes and {score-26898:,} other instructions. The independent and mixed groups account for {combined:,} instructions ({combined/score:.1%}).",
        '',
        '| Inferred family | Rows | First writes | Other writes | Add | Subtract | Multiply | Divide | Total | Saved |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in labels:
        body.append('| '+r['family']+' | '+' | '.join(f'{r[k]:,}' for k in ('puzzles','lower_bound','overhead','add','sub','mul','div','ops','saved'))+' |')
    body+=['',
        f"Only practice has family and tier labels. The rules use target counts, starting values, decimal bands, smoothness and clustering, then compare ambiguous cases with scaled practice neighbors. They matched {report['practice_loo_correct']} of 200 practice families when excluding the queried row from its neighbors. Rules and thresholds were developed on this same practice set. This diagnostic cannot certify official family labels.",
        '',
        'The ledger reports adjacent low-order finite differences, exact arithmetic and geometric triples, simple recurrence and small-affine matches, smoothness through 97, repeated differences, common factors, decimal bands and the largest same-residue count over a fixed list of moduli. A modular concentration alone does not establish a generator. Bits per operation divides the sum of target bit widths by program length. This descriptive ratio does not estimate entropy.',
        '',
        '## Practice labels and bounds',
        '',
        '| Practice family | Rows | Instructions | Lower bound | Excess |',
        '|---|---:|---:|---:|---:|']
    for r in aggregate(train,['family']):
        body.append('| '+r['family']+' | '+' | '.join(f'{r[k]:,}' for k in ('puzzles','ops','lower_bound','overhead'))+' |')
    lb=sum(r['lower_bound'] for r in train)
    body+= [f"| Total | 200 | {report['practice']:,} | {lb:,} | {report['practice']-lb:,} |",'',
        'The supplied lower bound counts missing targets. The tiny search is exact over available-value sets, so some optimal lengths exceed that bound. The larger searches are heuristic. No optimality claim applies to their scores.',
        '',
        '## Ten most expensive official rows',
        '',
        '| ID | Inferred family | Targets | Maximum bits | Instructions | Saved |',
        '|---|---|---:|---:|---:|---:|']
    for r in sorted(data,key=lambda x:(-x['ops'],x['id']))[:10]:
        body.append(f"| {r['id']} | {r['family']} | {r['n']} | {r['max_bits']} | {r['ops']} | {r['saved']} |")
    Path('RESULTS.md').write_text('\n'.join(body)+'\n',encoding='utf-8')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--official',type=Path,default=Path('submission_official_astra.csv'))
    parser.add_argument('--practice',type=Path,default=Path('submission_practice_astra.csv'))
    parser.add_argument('--baseline',type=Path,default=FUSED)
    args=parser.parse_args()
    practice=read(DATA/'practice_puzzles.csv'); official=read(DATA/'puzzles.csv')
    sample_ids=[r['id'] for r in read(DATA/'sample_submission.csv')]
    assert len(practice)==200 and len(official)==1000==len(set(sample_ids))==len(sample_ids)
    assert set(sample_ids)=={r['id'] for r in official}
    train=[]
    for r in practice:
        a=structure(r);a['family']=r['family'];assert a['tier']==r['design_tier'];train.append(a)
    for a in train:
        a['loo_family'],a['reason'],a['neighbors']=infer(a,train)
    good=sum(a['family']==a['loo_family'] for a in train)
    data=[]
    for r in official:
        a=structure(r)
        a['family'],a['reason'],a['neighbors']=infer(a,train)
        data.append(a)
    print('Practice leave-one-out family agreement',good,'/ 200. Official labels are inferred.')
    print('Practice errors',[(a['id'],a['family'],a['loo_family']) for a in train if a['family']!=a['loo_family']])
    def attach(rows,ps,path):
        stats=list(replay(ps,path))
        for a,b in zip(rows,stats,strict=True):a.update(b)
        print(path,'score',sum(a['ops'] for a in rows),'max ops',max(a['ops'] for a in rows),'max cell bytes',max(a['cell_bytes'] for a in rows),'register',max(a['max_register'] for a in rows))
    attach(train,practice,args.practice)
    attach(data,official,args.official)
    for a,b in zip(data,replay(official,args.baseline),strict=True):
        a['baseline_ops']=b['ops'];a['saved']=b['ops']-a['ops']
    for name,rows in [('official',data),('practice',train)]:
        write(name+'_ledger.csv',rows)
        for keys in (['family'],['family','tier'],['tier'],['max_bits'],['limit_ratio_upper'],['n']):
            out=aggregate(rows,keys)
            write(name+'_by_'+'_'.join(keys)+'.csv',out)
            if keys==['family']:
                for r in out:print(name,r)
        print('targets',sum(a['n'] for a in rows),'lower bound',sum(a['lower_bound'] for a in rows))
    score=sum(a['ops'] for a in data)
    assert sum(a['n'] for a in data)==26902 and sum(a['lower_bound'] for a in data)==26898
    report=dict(official=score,practice=sum(a['ops'] for a in train),gap_to_supplied_notebook=score-123796,gap_to_supplied_leader=score-118811,practice_loo_correct=good,sample_ids=1000,invalid=0,baseline=sum(a['baseline_ops'] for a in data),improved_rows=sum(a['saved']>0 for a in data),regressed_rows=sum(a['saved']<0 for a in data),max_ops=max(a['ops'] for a in data),max_cell_bytes=max(a['cell_bytes'] for a in data),max_register=max(a['max_register'] for a in data),sha256={str(x):digest(x) for x in [DATA/'puzzles.csv',DATA/'practice_puzzles.csv',DATA/'sample_submission.csv',args.baseline,args.official,args.practice]})
    Path('verification.json').write_text(json.dumps(report,indent=2)+'\n')
    publish(data,train,report)
    print(report)
if __name__=='__main__':main()

