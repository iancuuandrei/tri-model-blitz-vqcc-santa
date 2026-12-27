# SPDX-License-Identifier: Apache-2.0
"""The release ledger, never the interim build. Recomputes strict score thresholds."""
import io,json,math,hashlib,csv,collections
from zipfile import ZipFile
from field import *

def run():
    with (BASE/'source.zip').open('rb') as h:
        sha=hashlib.file_digest(h,'sha256').hexdigest()
    assert sha=='7ff5af6fe753b63a8f8d2bf8ace4601648c5c0135c677452fd42eb9558dc365a'
    with ZipFile(BASE/'evidence.zip') as z:
        def read(name):return z.read('release/'+name).decode()
        def rows(name):return csv.DictReader(io.StringIO(read(name)))
        def obj(name):return json.loads(read(name))
        rec=obj('draws/official.json')
        st={r['stage']:float(r['mean'])for r in rows('draws/official_stages.csv')}
        paths=list(rows('detail/charged-paths.csv'))
        slots=list(rows('accounting/synthesis_slots.csv'))
        qs=list(rows('accounting/quotient_sites.csv'))
        counters=read('cache11/counts.txt').splitlines()
        lowers=obj('stack/lowering.json')
        raw=obj('stack/calls.json')
    assert all(r['status']=='PASS' and r['num_qubits']==889 and r['verified_shots']==102400 and
               r['value_errors']==r['phase_errors']==0 for r in rec['draws'])
    assert len(rec['draws'])==3
    T=sum(x['toffoli_count']for x in rec['draws'])/3
    eps=-math.expm1(-128*math.log(2)/102400)
    R=-math.log(2)/math.log(.5+2*math.sqrt(eps))
    def score(q,t):return R*q*q*t/1e9
    B=score(889,T)
    assert abs(B-rec['mean_score']/1e9)<1e-8
    raw_t=sum(x['static_T']for x in raw)
    post_t=raw_t-315-lowers['retain']['toffolis_saved']-lowers['merged']-sum(lowers['cached'].values())
    assert post_t==327469
    amount=collections.defaultdict(float)
    term=collections.defaultdict(float)
    for r in paths:
        t=sum(int(r[s+'_gate_shots']) for s in ('default','A','B'))/307200
        amount[r['stage']+' / '+r['group']]+=t
        if r['stage'] in ('terminal','terminal_return'):
            pp=r['path'].split(' > ')
            a=next((x for x in pp if x.startswith('endnode.py:')),pp[-1])
            raise ArithmeticError('terminal path already counted in detail ledger')
    for call in raw:
        if call['stage'] in ('terminal','terminal_return'):
            pp=call['path'].split(' > ')
            a=next((x for x in pp if x.startswith('endnode.py:')),pp[-1])
            term[call['stage']+' / '+a]+=call['static_T']
    assert len(slots)==33 and all(int(r['extra_static'])==254 for r in slots)
    assert len(qs)==32 and all(int(q['streamed'])==218 for q in qs)
    goals=[B,304.332,303,302,300,299,298,296]
    curve=[]
    for q in [889,890,895,900,901,907,913]:
        curve.append(dict(Q=q,flat_score=score(q,T),
           strict_savings=[max(0,math.floor(T-goal*1e9/(R*q*q)+1e-7)+1)for goal in goals]))
    # No extra helpers. The placement post-pass has five old cache credits in changed intervals.
    # Preserve the nonoverlapping border, seven jets, and terminal-only lowering.
    saved=87+186+168+104-5
    assert saved==540
    cnt={l.split()[0]:int(l.split()[-1])for l in counters if 'duplicates' in l}
    bare=sum(cnt[s]for s in ('synthesis_return','converter_return','terminal_return'))
    assert bare==915
    s1=st['extract']+st['terminal']+st['terminal_return']+st['extract_return']
    s3=st['converter']+st['converter_return']
    assert abs(s1+s3+st['synthesis']+st['synthesis_return']+st['chien']-T)<1e-6
    return dict(source_sha256=sha,raw_t=raw_t,post_t=post_t,T=T,R=R,score=B,stages=st,
        extras={k:st[k+'_return']-st[k] for k in ('synthesis','extract','terminal','converter')},
        S1=s1,S3=s3,gap_to_brief=[s1-122342,s3-82789],paths=amount,terminal=term,
        projection_savings=saved,projected_static_T=post_t-saved,
        conditional_projection=score(889,T-saved),conditional_T=T-saved,
        goals=goals,pareto=curve,duplicates=cnt,score_895_all_repeats=score(895,T-bare),
        score_901_all_repeats=score(901,T-bare),
        savings_cases={str(x):score(889,T-x)for x in (4500,5000,8000,10000,12000)})
if __name__=='__main__':print(json.dumps(run(),indent=2))

