"""Reproducible lower-bound ledger and read-only provenance checks."""
from bound import *
from fractions import Fraction
import zipfile
def independence(rows):
    echelon={}
    for v in rows:
        while v:
            k=v.bit_length()
            if k not in echelon:echelon[k]=v;break
            v^=echelon[k]
    return len(echelon)
def cell_rank(k):
    # Restrict to b=1 versus b=0. A linear output would have a constant
    # derivative. Eliminate the constant by subtracting the row for c=0.
    return independence(((k+c)^c)^k for c in range(k))
def serial():
    b=json.loads(pathlib.Path('bkm_more.json').read_text())['variants']['(26, 27, (7, 22), 1, 0)']
    rows=[]
    for j,w in zip(b['js'][1:],b['widths']):
        if j>9:break
        row=dict(j=j,m=w)
        for exponent,key,times in [(1,'two_pass',2),(2,'squared',1)]:
            k=((1<<j)+1)**exponent
            h=k.bit_length()
            rank=cell_rank(k)
            assert rank==h
            cells=max(0,w-h)
            row[key]=dict(k=k,width=h,rank=rank,charged_cells=cells,lower=times*cells*rank)
        rows.append(row)
    a=sum(d['two_pass']['lower'] for d in rows)
    b=sum(d['squared']['lower'] for d in rows)
    c=sum(min(d['two_pass']['lower'],d['squared']['lower']) for d in rows)
    return dict(rows=rows,forward_two=a,forward_squared=b,forward_choice=c,
                Q33_two_forward_only=33*a,Q33_choice_mirror=66*c,Q30_choice_mirror=60*c)
def support():
    t=WIN
    p,n,J,L,r=t
    masks=[np.zeros(1<<a,dtype=bool) for a,s,q in tables(*t)]
    for x in chunks():
        k,N0=scale(x)
        w=centre(p,0,0,r)-((N0*r)<<(p-24))
        h=np.zeros_like(x)
        for j,(a,s,ds) in enumerate(tables(*t)):
            b=(w>=0).astype(I)
            if s:idx=h>>(j-a)
            h=h*2+b
            if not s:idx=h
            masks[j][idx]=True
            w+=ds[idx]*((1-2*b) if s else 1)
    return [dict(j=j,total=len(v),used=int(v.sum())) for j,v in enumerate(masks)]
def provenance():
    b=pathlib.Path(r'D:\tri-model-blitz\04-google-quantum-vqcc')
    a=b.parent/'00-alphaevolve-arena'
    s=b/'sota_strike'
    refs=[b/'data/official/verifiers/invsqrt/verify_submission_invsqrt.py',
          s/'invsqrt_neon_grandfusion56_q36/METHOD.md',s/'invsqrt_neon_grandfusion56_q36/source.zip',
          s/'invsqrt_astra69_main_ho_cubic_q36/RESULTS.md',s/'invsqrt_astra69_main_ho_cubic_q36/source.zip',
          s/'invsqrt_fable52_reinvent_zerodiv/REINVENTION_DOSSIER.md']
    for group in ('ASTRA','FABLE','NEON'):
        refs.extend([a/f'council_invsqrt/ROUND3_{group}.md',a/f'council_invsqrt_v2/ROUND2_CONSENSUS_{group}.md'])
    for name in ['00_INDEX_AND_SCOREBOARD.md','03_INVSQRT_BIBLE.md','05_BIBLIORAFT_ESECURI_SI_TEORII.md','06_SUBAGENT_PLAYBOOK_AND_RESUME.md','ARCHIVE_LEDGER.json']:
        refs.append(a/'MASTER_ARCHIVE'/name)
    if not b.exists():return {}
    return {str(p):digest(p) for p in refs}
def audit():
    refs=provenance()
    dependencies=['common.py','digits.py','bound.py','audit.py']
    entries={}
    for name in ['scan','bounds','native','replay','bkm','bkm_more','prefix','suffix','dual','flat','cells']:
        f=name+'.json'
        d=json.loads(pathlib.Path(f).read_text())
        for s,h in d['sources'].items():assert digest(s)==h,(name,s)
        assert d['rss_bytes']<500000000
        dependencies.append(f)
        entries[name]=d['rss_bytes']
    priced=json.loads(pathlib.Path('native.json').read_text())
    gate=json.loads(pathlib.Path('replay.json').read_text())
    bounds=json.loads(pathlib.Path('bounds.json').read_text())
    assert priced['kmx_sha256']==gate['kmx_sha256']
    assert gate['count']==N and gate['fails']==0 and priced['Q']==35
    scan=json.loads(pathlib.Path('scan.json').read_text())['variants']
    assert scan[str(WIN)]['margin_units']==gate['margin_units']
    supp=support()
    assert all(v['used']==v['total'] for v in supp)
    sums=bounds['totals']
    z=serial()
    summary=dict(loaded_peak_rss_bytes=entries,numerical_variants=len(scan),
        passing_count=sum(v['fails']==0 for v in scan.values()),
        passing_without_wrap_count=sum(v['fails']==v['wraps']==0 for v in scan.values()),
        addresses=supp,serial_bound=z,
        target_budgets={q:{'primary':58583.97/q,'stretch':55000/q} for q in range(30,36)},
        table_proof=dict(unary_address_oracle_floor_33=33*sums['rank_sum'],one_oracle_per_column=sums['rank_sum'],
                        two_column_complemented_mirror_floor_35=35*2*sum((v['rank_sum']+1)//2 for v in bounds['rows'])),
        sources_read=refs)
    print(summary['serial_bound'])
    print(summary['table_proof'],summary['passing_count'],summary['passing_without_wrap_count'])
    save('audit',summary,dependencies)
if __name__=='__main__':audit()
