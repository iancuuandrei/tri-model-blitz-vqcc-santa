# SPDX-License-Identifier: Apache-2.0
"""Reconcile the archived #76 receipts. No simulator, verifier or circuit is loaded."""
from pathlib import Path
import ast, csv, hashlib, io, json, math, os, zipfile
from collections import Counter
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'audit'
SRC = ROOT / 'source76'
REF = ROOT.parent / 'dqi_astra76_grandfusion_q889'
ARENA = ROOT.parents[2] / '00-alphaevolve-arena'
ARCH = ARENA / 'MASTER_ARCHIVE'
COUNCIL = ARENA / 'council_dqi_v2'
OFF = ROOT.parents[1] / 'data/official/verifiers/dqi/verify_submission_dqi.py'

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
def digest_records():
    refs = [REF/name for name in ('RESULTS.md','RESULTS.json','source.zip','evidence.zip','SHA256SUMS.txt')]
    refs += [ARCH/'02_DQI_BIBLE.md',ARCH/'05_BIBLIORAFT_ESECURI_SI_TEORII.md']
    refs += [COUNCIL/f'ROUND2_CONSENSUS_{n}.md' for n in ('NEON','ASTRA','FABLE')]
    refs += [COUNCIL/'scripts_astra/round2/phase17_component.py',
             ROOT.parent/'dqi_astra63_s3_and_singular_q889/RESULTS.md',OFF]
    return {f.relative_to(ROOT.parents[2]).as_posix():sha(f) for f in refs}
def checked(p):
    n = 0
    for line in (p/'SOURCES.sha256').read_text().splitlines():
        exp,rel = line.split(maxsplit=1)
        file=(p/rel).resolve()
        assert file.is_relative_to(p) and file.suffix!='.kmb'
        assert sha(file)==exp,rel
        n+=1
    return n

def phase_ast(path):
    t=ast.parse(path.read_text(encoding="utf-8"))
    keep=[]
    for f in t.body:
        if isinstance(f,ast.Expr):continue
        if isinstance(f,ast.Assign) and f.targets[0].id=='calls':continue
        if isinstance(f,ast.FunctionDef) and f.name=='phase_trace_quotient_six':
            f.body=[s for s in f.body if ast.unparse(s) not in ('global calls','calls += 1')]
        keep.append(ast.dump(f))
    return keep

def confidence(k,n=102400):
    logd=-128*math.log(2)
    if k==0: return -math.expm1(logd/n)
    assert k==1
    lo,hi=0.0,1.0
    for _ in range(70):
        p=(lo+hi)/2
        if (n-1)*math.log1p(-p)+math.log1p((n-1)*p)>logd:lo=p
        else:hi=p
    return hi
def mult(k):
    return math.log(2)/-math.log(.5+2*math.sqrt(confidence(k)))
def decode(x):
    return list(csv.DictReader(io.StringIO(x.decode().replace('\r',''))))
def s3part(path,stage):
    if 'jet_macros' in path:return 'hermite_after_jets'
    for f in reversed(path.split(' > ')):
        file,func=f.split('/',1)
        ln=int(file.rsplit(':',1)[1])
        if func=='final_cells_fused0':return 'hermite_after_jets'
        if func=='fwalk_unified':
            if ln==1166:return 'centre'
            if ln in (1199,1256):return 'scalar_c'
            if ln in (1213,1224,1238,1244):return 'scalar_e'
            if ln in (1222,1241):return 'scalar_payload'
            if ln in (1217,1235):return 'three_rows'
            if ln in (1212,1245):return 'direct_cross'
            if ln in (1274,1277,1278,1288,1290,1291):return 'cell0'
            if ln in (1196,1206):return 'ratio'
            if ln in (1208,1249):return 'lower'
            if ln in (1190,1193,1309):return 'upper'
            if ln in (1251,1299):return 'source_ratio_retire'
            if ln==1260:return 'single_return'
            raise ValueError(f)
        if func=='finish_map':
            if ln in (69,71,77,75,78,68):return 'border'
            if ln in (67,72,74,79):return 'outer'
            raise ValueError(f)
    raise ValueError(path)

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    ref=json.loads((REF/'RESULTS.json').read_text())
    for line in (REF/'SHA256SUMS.txt').read_text().splitlines():
        h,f=line.split(maxsplit=1)
        if f=='dqi.kmb':assert h==ref['sha256']
        else:assert sha(REF/f)==h
    assert sha(OFF)==ref['cli']['verifier_sha256']
    with zipfile.ZipFile(REF/'source.zip') as z:
        assert len(z.infolist())==560 and all(not n.endswith(".kmb") for n in z.namelist())
        assert z.read("SOURCES.sha256")== (SRC/'SOURCES.sha256').read_bytes()
    assert checked(SRC)==559
    assert phase_ast(SRC/'phase17_component.py')==phase_ast(COUNCIL/'scripts_astra/round2/phase17_component.py')
    assert 'quotient_phase62.phase_trace_quotient_six=phase17_component.phase_trace_quotient_six' in (SRC/'stack/code/component.py').read_text()
    with zipfile.ZipFile(REF/'evidence.zip') as z:
        def arc(k):return z.read('isolated/'+k)
        def local(k):return json.loads(arc('stack/'+k+'.json'))
        paths=decode(arc("receipts/accounting/charge_paths.csv"))
        slots=decode(arc("receipts/accounting/synthesis_slots.csv"))
        stats=local('fusion_counts')
        scan=local('trace_scan')
        calls=local('calls')
        order=local('path_order')
        reported=decode(z.read(f"receipts/{ref['sha256'][:16]}/official_stages.csv"))
    assert len(order)==ref["raw_T"] and Counter(order)=={i:d['static_T'] for i,d in enumerate(calls)}
    for k in ('official','native'):
        receipts=ref[k]; draws=receipts['draws']
        assert all(d['value_errors']==d['phase_errors']==0 for d in draws)
        assert sum(d['charged_total'] for d in draws)==receipts['charged_total']
        for d in draws:
            assert math.isclose(d['charged_total']/102400*889**2*mult(0),d['score'],abs_tol=.001,rel_tol=0)
    assert [r['charged_total'] for r in ref['official']['draws']]==[r['charged_total'] for r in ref['native']['draws'][:3]]
    st=Counter(); group={s:Counter() for s in ('converter','converter_return')}
    for row in paths:
        s=row['stage']; v=int(row['charged_static']); path=row['source_path'];st[s]+=v
        if s in group:group[s][s3part(path,s)]+=v
    assert st.total()==ref['static_T']
    mean=ref['official']['stage_means']
    assert all(abs(float(d['mean'])-mean[d['stage']])<1e-8 for d in reported)
    assert abs(sum(v for k,v in mean.items() if k!='total')-mean['total'])<1e-8
    for s,groups in group.items():
        assert groups.total()==st[s]
        assert groups['scalar_c']+groups['scalar_e']+groups['scalar_payload']==10668
        assert groups['direct_cross']==6600
    assert sum(c['hermite_after_jets']+c['cell0'] for c in group.values())==8925
    def site_counts(needle):
        c=Counter()
        for d in calls:
            if needle in d['path']: c[d['stage']]+=d['static_T']
        return c
    assert site_counts('phase17_component.py:')==dict(converter_return=17,extract_return=51)
    assert site_counts('/phase_inverse_trace_twelve >')==dict(converter_return=59,extract_return=177)
    assert site_counts('aligned_native.py:52/altered')==dict(extract=29880,extract_return=29880)
    assert site_counts('/narrow19 >').total()==195*19
    assert stats['phase17']==4 and stats['hybrid21']==2
    assert scan["point_tests"]==4026 and scan["checks"]==259 and scan["static_T"]==44286
    assert len(slots)==33
    for row in slots:
        r=int(row['r'])
        assert int(row['forward'])==42*r+84 and int(row['return_total'])==42*r+338
        assert int(row['extra_static'])==254
    assert st['synthesis_return']-st['synthesis']==33*254
    premiums={s:mean[s+'_return']-mean[s] for s in ('extract','terminal','synthesis','converter')}
    t=ref['official']['charged_total']/307200
    targets={}
    for b in [304.332,303.5,301.5,299,290]:
        cap=b*1e9/mult(0)
        targets[str(b)]={"required_saving_strict_T_at_Q889":t-cap/889**2,
                "Qmax_same_T":math.ceil(math.sqrt(cap/t))-1,
                "max_mean_T_exclusive":{str(q):cap/q**2 for q in (889,886,878,875,865)}}
    data={"CERTIFIED_from_archive":{"sha256_declared":ref['sha256'],"mean_score":ref['official']['mean_score'],
          "charged_T":t,"Q":889,"unique_draws":5,"official_overlap":3},
          "VERIFIED":{"archive_manifest":559,"S3_static":group,"stages_static":st,"replayed_premiums":premiums,
          "total_premium":sum(premiums.values()),"phase17_equivalent":True,
          "quotient59_static":site_counts('/phase_inverse_trace_twelve >'),
          "aligned166_static":site_counts('aligned_native.py:52/altered'),
          "narrow19_static":site_counts('/narrow19 >'),"R0":mult(0),"R1":mult(1),
          "R1_same_T_penalty_T":t*(mult(1)/mult(0)-1),"mean_T_price_Q889":889**2*mult(0),
          "same_T_saving_equiv_889_to_888": t*(1-(888/889)**2)},
          "PROJECTED_at_R0":targets,"files":digest_records()}
    (OUT/'intake.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data['VERIFIED'],indent=2))
    print({k:round(v['required_saving_strict_T_at_Q889'],5) for k,v in targets.items()})
if __name__=="__main__":main()
