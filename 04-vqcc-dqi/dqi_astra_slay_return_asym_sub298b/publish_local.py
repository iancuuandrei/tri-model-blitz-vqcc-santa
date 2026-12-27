# SPDX-License-Identifier: Apache-2.0
"""Assemble the local audit and evidence. No network actions."""
import hashlib,shutil,csv,io,zipfile,json,statistics,re,sys
from pathlib import Path
from pack_source import write
root=Path(__file__).resolve().parent
r=root/'release'
receipts=r/'receipts'
def load(p):return json.loads(p.read_text(encoding="utf-8"))
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def compare(p,q):
    with p.open('rb') as a,q.open('rb') as b:
        while True:
            part=a.read(8<<20)
            assert part==b.read(8<<20),(p,q)
            if not part:break
def stages(p):
    with p.open(encoding='utf-8') as f:return {d['stage']:float(d['mean']) for d in csv.DictReader(f)}
def main():
    key=load(root/'dqi.resources.json')['sha256']
    draws=receipts/key[:16]
    data=load(draws/'results.json')
    assert key==data['sha256']==digest(root/'dqi.kmb')
    with zipfile.ZipFile(root/'source.zip') as z:
        assert not z.testzip()
        records=z.read('SOURCES.sha256').decode().strip().splitlines()
        for row in records:
            hash_,name=row.split('  ',1)
            assert digest(root/'archive_replay'/name)==digest(r/name)==hash_ and hashlib.sha256(z.read(name)).hexdigest()==hash_,name
    m=load(root/'archive_replay/stack/lowering.json')
    assert m['sha256']==key
    compare(root/'dqi.kmb',root/'archive_replay'/m['selected'])
    compare(root/'dqi.kmb',r/m['selected'])
    compare(root/'archive_replay/stack/full.kmb',r/'stack/full.kmb')
    cert=dict(source_sha256=digest(root/'source.zip'),files_checked=len(records),source_hashes_unchanged=True,member=m['selected'],
      byte_comparison='all bytes equal',bytes=(root/'dqi.kmb').stat().st_size,sha256=key,raw_sha256=digest(r/'stack/full.kmb'))
    (root/'receipts/archive_replay.json').write_text(json.dumps(cert,indent=2))
    peak={}
    for kind in ['official','engine']:
        logs=sorted(receipts.glob(kind+'-*.log'))
        assert logs
        log=logs[-1].read_text(encoding='utf-8',errors='replace')
        nums=re.findall(r'Memory peak bytes (\d+)',log)
        if nums:
            peak[kind]=int(nums[-1])
            assert peak[kind]<=3584*1024**2
    data['memory_peak_bytes']=peak
    data['source']=cert
    base=load(root/'baseline/sweep.json')
    reference=24439463583672.93
    data['baseline']=base
    off,eng=data['official'],data['engine']
    means=off['stage_means']
    before=stages(root/'baseline/charged.csv')
    old={x['stage']:x for x in load(root/'baseline/out.resources.json')['stages']}
    new={x['stage']:x for x in load(root/'dqi.resources.json')['stages']}
    after={}
    summary=[]
    lines=[]
    for s in ('synthesis','converter','extract','terminal'):
        k=s+'_return'
        delta=before[k]-means[k]
        static_delta=old[k]['static_T']-new[k]['static_T']
        assert means[s]==before[s]
        row=dict(stage=s,forward=means[s],parent_return_static=old[k]['static_T'],new_return_static=new[k]['static_T'],static_saving=static_delta,parent_return_mean=before[k],new_return_mean=means[k],mean_saving=delta,parent_extra=before[k]-means[s],extra=means[k]-means[s])
        summary.append(row)
        lines.append(f"| {s} | {means[s]:,.0f} | {before[k]:,.3f} | {means[k]:,.3f} | {delta:,.3f} | {row['extra']:,.3f} |")
    with (root/'return_comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=summary[0].keys());writer.writeheader();writer.writerows(summary)
    data['comparison']=summary
    premium=sum(row['extra'] for row in summary)
    base_extra=sum(row['parent_extra'] for row in summary)
    delta=base['mean_cost']-off['mean_cost']
    data['score_change_vs_parent']=delta
    data['reference_cost']=reference
    data['ratio_to_reference']=reference/off['mean_cost']
    data['remaining_gap_at_zero_errors']={str(x):off['mean_T']-x*1e9/(889**2*1.1912604648115832) for x in [304.332,298]}
    smoke=load(receipts/'weight_smoke.json')
    assert smoke['digest']==key
    data['independent_smoke']=dict(shots=smoke['shots'],value_errors=sum(len(row['value']) for row in smoke['table']),phase_errors=sum(len(row['phase']) for row in smoke['table']))
    assert data['independent_smoke']['shots']==4608
    for f in ('stream.json','trace_search.txt','sat_witness.log'):
        assert (root/'receipts'/f).exists()
    (root/'results.json').write_text(json.dumps(data,indent=2)+'\n')
    draws_table=[]
    for kind,n in [('official',3),('engine',5)]:
        for i in range(n):
            x=load(draws/f'{kind}-{i}.json')
            draws_table.append(f"| {kind} | {x['salt'] or 'default'} | {x['verified_shots']:,} | {x['value_errors']} | {x['phase_errors']} | {x['toffoli_count']:,.6f} | {x['score']/1e9:.6f} |")
    doc=f"""# DQI return-pass results

The 889-qubit circuit has 329,927 static Toffolis. It passed {off['passes']}/3 official draws and averaged **{off['mean_cost']/1e9:.6f} billion**. The official sample comprises 307,200 shots with {off['value_errors']} value or scratch errors and {off['phase_errors']} additional phase errors. This is {data['ratio_to_reference']:.4f}× the archived sample performance, using the locally recorded reference cost of {reference:,.2f}. The 304.332 and 298 billion targets were missed.

Compared with the byte-rebuilt V2 parent, the reduction is 638 static gates and {base['mean_T']-off['mean_T']:,.3f} mean charged gates per shot. Cost improved by {delta/1e9:.6f} billion ({100*delta/base['mean_cost']:.4f}%). The new circuit has 69,476,928 operations, an increase of 2,533,266, mainly from classical control. The cost metric does not measure total wall-clock time.

## Draws

| Implementation | Salt | Shots | Value | Phase only | Mean charged gates | Cost in billions |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(draws_table)}

The first three engine draws use the same samples as the official draws. They agree on errors, counts, reaction depth and score. The engine includes two additional salts. Its {eng['verified_shots']:,} shots had {eng['value_errors']} value or scratch errors and {eng['phase_errors']} additional phase errors. There are {data['unique_shots']:,} distinct competition-style shots across both runs. The verifier derives samples from the circuit hash and salt, so the parent and candidate are not paired by shot. The parent comparison uses the three existing engine receipts for its independently reproduced hash. Both means use separate 102,400-shot prices.

The independent Windows smoke test used 256 shots per support weight from 18 through 35 and observed {data['independent_smoke']['value_errors']} value or scratch and {data['independent_smoke']['phase_errors']} phase-only errors. The isolated 220-gate phase had zero errors in 61,440 positive checks. Omitting a correction intentionally produced 1,008 phase failures in 12,288 negative checks. Those are tests of a deliberately broken component. Rare exceptional inputs remain possible.

## Four return stages

| Stage | Forward | Parent return | New return | Mean saved | New premium |
|---|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

The parent premium is {base_extra:,.3f} and the new premium is {premium:,.3f} charged gates. The 19,745 figure refers to a different generation of the decoder. The new implementation saves 19 gates on each of 32 norm and quotient phase services, plus 30 net static gates in the terminal return. Synthesis remains the largest premium. Each of its 33 measured head pairs still requires the 340-gate division. The two target costs require another {off['mean_T']-304.332e9/(889**2*1.1912604648115832):,.1f} and {off['mean_T']-298e9/(889**2*1.1912604648115832):,.1f} mean gates respectively at zero errors and the same width.

## Reproduction and limits

The archive contains the specialized source, pinned upstream v12 source, postpasses, exact coefficient reconstruction, SAT solver script, build scripts, proofs and notices. No compiled circuit is loaded as input. The original oriented input forms and the GF(64) Boolean layout are inherited mathematical certificates. The rank search can produce different, equally valid representatives. The coefficient check reconstructs the exact coefficients for the chosen input bases. This release covers DQI alone. It does not establish a prize ruling or leaderboard position.

The Windows and Linux emissions agree byte for byte before and after the postpasses. A fresh extraction of source.zip produced all {cert['bytes']:,} bytes identically. SHA-256 is `{key}`. The official verifier and its Linux Kickmix binary were separately hash-checked. The official process used a generic file-backed C++ allocator to limit resident memory during reaction-depth calculation. No verifier source or scoring code changed. Both validation runs used two workers, serially, inside a cgroup capped at 3,520 MiB with swap disabled. Recorded memory peaks in bytes are {json.dumps(peak)}.

See [the arithmetic audit](METHOD.md), [the path ledger](charge_paths.csv), [the synthesis inventory](synthesis_slots.csv), [the quotient inventory](quotient_sites.csv), [the stage comparison](return_comparison.csv), [the draw results](results.json) and [the build instructions](REBUILD.md). No upload was made.
"""
    (root/'README.md').write_text(doc,encoding='utf-8')
    for f in ['METHOD.md','REBUILD.md','NOTICE','LICENSE']:
        shutil.copyfile(r/f,root/f)
    for f in (receipts/'accounting').glob('*.csv'):shutil.copyfile(f,root/f.name)
    files=[]
    for sub in ['baseline','receipts','release/receipts','release/stack','rebuild_check/stack','archive_replay/stack','archive_replay/receipts','stack']:
        d=root/sub
        for p in d.rglob('*'):
            rel=p.relative_to(d)
            if not p.is_file() or p.suffix not in ('.csv','.json','.log','.txt','.md'):continue
            if 'stack' in sub and len(rel.parts)>1 and rel.parts[0]!='local':continue
            if p.name=='model.json' or p.name.endswith('.map.json'):continue
            files.append(p)
    for n in ('native_emit','native_lower','base_build','baseline_lower','archive_replay'):
        files.append(root/'tmp'/f'{n}.log')
    for n in ('allocation','build','lower','weights','qualify'):
        files.append(r/'tmp'/f'{n}.log')
    files.extend([root/k for k in ['results.json','return_comparison.csv','dqi.resources.json','README.md','METHOD.md','LICENSE','NOTICE','REBUILD.md']])
    with zipfile.ZipFile(root/'evidence.zip','w') as z:
        for p in sorted(set(files)):write(z,p.relative_to(root).as_posix(),p.read_bytes())
    with zipfile.ZipFile(root/'evidence.zip') as z:assert not z.testzip()
    deliver=['dqi.kmb','source.zip','evidence.zip','results.json','return_comparison.csv','README.md','METHOD.md','charge_paths.csv','quotient_sites.csv','synthesis_slots.csv']
    (root/'SHA256SUMS.txt').write_text(''.join(f'{digest(root/f)}  {f}\n' for f in deliver))
    print(doc[:690],cert,peak)
if __name__=='__main__':main()
