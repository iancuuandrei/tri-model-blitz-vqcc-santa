# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
p=Path('report144.py')
s=p.read_text();i=s.index('        alt=Path(');j=s.index('        if f.exists():',i)
s=s[:i]+'''        trials=[]
        for suffix in ('','_refined','_final'):
            receipt=Path('receipts')/(tag+suffix+'.official.json')
            if receipt.exists():
                a=load(receipt)
                trials.append(dict(name=a['name'],score=a['score'],ccx=a['resources']['angles_toffoli_per_pass'],status=a['status'],receipt=receipt.as_posix()))
        if trials:
            r['compiler_trials']=trials
            selected=min(trials,key=lambda t:t['score'])
            if selected['name']!=tag:
                r['initial_verified_score']=trials[0]['score']
                r['initial_verified_ccx']=trials[0]['ccx']
                f=Path(selected['receipt']);tag=selected['name'];r['tag']=tag
'''+s[j:]
s=s.replace("if 'initial_verified_score' in r:", "if 'initial_verified_score' in r:")
s=s.replace("md.extend(['## Method and limits'", """if len(data)==sum(r['status']!='pending' for r in data):
    err=lambda r:1000*max(r['metrics']['error_1'],r['metrics']['error_2'])
    near=min((r for r in data if not r['chemistry_pass']),key=err)
    hard=min((r for r in data if r['nominal_ccx']<=3420),key=err)
    md.extend(['## Chemistry limits','',f"The closest failed table by worst error was {near['tag']} at {err(near):.6f} mHa. For the layouts projected at 3,420 CCX or fewer, the smallest final maximum error was {err(hard):.6f} mHa on {hard['tag']}. All of those arms exceeded the 21.5 mHa threshold for a final fixed-word polish.",''])
 md.extend(['## Method and limits'""")
s=s.replace(' All sub-3,421 CCX layouts missed the 21.5 mHa polish window.','')
s=s.replace("if Path('release144.csv').exists():stats['last_receipt']", "if Path('release144.csv').exists():stats['last_receipt']")
s=s.replace("r.update(status='VERIFIED',metrics=", "r.update(status='VERIFIED',metrics=")
s=s.replace("    md.extend([f\"## {r['tag']} · VERIFIED\"", """    tag=r['tag']
    md.extend([f"## {r['tag']} · VERIFIED" """)
s=s.replace('Fresh raw FCIDUMP replay and unmodified Windows dfthcsos.verify passed.', 'Fresh raw FCIDUMP replay and unmodified Windows dfthcsos.verify passed. [Raw metrics](receipts/{tag}.raw.json) · [Native faults](receipts/{tag}.native.json) · [Official result](receipts/{tag}.official.json) · [Compiler manifest](compiled/{tag}/compile_manifest.json)')
s=s.replace("stats['peak_cpu_solver_rss_bytes']=max", """for rec in Path('receipts').glob('*.official.json'):
    tag=load(rec)['name']
    stats['peak_cpu_rss_bytes']=max(stats['peak_cpu_rss_bytes'],load(rec)['peak_rss'],load('receipts/'+tag+'.compiled.json')['peak_rss'],load('receipts/'+tag+'.native.json')['resources'])
 assert stats['peak_cpu_rss_bytes']<=250000000
 stats['peak_cpu_solver_rss_bytes']=max""")
p.write_text(s)

