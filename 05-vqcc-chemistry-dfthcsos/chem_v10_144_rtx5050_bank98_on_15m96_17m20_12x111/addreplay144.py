# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
p=Path('report144.py')
s=p.read_text()
s=s.replace(" b=load('bases.json')", """ b=load('bases.json')
 replays=load('receipts/arm_replay.json') if Path('receipts/arm_replay.json').exists() else {}""")
s=s.replace("        assert h(row['path'])==row['sha256']", """        assert h(row['path'])==row['sha256']
        if tag in replays:
            test=replays[tag]
            assert test['sha256']==row['sha256'] and test['reference_reparsed'] and test['passes']==row['passes']
            v=test['official'];r.update(raw_replay=True,search_difference=test['search_difference'])""")
s=s.replace(" stats['peak_cpu_solver_rss_bytes']=max", """ if replays:stats['peak_cpu_rss_bytes']=max(stats['peak_cpu_rss_bytes'],max(v['process']['peak_host_bytes'] for v in replays.values()))
 stats['peak_cpu_solver_rss_bytes']=max""")
s=s.replace(" md.extend(['','A tilde marks PROJECTED costs.", """ if len(replays)==len(data):
    biggest=max(abs(diff) for v in replays.values() for k,diff in v['search_difference'].items() if k in ('error_1','error_2'))
    md.extend(['',f"[Independent raw-FCIDUMP replay](receipts/arm_replay.json) reproduced all {len(data)} pass or fail decisions. The largest absolute deviation in either error was {biggest*1000:.3g} mHa. The two compiled tables show the official Windows metrics. The others show numerical replay metrics."])
 md.extend(['','A tilde marks PROJECTED costs.""")
s=s.replace("    tag=r['tag']\n    md.extend", """    tag=r['tag']
    if r['family']['total_ccz_if']:
        md.extend([f"This family contains {r['family']['total_ccz_if']} conditional CCZ. Its expected one-way cost was {r['family']['expected_one_way_pass']:.1f}. The Windows verifier measured {r['verified_ccx']:.9f} in the default-salt run. The score uses that measured value.",''])
    md.extend""")
s=s.replace("md.extend(['## Method and limits'", """md.extend(['## Method and limits'""")
p.write_text(s)

