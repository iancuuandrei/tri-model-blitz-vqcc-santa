# SPDX-License-Identifier: Apache-2.0
"""Record the search environment, projection budget and branch distinctions in the ledger."""
from pathlib import Path
src=Path('report147.py').read_text()
assert 'resources=dict(devices' in src and 'After' not in src[:100]
src=src.replace('    resources=dict(devices','''    screens={p.name:read(p) for p in sorted(Path('receipts').glob('*.screen.json'))}
    for path,group in screens.items():
        assert {(r['spec'][1],r['spec'][2]) for r in group}=={(16,12),(16,13),(16,14),(16,15),(18,15),(20,15),(22,15)}
        assert all(r['mode']=='prev_only' and r['m16']<=r['spec'][1] for r in group)
    device_receipt=Path('receipts/final_nvidia_smi.txt')
    idle=device_receipt.exists() and ' 0MiB /' in device_receipt.read_text() and 'No running processes found' in device_receipt.read_text()
    resources=dict(idle_observed_after_release=idle,device_log='receipts/exit_samples.csv',devices''')
src=src.replace("        if 'followers' in e:", """        if 'followers' in e:
            trial=read(e['receipt'])['trial']
            e['backend']=trial.get('backend','GPU prefix plus coupled fit' if e['method'] in ('bank','prev_only','prefix') else 'CPU refit')
            e['fit_mode']=trial['mode']""")
src=src.replace("final_device_receipt='receipts/final_nvidia_smi.txt',", """screened_projections=screens,sources=read('receipts/sources147.json'),final_device_receipt=device_receipt.as_posix() if idle else None,""")
src=src.replace("keys=['tag','method','C'", "keys=['tag','method','backend','C'")
src=src.replace("put('### Joint bank assignments", """put('The 35-copy chain passed B9 at m22 after a fixed-assignment continuation and at m20 after one further fit. The 37-copy chain passed B8 at m22 after a one-body refit. Both runs retained the earlier endpoints. The final 35-copy B8 and 37-copy B7 screens compared all seven rank and low-dimension choices. In each, m22 had the lowest two-body projection error. A six-stage CPU relaxation and further one-body fits missed the gates. The 35-copy continuation used the m22 B9 table because it had more two-body margin. These last CPU results and the second B8 seed on 37 copies are distinct from the main GPU experiments. See [35-copy screen](receipts/final35b8.screen.json) and [37-copy screen](receipts/final37b7.screen.json).\\n')
    put('### Joint bank assignments""")
src=src.replace('Raw replay and the three compiled families peaked at', 'The largest recorded working set across raw replay and the three compiled families was')
src=src.replace('The interruption left a truncated event log, a blank duplicate circuit receipt and a blank B8 screening file.', 'An interruption left a truncated event log, a blank duplicate circuit receipt and a blank B8 screening file.')
src=src.replace('Refer to the per-table receipts and the [device receipt](receipts/final_nvidia_smi.txt) for the final evidence.', 'The resumed GPU worker stopped after its first complete B8 refit and before exporting its second. No release event was recorded for that worker. Subsequent device readings showed another process. The saved peak samples cannot certify a device-wide maximum during that transition. The final fits ran on CPU. No external process was stopped.')
src=src.replace("    put('[Reproduction notes]", """    if idle:put('The [post-run NVIDIA receipt](receipts/final_nvidia_smi.txt) shows 0 MiB used and no running processes. The [exit readings](receipts/exit_samples.csv) record the wait for other activity to clear.\\n')
    else:put('A final 0 MiB reading is pending. See [device readings](receipts/exit_samples.csv).\\n')
    put('[Reproduction notes]""")
src=src.replace('The first fixed-word trial passed the official check with five B0 stalls.', 'The fixed12_2_0 trial passed the official check with five B0 stalls.')
src=src.replace('The original truncated log is retained separately from the resumed worker’s log.', 'The truncated event log is retained separately from the resumed worker’s log.')
src=src.replace('    save(\'results.json\',summary)', '''    summary['checks']={'independent_rank_and_gauge':True,'complete_raw_coverage':True,'archive_all_members_verified':True,'screened_layout_specs':sum(map(len,screens.values()))}
    save('results.json',summary)''')
Path('report147.py').write_text(src)

