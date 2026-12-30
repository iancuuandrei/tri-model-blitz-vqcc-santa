# SPDX-License-Identifier: Apache-2.0
"""Collect Windows working set, CUDA allocator and board telemetry separately."""
from common import *
import subprocess
def report(events):
    samples={}
    for file in sorted(Path('.').glob('*.csv')):
        values=[line.split(',') for line in file.read_text().splitlines() if line.count(',')==3]
        if values:
            samples[file.name]=dict(n=len(values),first=values[0][0],last=values[-1][0],max_mib=max(int(v[1]) for v in values),max_C=max(int(v[3]) for v in values),sha256=sha(file))
    peaks=[r.get('rss_peak',0) for r in events]
    for f in ('replay_continuous.json','audit119.json','replay_words.json','handoff_check.json'):
        if Path(f).exists():peaks.append(json.loads(Path(f).read_text())['peak_bytes'])
    snapshot=subprocess.check_output(['nvidia-smi'],text=True)
    Path('final_gpu.txt').write_text(snapshot)
    used=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits']))
    pids=list(map(int,subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).split()))
    ours=sorted(set(e['pid'] for e in events if e['kind']=='start'))
    assert not set(ours).intersection(pids)
    data=dict(board_sample_max_MiB=max(row['max_mib'] for row in samples.values()),board_samples=samples,
        torch_peak_allocated_bytes=max(x.get('max_allocated',0) for x in events),
        torch_peak_reserved_bytes=max(x.get('max_reserved',0) for x in events),
        peak_working_set_bytes=max(peaks),optimizer_peak_working_set_bytes=max(x.get('rss_peak',0) for x in events),
        pids=ours,final_gpu_MiB=used,external_pids=pids,
        note='Original external PID 58852. On resume it was absent. Its hoj.exe successor was 38360. No external process was manipulated. Pilot had no continuous board sampling. WDDM board peak is sampled, not an exact process counter. Working sets are Windows per-process high water marks, not the sum of unrelated processes.')
    assert data['board_sample_max_MiB']<3815 and data['peak_working_set_bytes']<900000000
    return data

