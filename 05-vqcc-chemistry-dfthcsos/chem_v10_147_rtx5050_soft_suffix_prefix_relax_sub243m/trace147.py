# SPDX-License-Identifier: Apache-2.0
"""Recover only complete event records. Preserve the interrupted source unchanged."""
import guard140
from common import *
def run():
    logs=['runs/events.jsonl','runs_resume/events.jsonl','runs_cpu/events.jsonl']
    seen={};bad=[];sources=[];out=[]
    for f in logs:
        data=Path(f).read_bytes()
        sources.append(dict(path=f,sha256=sha(f),bytes=len(data)))
        for i,line in enumerate(data.splitlines(),1):
            try:r=json.loads(line)
            except ValueError:
                bad.append(dict(source=f,line=i,bytes=len(line),nul_bytes=line.count(b'\x00')));continue
            if 'time' in r:out.append(dict(event=r,source=f,line=i))
    out.sort(key=lambda t:(t['event']['time'],t['source'],t['line']))
    for t in out:
        r=t['event'];p=str(r['pid']);d=seen.setdefault(p,dict(source=t['source'],count=0,start=r['time'],peak_rss=0,max_reserved=0,last_event=None))
        d.update(last_event=r['kind'],last_time=r['time'],count=d['count']+1,peak_rss=max(d['peak_rss'],r['rss_peak']),max_reserved=max(d['max_reserved'],r.get('max_reserved',0)))
    path=Path('receipts/search_history147.jsonl')
    path.write_text(''.join(json.dumps(t,allow_nan=False)+'\n' for t in out))
    save('receipts/history147.json',dict(sources=sources,discarded_incomplete_lines=bad,complete_records=len(out),complete_sha256=sha(path),processes=seen))
    print(len(out),bad,guard140.peak_rss_bytes())
if __name__=='__main__':run()
